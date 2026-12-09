"""Bounded continuous or synchronous self-play with randomized playout caps."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np

from splendor_zero import _engine
from splendor_zero.engine import GameBatch
from splendor_zero.search import SearchConfig, LeafEvaluator, evaluate_search, evaluate_double_buffer


def turn_number(row):
    return int.from_bytes(row[4:8].tobytes(), "little")


def seeds(rng, n):
    return [int(x) for x in rng.integers(0, 2**64, size=n, dtype=np.uint64)]


def selfplay(model, replay, rng, device, *, games=256, players=2, fast=16, full=128,
             full_prob=0.25, mode="gumbel", limit=200, bf16=False, config=SearchConfig(),
             double_buffer=False, pool_slots=0, evaluator=None):
    if evaluator is None:
        evaluator = LeafEvaluator(model, device, bf16, min(games, pool_slots) if pool_slots else games)
    before = (evaluator.eval_rows, evaluator.requests, evaluator.padded_rows)
    if pool_slots:
        result = _pool(model, replay, rng, games, players, fast, full, full_prob,
                       mode, limit, config, pool_slots, evaluator)
    else:
        with ThreadPoolExecutor(max_workers=1) if double_buffer else nullcontext() as executor:
            result = _selfplay(model, replay, rng, device, games, players, fast, full,
                               full_prob, mode, limit, bf16, config, executor, evaluator)
    rows, requests, padded = (a-b for a, b in zip(
        (evaluator.eval_rows, evaluator.requests, evaluator.padded_rows), before))
    result.update(started=games, eval_rows=rows, eval_requests=requests, padded_rows=padded,
                  mean_leaf_batch=rows / requests if requests else None)
    return result


def _pool(model, replay, rng, games, players, fast, full, full_prob,
          mode, limit, config, slots, evaluator):
    model.eval()
    pool = _engine.SelfPlayPool(players, seeds(rng, games), slots, (fast, full, full_prob),
                               limit, mode, (config.c_visit, config.c_scale, config.q_norm,
                                             config.max_considered_fast, config.max_considered_full,
                                             config.gumbel_scale), config.crn, replay.ownership)
    completed = truncated = samples = full_samples = decisions = turns = 0
    entropy_sum = kl_sum = 0.0
    while True:
        request = pool.request()
        for _, final_turn, n, n_full, entropy, kl, packed in pool.drain():
            decisions += n
            if packed is None:
                truncated += 1
            else:
                completed += 1
                turns += final_turn
                samples += replay.append_packed(packed)
                full_samples += n_full
                entropy_sum += entropy
                kl_sum += kl
        if not request[0]:
            break
        pool.accept(*evaluator(request))
    assert completed + truncated == games
    return dict(completed=completed, truncated=truncated, samples=samples,
                full_samples=full_samples, decisions=decisions,
                mean_player_turns=turns / (completed * players) if completed else None,
                policy_entropy=entropy_sum / full_samples if full_samples else None,
                kl_target_prior=kl_sum / full_samples if full_samples else None)



def _selfplay(model, replay, rng, device, games, players, fast, full,
              full_prob, mode, limit, bf16, config, executor, evaluator):
    batch = GameBatch(players, seeds(rng, games))
    trajectories = [[] for _ in range(games)]
    active = list(range(games))
    completed = truncated = samples = full_samples = decisions = 0
    entropy_sum = kl_sum = 0.0
    completed_turns = 0
    while active:
        obs, mask = batch.observations()
        active = [i for i in active if mask[i].any() and turn_number(obs[i]) < limit]
        if not active:
            break
        flags = rng.random(len(active)) < full_prob
        budgets = np.where(flags, full, fast).tolist()
        candidates = np.where(flags, config.max_considered_full,
                              config.max_considered_fast).tolist()
        search_seeds = seeds(rng, len(active))

        def make_search(part):
            return batch._native.search(active[part], budgets[part], search_seeds[part],
                                        mode, config.native(candidates[part]), crn=config.crn)

        if executor is not None and len(active) > 1:
            mid = (len(active) + 1) // 2
            a, b = make_search(slice(0, mid)), make_search(slice(mid, None))
            actions, targets = evaluate_double_buffer(a, b, model, device, executor, bf16, evaluator)
            metrics = a.policy_metrics() + b.policy_metrics()
        else:
            search = make_search(slice(None))
            actions, targets = evaluate_search(search, model, device, bf16, evaluator)
            metrics = search.policy_metrics()
        # Inactive truncated games are still live in the native batch.
        # Advance them by legal dummy moves only until the current wave ends;
        # they never contribute samples or outcomes.
        all_actions = [int(np.flatnonzero(m)[0]) if m.any() else 255 for m in mask]
        for j, i in enumerate(active):
            trajectories[i].append((obs[i].copy(), mask[i].copy(),
                                    targets[j].astype(np.float16) if flags[j] else None,
                                    bool(flags[j]), metrics[j] if flags[j] else None, int(actions[j])))
            all_actions[i] = int(actions[j])
            decisions += 1
        batch.step(all_actions)
        after, next_mask = batch.observations()
        outcomes = batch.outcomes()
        scores = batch._native.scores()
        remaining = []
        for i in active:
            if outcomes[i] is None and turn_number(after[i]) < limit:
                remaining.append(i)
                continue
            if outcomes[i] is None:
                truncated += 1
            else:
                completed += 1
                final_turn = turn_number(after[i])
                completed_turns += final_turn
                trajectory = trajectories[i]
                labels = (np.frombuffer(_engine.ownership_labels(
                    b"".join(step[0].tobytes() for step in trajectory),
                    bytes(step[-1] for step in trajectory)), np.uint8).reshape(-1,17)
                    if replay.ownership else [None] * len(trajectory))
                for (row, legal, target, has_policy, metric, _), ownership in zip(trajectory, labels):
                    actor = int(row[1])
                    order = [(actor + j) % players for j in range(players)]
                    value = np.zeros(4, dtype=np.float32)
                    value[:players] = [outcomes[i][j] for j in order]
                    margin = scores[i][actor] - max(scores[i][j] for j in order[1:])
                    replay.append(row, legal, target, value,
                                  final_turn - turn_number(row), margin, has_policy, ownership)
                    samples += 1
                    full_samples += int(has_policy)
                    if has_policy:
                        entropy_sum += metric[0]
                        kl_sum += metric[1]
            trajectories[i].clear()
        active = remaining
    return dict(completed=completed, truncated=truncated, samples=samples,
                full_samples=full_samples, decisions=decisions,
                mean_player_turns=completed_turns / (completed * players) if completed else None,
                policy_entropy=entropy_sum / full_samples if full_samples else None,
                kl_target_prior=kl_sum / full_samples if full_samples else None)
