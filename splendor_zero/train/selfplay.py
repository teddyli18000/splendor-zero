"""Synchronous waves of independent games with randomized playout caps."""

import numpy as np

from splendor_zero.engine import GameBatch
from splendor_zero.search import SearchConfig, evaluate_search


def turn_number(row):
    return int.from_bytes(row[4:8].tobytes(), "little")


def seeds(rng, n):
    return [int(x) for x in rng.integers(0, 2**64, size=n, dtype=np.uint64)]


def selfplay(model, replay, rng, device, *, games=256, players=2, fast=16, full=128,
             full_prob=0.25, mode="gumbel", limit=400, bf16=False, config=SearchConfig()):
    batch = GameBatch(players, seeds(rng, games))
    trajectories = [[] for _ in range(games)]
    active = list(range(games))
    completed = truncated = samples = full_samples = decisions = 0
    entropy_sum = kl_sum = 0.0
    while active:
        obs, mask = batch.observations()
        active = [i for i in active if mask[i].any() and turn_number(obs[i]) < limit]
        if not active:
            break
        flags = rng.random(len(active)) < full_prob
        budgets = np.where(flags, full, fast).tolist()
        candidates = np.where(flags, config.max_considered_full,
                              config.max_considered_fast).tolist()
        search = batch._native.search(active, budgets, seeds(rng, len(active)),
                                      mode, config.native(candidates))
        actions, targets = evaluate_search(search, model, device, bf16)
        metrics = search.policy_metrics()
        # Inactive truncated games are still live in the native batch.
        # Advance them by legal dummy moves only until the current wave ends;
        # they never contribute samples or outcomes.
        all_actions = [int(np.flatnonzero(m)[0]) if m.any() else 255 for m in mask]
        for j, i in enumerate(active):
            trajectories[i].append((obs[i].copy(), mask[i].copy(),
                                    targets[j].astype(np.float16) if flags[j] else None,
                                    bool(flags[j]), metrics[j] if flags[j] else None))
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
                for row, legal, target, has_policy, metric in trajectories[i]:
                    actor = int(row[1])
                    order = [(actor + j) % players for j in range(players)]
                    value = np.zeros(4, dtype=np.float32)
                    value[:players] = [outcomes[i][j] for j in order]
                    margin = scores[i][actor] - max(scores[i][j] for j in order[1:])
                    replay.append(row, legal, target, value,
                                  final_turn - turn_number(row), margin, has_policy)
                    samples += 1
                    full_samples += int(has_policy)
                    if has_policy:
                        entropy_sum += metric[0]
                        kl_sum += metric[1]
            trajectories[i].clear()
        active = remaining
    return dict(completed=completed, truncated=truncated, samples=samples,
                full_samples=full_samples, decisions=decisions,
                policy_entropy=entropy_sum / full_samples if full_samples else None,
                kl_target_prior=kl_sum / full_samples if full_samples else None)
