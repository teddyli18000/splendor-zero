"""Continuous A/B collection: one Rust worker and one inference owner."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from splendor_zero import _engine


def collect(model, replay, game_seeds, players, fast, full, full_prob,
            mode, limit, config, slots, evaluator, double_buffer=False, on_admit=None, endgame_cert=False):
    model.eval()
    games = len(game_seeds)
    sides = 2 if double_buffer and min(slots, games) >= 2 else 1
    pools = [_engine.SelfPlayPool(players, game_seeds[i::sides],
                                  (min(slots, games)+sides-1-i)//sides,
                                  (fast, full, full_prob), limit, mode,
                                  (config.c_visit, config.c_scale, config.q_norm,
                                   config.max_considered_fast, config.max_considered_full,
                                   config.gumbel_scale), config.crn, replay.ownership, replay.dense, endgame_cert)
             for i in range(sides)]
    completed = truncated = samples = full_samples = decisions = turns = 0
    entropy_sum = kl_sum = 0.
    rust_seconds = wait_seconds = 0.
    next_id = peak_pending_bytes = pending_bytes = peak_pending_games = 0
    pending = {}

    def advance(i, response=None):
        start = perf_counter()
        pool = pools[i]
        if response is not None:
            pool.accept(*response)
        request = pool.request()
        finished = pool.drain()
        return request, finished, perf_counter() - start

    def admit(i, finished):
        nonlocal completed, truncated, samples, full_samples, decisions, turns
        nonlocal entropy_sum, kl_sum, next_id, peak_pending_bytes, pending_bytes, peak_pending_games
        for row in finished:
            game_id = row[0] * sides + i
            pending[game_id] = row
            pending_bytes += len(row[-1]) if row[-1] is not None else 0
        peak_pending_bytes = max(peak_pending_bytes, pending_bytes)
        peak_pending_games = max(peak_pending_games, len(pending))
        # A fixed wave bounds this buffer. Admission order, replay eviction
        # and floating-point metric reduction are independent of pool timing.
        while next_id in pending:
            _, final_turn, n, n_full, entropy, kl, packed = pending.pop(next_id)
            next_id += 1
            decisions += n
            if packed is None:
                truncated += 1
            else:
                pending_bytes -= len(packed)
                completed += 1
                turns += final_turn
                samples += replay.append_packed(packed)
                full_samples += n_full
                entropy_sum += entropy
                kl_sum += kl
                if on_admit is not None:
                    on_admit(completed, samples)

    def evaluate(i, request):
        if hasattr(evaluator, "for_pool"):
            return evaluator.for_pool(i)(request)
        return evaluator(request)

    if sides == 1:
        response = None
        while True:
            request, finished, seconds = advance(0, response)
            rust_seconds += seconds
            admit(0, finished)
            if not request[0]:
                break
            response = evaluate(0, request)
    else:
        # Each pool's next request is produced only after its prior response
        # is available. The worker advances one pool during GPU work on the other.
        # No two Rust calls compete for the global Rayon pool.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="selfplay") as worker:
            queue = deque((i, worker.submit(advance, i)) for i in range(sides))
            while queue:
                i, future = queue.popleft()
                start = perf_counter()
                request, finished, seconds = future.result()
                wait_seconds += perf_counter() - start
                rust_seconds += seconds
                admit(i, finished)
                if request[0]:
                    response = evaluate(i, request)
                    queue.append((i, worker.submit(advance, i, response)))

    assert next_id == games and completed + truncated == games and not pending
    simulations = sum(pool.simulations() for pool in pools)
    return dict(completed=completed, truncated=truncated, samples=samples,
                full_samples=full_samples, decisions=decisions, simulations=simulations,
                mean_player_turns=turns / (completed * players) if completed else None,
                policy_entropy=entropy_sum / full_samples if full_samples else None,
                kl_target_prior=kl_sum / full_samples if full_samples else None,
                active_pools=sides, rust_seconds=rust_seconds, rust_wait_seconds=wait_seconds,
                reorder_peak_games=peak_pending_games, reorder_peak_bytes=peak_pending_bytes)
