"""Measure real complete-turn wall time, with native environment and chance reveals."""
import argparse
import json
from time import perf_counter

import numpy as np

from splendor_zero.engine import GameBatch
from splendor_zero.inference import SplendorAgent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--onnx", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--trees", type=int, default=8)
    parser.add_argument("--sims-per-tree", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--crn", action="store_true")
    parser.add_argument("--search", choices=("puct", "gumbel", "bifv"), default="puct")
    parser.add_argument("--wave-batch-size", type=int, default=16)
    parser.add_argument("--candidate-cap", type=int, default=None)
    parser.add_argument("--endgame", "--endgame-solver", dest="endgame",
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--early-stop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cache-size", type=int, default=16384)
    args = parser.parse_args()
    options = dict(seconds=args.seconds, trees=args.trees, sims_per_tree=args.sims_per_tree,
                   crn=args.crn, endgame=args.endgame, early_stop=args.early_stop, cache_size=args.cache_size,
                   search=args.search, wave_batch_size=args.wave_batch_size, candidate_cap=args.candidate_cap)
    agent = (SplendorAgent.from_onnx(args.model, provider=args.provider, **options) if args.onnx
             else SplendorAgent.from_checkpoint(args.model, device=args.device, bf16=args.bf16, **options))
    game = GameBatch(2, [args.seed])
    obs, mask = game.observations()
    warm = perf_counter()
    agent.warmup(obs[0], mask[0])
    warm_seconds = perf_counter()-warm
    records = []
    while True:
        obs, mask = game.observations()
        turn = int.from_bytes(obs[0, 4:8].tobytes(), "little")
        if not mask[0].any() or turn >= args.limit:
            break
        start = perf_counter()
        steps = []
        while True:
            if obs[0, 1] == 0:
                action = agent.choose(obs[0], mask[0], deadline=start + args.seconds)
                steps.append(agent.last.copy())
            else:
                action = game._native.baseline(0, args.seed + turn, 0)
            game.step([action])
            obs, mask = game.observations()
            if not mask[0].any() or int.from_bytes(obs[0, 4:8].tobytes(), "little") != turn:
                break
        if steps:
            records.append(dict(turn=turn, seconds=perf_counter()-start,
                                simulations=sum(s["simulations"] for s in steps), microsteps=steps))
    latencies = [r["seconds"] for r in records]
    print(json.dumps(dict(outcome=game.outcomes()[0], warmup_seconds=warm_seconds,
                          budget=args.seconds, search=args.search, wave_batch_size=args.wave_batch_size,
                          candidate_cap=args.candidate_cap, turns=len(records),
                          mean_seconds=float(np.mean(latencies)) if latencies else None,
                          p95_seconds=float(np.percentile(latencies, 95)) if latencies else None,
                          max_seconds=max(latencies, default=None),
                          overruns=sum(x > args.seconds for x in latencies),
                          simulations=sum(r["simulations"] for r in records),
                          microsteps=sum(len(r["microsteps"]) for r in records),
                          cache_hits=agent.cache_hits, cache_misses=agent.cache_misses,
                          cache_hit_rate=agent.cache_hits / max(1, agent.cache_hits + agent.cache_misses),
                          dag_hits=agent.dag_hits, dag_lookups=agent.dag_lookups,
                          dag_hit_rate=agent.dag_hits / max(1, agent.dag_lookups),
                          proven_wins=sum(s['reason'] == 'proven_win' for r in records for s in r['microsteps']),
                          locked_stops=sum(s['reason'] == 'locked_visits' for r in records for s in r['microsteps']),
                          records=None if args.summary_only else records)))


if __name__ == "__main__":
    main()
