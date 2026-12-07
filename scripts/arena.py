"""Small reproducible native baseline benchmark (not a strength claim)."""

import argparse
import json

from splendor_zero import _engine
from splendor_zero.arena import paired_arena


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--sims", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--solo", action="store_true")
    args = parser.parse_args()
    seeds = range(args.seed, args.seed + args.pairs)
    if args.solo:
        result = {seed: _engine.solo_turns(seed, args.limit) for seed in seeds}
    else:
        result = paired_arena(seeds, args.sims, args.limit)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
