"""Phased self-play, compact replay, AdamW, checkpoint and paired evaluation."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from splendor_zero.arena.agents import Baseline, Neural, paired_agents
from splendor_zero.nn import ModelConfig, SetAttention
from splendor_zero.train import train_step
from splendor_zero.train.replay import Replay
from splendor_zero.train.selfplay import selfplay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--games", type=int, default=64)
    parser.add_argument("--players", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument("--fast", type=int, default=16)
    parser.add_argument("--full", type=int, default=128)
    parser.add_argument("--full-prob", type=float, default=0.25)
    parser.add_argument("--search-mode", choices=("gumbel", "puct"), default="gumbel")
    parser.add_argument("--capacity", type=int, default=500_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--arena-every", type=int, default=5)
    parser.add_argument("--arena-pairs", type=int, default=8)
    parser.add_argument("--arena-sims", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("runs/m2"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--replay-path", type=Path)
    args = parser.parse_args()
    if args.smoke:
        args.iterations, args.games, args.fast, args.full = 1, 4, 2, 4
        args.capacity, args.batch_size, args.updates = 4096, 16, 2
        args.full_prob, args.limit = 0.5, 300
        args.arena_every, args.arena_pairs, args.arena_sims = 1, 1, 2
        torch.set_num_threads(1)
    if min(args.iterations, args.games, args.fast, args.full, args.capacity,
           args.batch_size, args.updates, args.limit, args.arena_every,
           args.arena_pairs, args.arena_sims) <= 0 or not 0 < args.full_prob <= 1:
        parser.error("positive sizes/budgets and 0 < full-prob <= 1 required")
    device = torch.device(args.device)
    if args.bf16 and device.type != "cuda":
        parser.error("--bf16 requires CUDA")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    config = ModelConfig(32, 1, 4) if args.smoke else ModelConfig()
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if checkpoint:
        config = ModelConfig(**checkpoint["config"])
    model = SetAttention(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    first_iteration = 0
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        rng.bit_generator.state = checkpoint["rng"]
        torch.set_rng_state(checkpoint["torch_rng"])
        first_iteration = checkpoint["iteration"]
    args.output.mkdir(parents=True, exist_ok=True)
    replay = Replay(args.capacity, args.replay_path)
    print(json.dumps(dict(parameters=sum(p.numel() for p in model.parameters()),
                          replay_bytes=replay.nbytes, device=str(device))), flush=True)
    for iteration in range(first_iteration + 1, first_iteration + args.iterations + 1):
        start = perf_counter()
        stats = selfplay(model, replay, rng, device, games=args.games, players=args.players,
                         fast=args.fast, full=args.full, full_prob=args.full_prob,
                         mode=args.search_mode, limit=args.limit, bf16=args.bf16)
        elapsed = perf_counter() - start
        if not replay.size:
            raise RuntimeError(f"no completed self-play samples: {stats}")
        metrics = [train_step(model, optimizer, replay, rng, device,
                              args.batch_size, args.bf16) for _ in range(args.updates)]
        print(json.dumps(dict(iteration=iteration, **stats, selfplay_seconds=elapsed,
                              replay_size=replay.size, losses=metrics[-1])), flush=True)
        if args.smoke:
            assert stats["completed"] > 0 and stats["full_samples"] > 0
            assert all(np.isfinite(v) for m in metrics for v in m.values())
        if iteration % args.arena_every == 0:
            # Fixed holdout seed namespace, not used to choose self-play seeds.
            report = paired_agents(Neural(model, device, args.arena_sims, args.search_mode, args.bf16),
                                   Baseline(), range(900_000_000, 900_000_000 + args.arena_pairs),
                                   limit=args.limit, bootstrap=200 if args.smoke else 2000)
            print(json.dumps(dict(iteration=iteration, arena=report)), flush=True)
            if args.smoke:
                assert report["unfinished"] == 0
        path = args.output / f"iteration-{iteration:06d}.pt"
        torch.save(dict(config=asdict(config), model=model.state_dict(), optimizer=optimizer.state_dict(),
                        iteration=iteration, rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state()), path)
        if args.smoke:
            assert path.is_file()
            print("SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()
