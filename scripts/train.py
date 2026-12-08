"""Phased self-play, compact replay, AdamW, checkpoint and paired evaluation."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from splendor_zero.arena.agents import Baseline, Neural, paired_agents_batched
from splendor_zero.nn import ModelConfig, SetAttention
from splendor_zero.search import SearchConfig, LeafEvaluator
from splendor_zero.train import fresh_value_ce, train_step
from splendor_zero.train.checkpoints import Checkpoints
from splendor_zero.train.schedule import ReplayBudget, lr_scheduler, restore_scheduler
from splendor_zero.train.replay import Replay
from splendor_zero.train.selfplay import selfplay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--games", type=int, default=1024)
    parser.add_argument("--pool-slots", type=int, default=256, help="0 selects the synchronous reference path")
    parser.add_argument("--arch-version", type=int, choices=(1, 2), default=2)
    parser.add_argument("--compile", action="store_true", help="compile fixed-size self-play inference")
    parser.add_argument("--players", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument("--fast", type=int, default=16)
    parser.add_argument("--full", type=int, default=128)
    parser.add_argument("--full-prob", type=float, default=0.25)
    parser.add_argument("--search-mode", choices=("gumbel", "puct"), default="gumbel")
    parser.add_argument("--capacity", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--replay-ratio", type=float, default=1.0)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--value-smoothing", type=float, default=0.02)
    parser.add_argument("--warmup-games", type=int, default=256)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lr-warmup-steps", type=int, default=0)
    parser.add_argument("--lr-cosine-steps", type=int, default=0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--c-visit", type=float, default=50.0)
    parser.add_argument("--c-scale", type=float, default=0.5)
    parser.add_argument("--q-norm", choices=("none", "minmax"), default="none")
    parser.add_argument("--max-considered-fast", type=int, default=8)
    parser.add_argument("--max-considered-full", type=int, default=16)
    parser.add_argument("--gumbel-scale", type=float, default=1.0)
    parser.add_argument("--arena-gumbel-scale", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--arena-limit", type=int, default=400)
    parser.add_argument("--double-buffer", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--keep-last", type=int, default=3)
    parser.add_argument("--arena-every", type=int, default=5)
    parser.add_argument("--arena-pairs", type=int, default=16)
    parser.add_argument("--arena-sims", type=int, default=128)
    parser.add_argument("--arena-opponent", choices=("l1", "l2"), default="l1")
    parser.add_argument("--arena-seed", type=int, default=900_000_000)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("runs/m5a"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--replay-path", type=Path)
    args = parser.parse_args()
    if args.smoke:
        args.iterations, args.games, args.fast, args.full = 2, 4, 2, 4
        args.capacity, args.batch_size, args.warmup_games = 4096, 128, 8
        args.lr_warmup_steps, args.lr_cosine_steps = 2, 10
        args.full_prob, args.limit = 0.5, 200
        args.pool_slots = 2
        args.double_buffer = False
        args.keep_last = 1
        args.arena_every, args.arena_pairs, args.arena_sims = 1, 1, 2
        torch.set_num_threads(1)
    if min(args.iterations, args.games, args.fast, args.full, args.capacity,
           args.batch_size, args.limit, args.arena_limit, args.keep_last, args.arena_every,
           args.arena_pairs, args.arena_sims, args.max_considered_fast,
           args.max_considered_full) <= 0 or not 0 < args.full_prob <= 1:
        parser.error("positive sizes/budgets and 0 < full-prob <= 1 required")
    if args.warmup_games < 0 or min(args.lr_warmup_steps, args.lr_cosine_steps) < 0:
        parser.error("warmup and scheduler lengths must be nonnegative")
    if not all(np.isfinite(x) and x >= 0 for x in (
            args.replay_ratio, args.weight_decay, args.c_visit, args.c_scale,
            args.gumbel_scale, args.arena_gumbel_scale)) or args.replay_ratio == 0:
        parser.error("invalid replay/search/optimizer parameters")
    if not (np.isfinite(args.value_weight) and args.value_weight >= 0
            and 0 <= args.value_smoothing <= 1 and 0 < args.min_lr_ratio <= 1):
        parser.error("invalid value weight, smoothing or minimum LR ratio")
    if args.pool_slots < 0 or (args.pool_slots and args.double_buffer):
        parser.error("double-buffer requires --pool-slots 0; pool-slots must be nonnegative")
    if args.compile and (args.device == "cpu" or args.eval_only):
        parser.error("--compile requires CUDA self-play")
    if args.eval_only and not args.resume:
        parser.error("--eval-only requires --resume checkpoint")
    device = torch.device(args.device)
    if args.bf16 and device.type != "cuda":
        parser.error("--bf16 requires CUDA")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    config = ModelConfig(32, 1, 4, args.arch_version) if args.smoke else ModelConfig(arch_version=args.arch_version)
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if checkpoint:
        config = ModelConfig.from_checkpoint(checkpoint["config"])
    model = SetAttention(config).to(device)
    search_config = SearchConfig(args.c_visit, args.c_scale, args.q_norm,
                                 args.max_considered_fast, args.max_considered_full,
                                 args.gumbel_scale)
    arena_config = replace(search_config, gumbel_scale=args.arena_gumbel_scale)

    def evaluate():
        return paired_agents_batched(
            Neural(model, device, args.arena_sims, args.search_mode, args.bf16, arena_config),
            Baseline(args.arena_sims if args.arena_opponent == "l2" else 0),
            range(args.arena_seed, args.arena_seed + args.arena_pairs),
            limit=args.arena_limit, bootstrap=200 if args.smoke else 2000)

    if args.eval_only:
        model.load_state_dict(checkpoint["model"])
        print(json.dumps(dict(arena=evaluate(), search_config=asdict(arena_config),
                              opponent=args.arena_opponent, sims=args.arena_sims)), flush=True)
        return

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule_config = dict(warmup_steps=args.lr_warmup_steps, cosine_steps=args.lr_cosine_steps,
                           min_lr_ratio=args.min_lr_ratio)
    if checkpoint and checkpoint.get("schedule_config") is not None:
        schedule_config = dict(checkpoint["schedule_config"])
        schedule_config.setdefault("min_lr_ratio", args.min_lr_ratio)
    scheduler = lr_scheduler(optimizer, **schedule_config)
    first_iteration = 0
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        for group in optimizer.param_groups:
            group["weight_decay"] = args.weight_decay
        if checkpoint.get("scheduler") is not None:
            restore_scheduler(scheduler, checkpoint["scheduler"])
        else:
            # M2 checkpoints have no scheduler. Start the new schedule at step 0.
            for group, rate in zip(optimizer.param_groups, scheduler.get_last_lr()):
                group["lr"] = rate
        rng.bit_generator.state = checkpoint["rng"]
        torch.set_rng_state(checkpoint["torch_rng"])
        first_iteration = checkpoint["iteration"]
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoints = Checkpoints(args.output, args.keep_last)
    replay = Replay(args.capacity, args.replay_path)
    budget = ReplayBudget(args.replay_ratio, args.warmup_games)
    total_updates = 0
    evaluator = LeafEvaluator(model, device, args.bf16,
                              min(args.games, args.pool_slots) if args.pool_slots else args.games,
                              compile=args.compile)
    print(json.dumps(dict(parameters=sum(p.numel() for p in model.parameters()),
                          replay_bytes=replay.nbytes, device=str(device),
                          arch_version=config.arch_version, pool_slots=args.pool_slots, compile=args.compile)), flush=True)
    for iteration in range(first_iteration + 1, first_iteration + args.iterations + 1):
        start = perf_counter()
        stats = selfplay(model, replay, rng, device, games=args.games, players=args.players,
                         fast=args.fast, full=args.full, full_prob=args.full_prob,
                         mode=args.search_mode, limit=args.limit, bf16=args.bf16, config=search_config,
                         double_buffer=args.double_buffer, pool_slots=args.pool_slots, evaluator=evaluator)
        elapsed = perf_counter() - start
        fresh_ce = fresh_value_ce(model, replay, stats["samples"],
                                  np.random.default_rng([args.seed, iteration]), device, args.bf16)
        updates = budget.updates(stats["completed"], stats["samples"], args.batch_size)
        update_start = perf_counter()
        metrics = []
        for _ in range(updates):
            metrics.append(train_step(model, optimizer, replay, rng, device,
                                      args.batch_size, args.bf16, value_weight=args.value_weight,
                                      value_smoothing=args.value_smoothing))
            scheduler.step()
        optimizer_seconds = perf_counter() - update_start
        total_updates += updates
        mean = {key: sum(m[key] for m in metrics) / len(metrics)
                for key in metrics[0]} if metrics else None
        reads = updates * args.batch_size
        report = None
        arena_seconds = 0.0
        if updates and iteration % args.arena_every == 0:
            arena_start = perf_counter()
            report = evaluate()
            arena_seconds = perf_counter() - arena_start
            print(json.dumps(dict(iteration=iteration, arena=report)), flush=True)
        print(json.dumps(dict(iteration=iteration, **stats, replay_size=replay.size,
                              warmup_completed=budget.completed,
                              warming_up=budget.completed < budget.warmup_games,
                              updates=updates, sample_reads=reads,
                              reads_per_new_sample=reads / stats["samples"] if stats["samples"] else None,
                              losses=mean, fresh_value_ce=fresh_ce, lr=optimizer.param_groups[0]["lr"],
                              selfplay_seconds=elapsed, games_per_minute=60 * stats["completed"] / elapsed,
                              optimizer_seconds=optimizer_seconds,
                              arena_seconds=arena_seconds)), flush=True)
        if args.smoke:
            assert stats["completed"] > 0 and stats["full_samples"] > 0
            assert stats["started"] == stats["completed"] + stats["truncated"] == args.games
            assert stats["eval_rows"] > 0 and stats["mean_leaf_batch"] > 0
            assert np.isfinite(fresh_ce)
            assert all(np.isfinite(v) for m in metrics for v in m.values())
            if iteration == first_iteration + 1:
                assert updates == 0
            if iteration == first_iteration + args.iterations:
                assert total_updates > 0 and report is not None and report["unfinished"] == 0
        path = checkpoints.save(dict(config=asdict(config), model=model.state_dict(), optimizer=optimizer.state_dict(),
                        iteration=iteration, rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state(), scheduler=scheduler.state_dict(),
                        schedule_config=schedule_config), report)
        if args.smoke and iteration == first_iteration + args.iterations:
            assert path.is_file() and checkpoints.best_path.is_file()
            assert len(list(args.output.glob("iteration-*.pt"))) == 1
            print("SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()
