"""Phased self-play, compact replay, AdamW, checkpoint and paired evaluation."""

import argparse
from copy import deepcopy
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
import signal
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from splendor_zero.arena.agents import Baseline, Neural, paired_agents_batched
from splendor_zero.nn import ModelConfig, SetAttention
from splendor_zero.search import SearchConfig, LeafEvaluator, PipelineEvaluator
from splendor_zero.train.async_learner import AsyncLearner
from splendor_zero.train import fresh_value_ce, train_step
from splendor_zero.train.ema import EMA
from splendor_zero.train.muon import MuonAdamW
from splendor_zero.nn.onnx_runtime import load_checkpoint
from splendor_zero.train.checkpoints import Checkpoints
from splendor_zero.train.schedule import ReplayBudget, lr_scheduler, restore_scheduler
from splendor_zero.train.replay import Replay
from splendor_zero.train.persistence import PersistentReplay
from splendor_zero.train.selfplay import selfplay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--target-iterations", type=int, help="absolute final iteration")
    parser.add_argument("--auto-resume", action="store_true", help="resume latest.pt and committed mmap replay")
    parser.add_argument("--crn", action="store_true")
    parser.add_argument("--arena-endgame", action="store_true")
    parser.add_argument("--games", type=int, default=1024)
    parser.add_argument("--pool-slots", type=int, default=256, help="0 selects the synchronous reference path")
    parser.add_argument("--arch-version", type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--ownership-weight", type=float, default=0.075)
    parser.add_argument("--activation", choices=("gelu","relu2"), default="gelu")
    parser.add_argument("--optimizer", choices=("adamw","muon"), default="adamw")
    parser.add_argument("--q-weight", type=float, default=.1)
    parser.add_argument("--hl-weight", type=float, default=.03)
    parser.add_argument("--short-weight", type=float, default=0.)
    parser.add_argument("--opponent-weight", type=float, default=0.)
    parser.add_argument("--cert-weight", type=float, default=.25)
    parser.add_argument("--endgame-cert", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--surprise", action="store_true")
    parser.add_argument("--ema-decay", type=float, help="default .999 for v3, zero for legacy")
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--teacher-games", type=int, default=1024)
    parser.add_argument("--teacher-fast", type=int, default=32)
    parser.add_argument("--teacher-full", type=int, default=256)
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
    parser.add_argument("--double-buffer", action=argparse.BooleanOptionalAction, default=False,
                        help="split total continuous slots into A/B pools (or legacy sync split)")
    parser.add_argument("--async-learner", action="store_true", help="train on ordered completed games while actor is frozen")
    parser.add_argument("--keep-last", type=int, default=3)
    parser.add_argument("--arena-every", type=int, default=5)
    parser.add_argument("--arena-pairs", type=int, default=16)
    parser.add_argument("--arena-sims", type=int, default=128)
    parser.add_argument("--arena-opponent", choices=("l1", "l2"), default="l1")
    parser.add_argument("--arena-seed", type=int, default=900_000_000)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("runs/m6b"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--replay-path", type=Path)
    args = parser.parse_args()
    if args.smoke:
        args.iterations, args.games, args.fast, args.full = 2, 4, 2, 4
        args.d_model, args.layers, args.heads = 32, 1, 4
        if args.teacher_checkpoint:
            args.teacher_games, args.teacher_fast, args.teacher_full = 4, 2, 4
        args.capacity, args.batch_size, args.warmup_games = 4096, 128, 8
        args.lr_warmup_steps, args.lr_cosine_steps = 2, 10
        args.full_prob, args.limit = 0.5, 200
        args.pool_slots = 2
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
    if args.pool_slots < 0:
        parser.error("pool-slots must be nonnegative")
    if args.async_learner and not args.pool_slots:
        parser.error("--async-learner requires continuous pools")
    if args.compile and (args.device == "cpu" or args.eval_only):
        parser.error("--compile requires CUDA self-play")
    if args.target_iterations is not None and args.target_iterations <= 0:
        parser.error("target-iterations must be positive")
    if args.auto_resume and args.replay_path:
        parser.error("--auto-resume manages replay snapshots inside --output; omit --replay-path")
    if args.auto_resume and args.eval_only:
        parser.error("--auto-resume is for training")
    auto_latest = False
    if args.auto_resume:
        latest = args.output / "latest.pt"
        if latest.is_file():
            args.resume = latest
            auto_latest = True
        elif args.resume is None:
            # Upgrade an existing M5 directory without choosing a filename.
            numbered = [p for p in args.output.glob("iteration-*.pt")
                        if p.stem.removeprefix("iteration-").isdigit()]
            if numbered:
                args.resume = max(numbered, key=lambda p: int(p.stem.split("-")[1]))
        if args.target_iterations is None:
            args.target_iterations = args.iterations
    if args.eval_only and not args.resume:
        parser.error("--eval-only requires --resume checkpoint")
    if min(args.d_model, args.layers, args.heads) <= 0 or args.d_model % args.heads:
        parser.error("positive model dimensions and d-model divisible by heads required")
    if not np.isfinite(args.ownership_weight) or args.ownership_weight < 0:
        parser.error("invalid ownership weight")
    if args.ema_decay is not None and not 0 <= args.ema_decay < 1:
        parser.error("ema-decay must be in [0,1)")
    if args.teacher_checkpoint and min(args.teacher_games, args.teacher_fast, args.teacher_full) <= 0:
        parser.error("positive teacher games and budgets required")
    device = torch.device(args.device)
    if args.bf16 and device.type != "cuda":
        parser.error("--bf16 requires CUDA")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    config = ModelConfig(args.d_model, args.layers, args.heads, args.arch_version, args.activation)
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if checkpoint:
        config = ModelConfig.from_checkpoint(checkpoint["config"])
    dense = config.arch_version == 4
    endgame_cert = dense if args.endgame_cert is None else args.endgame_cert
    if not args.eval_only and dense and not args.pool_slots:
        parser.error('v4 requires native continuous pools')
    if not dense and (args.surprise or args.optimizer == 'muon' or endgame_cert):
        parser.error('dense experiments require v4')
    if any(not np.isfinite(w) or w<0 for w in (args.q_weight,args.hl_weight,args.short_weight,args.opponent_weight,args.cert_weight)):
        parser.error('invalid auxiliary loss weight')
    optimizer_kind = checkpoint.get('optimizer_kind','adamw') if checkpoint else args.optimizer
    if checkpoint and args.optimizer != 'adamw' and args.optimizer != optimizer_kind:
        parser.error('optimizer type must match checkpoint')
    model = SetAttention(config).to(device)
    ema = None
    search_config = SearchConfig(args.c_visit, args.c_scale, args.q_norm,
                                 args.max_considered_fast, args.max_considered_full,
                                 args.gumbel_scale, args.crn)
    arena_config = replace(search_config, gumbel_scale=args.arena_gumbel_scale)

    def evaluate():
        return paired_agents_batched(
            Neural(ema.model if ema is not None else model, device, args.arena_sims, args.search_mode, args.bf16, arena_config, args.arena_endgame),
            Baseline(args.arena_sims if args.arena_opponent == "l2" else 0),
            range(args.arena_seed, args.arena_seed + args.arena_pairs),
            limit=args.arena_limit, bootstrap=200 if args.smoke else 2000)

    if args.eval_only:
        model.load_state_dict(checkpoint.get("ema_model") or checkpoint["model"])
        print(json.dumps(dict(arena=evaluate(), search_config=asdict(arena_config),
                              opponent=args.arena_opponent, sims=args.arena_sims)), flush=True)
        return

    optimizer = (MuonAdamW(model,args.lr,args.weight_decay) if optimizer_kind == 'muon' else
                 torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay))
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
        if not auto_latest:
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
        if device.type == "cuda" and checkpoint.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        first_iteration = checkpoint["iteration"]
    decay = args.ema_decay if args.ema_decay is not None else (0.999 if config.arch_version >= 3 else 0.)
    if checkpoint and "ema_decay" in checkpoint and args.ema_decay is None:
        decay = checkpoint["ema_decay"]
    if decay:
        ema = EMA(model, decay, checkpoint.get("ema_model") if checkpoint else None)
    teacher_done = checkpoint.get("teacher_done", 0) if checkpoint else 0
    teacher_spec = checkpoint.get("teacher_spec") if checkpoint else None
    if args.teacher_checkpoint and not checkpoint:
        if config.arch_version not in (3,4):
            parser.error("teacher warm start is only for new v3 training")
        teacher_spec = dict(path=str(args.teacher_checkpoint.resolve()), games=args.teacher_games,
                            fast=args.teacher_fast, full=args.teacher_full)
    if checkpoint and args.teacher_checkpoint and not teacher_spec:
        parser.error("cannot introduce teacher warm start into an existing run")
    if teacher_spec and teacher_done < teacher_spec["games"]:
        teacher = load_checkpoint(teacher_spec["path"], device)
        if teacher.config.arch_version not in (1, 2, 3, 4):
            parser.error("unsupported teacher architecture")
    else:
        teacher = None
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoints = Checkpoints(args.output, args.keep_last)
    if auto_latest:
        checkpoints.reconcile_latest(checkpoint)
    replay = (PersistentReplay(args.capacity, args.output, checkpoint if auto_latest else None, ownership=config.arch_version >= 3, dense=dense, surprise=args.surprise)
              if args.auto_resume else Replay(args.capacity, args.replay_path, ownership=config.arch_version >= 3, dense=dense, surprise=args.surprise))
    restored = args.auto_resume and replay.restored
    budget = ReplayBudget(args.replay_ratio, args.warmup_games)
    if restored:
        budget.completed = checkpoint["replay_budget"]["completed"]
        budget.credit = checkpoint["replay_budget"]["credit"]
    total_updates = checkpoint.get("total_updates", 0) if checkpoint else 0
    target_iteration = (args.target_iterations if args.target_iterations is not None
                        else first_iteration + args.iterations)
    stop_requested = False

    def pause(_signum, _frame):
        nonlocal stop_requested
        if stop_requested:
            raise KeyboardInterrupt
        stop_requested = True
        print("Pause requested; committing current iteration before exit. Ctrl+C again aborts it.",
              flush=True)

    if args.auto_resume:
        signal.signal(signal.SIGINT, pause)
        signal.signal(signal.SIGTERM, pause)
    # Async actor owns independent model storage and stays frozen through
    # the wave. Copy weights in-place only after all requests/updates join.
    actor = deepcopy(model).eval().requires_grad_(False) if args.async_learner else model
    def make_evaluator(network):
        capacity = min(args.games, args.pool_slots) if args.pool_slots else args.games
        if args.pool_slots and args.double_buffer:
            return PipelineEvaluator(network, device, args.bf16, (capacity+1)//2,
                                     compile=args.compile)
        return LeafEvaluator(network, device, args.bf16, capacity, compile=args.compile)
    evaluator = make_evaluator(actor)
    teacher_evaluator = make_evaluator(teacher) if teacher is not None else None
    loss_options = dict(value_weight=args.value_weight, value_smoothing=args.value_smoothing,
                        ownership_weight=args.ownership_weight, q_weight=args.q_weight, hl_weight=args.hl_weight,
                        short_weight=args.short_weight, opponent_weight=args.opponent_weight, cert_weight=args.cert_weight)
    cumulative_seconds = checkpoint.get("cumulative_training_seconds", 0.) if checkpoint else 0.
    cumulative_games = checkpoint.get("cumulative_completed_games", budget.completed) if checkpoint else 0.
    print(json.dumps(dict(parameters=sum(p.numel() for p in model.parameters()),
                          replay_bytes=replay.nbytes, device=str(device),
                          arch_version=config.arch_version, pool_slots=args.pool_slots, compile=args.compile,
                          double_buffer=args.double_buffer, async_learner=args.async_learner,
                          optimizer=optimizer_kind, endgame_cert=endgame_cert, surprise=args.surprise,
                          resumed_iteration=first_iteration, target_iteration=target_iteration,
                          replay_restored=bool(restored), replay_size=replay.size,
                          warmup_completed=budget.completed)), flush=True)
    for iteration in range(first_iteration + 1, target_iteration + 1):
        if stop_requested:
            break
        start = perf_counter()
        teaching = teacher is not None
        wave_games = min(args.games, teacher_spec["games"]-teacher_done) if teaching else args.games
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with (AsyncLearner(model, optimizer, scheduler, ema, replay, rng, device,
                           budget, args.batch_size, args.bf16, **loss_options)
              if args.async_learner else nullcontext()) as learner:
            stats = selfplay(teacher if teaching else actor, replay, rng, device, games=wave_games, players=args.players,
                             fast=teacher_spec["fast"] if teaching else args.fast,
                             full=teacher_spec["full"] if teaching else args.full, full_prob=args.full_prob,
                             mode=args.search_mode, limit=args.limit, bf16=args.bf16,
                             config=replace(search_config, crn=True) if teaching else search_config,
                             double_buffer=args.double_buffer, pool_slots=args.pool_slots,
                             evaluator=teacher_evaluator if teaching else evaluator,
                             on_admit=learner.admit if learner else None, endgame_cert=endgame_cert)
            elapsed = perf_counter() - start
            fresh_ce = fresh_value_ce(actor, replay, stats["samples"],
                                      np.random.default_rng([args.seed, iteration]), device, args.bf16)
            updates = budget.updates(stats["completed"], stats["samples"], args.batch_size)
            update_start = perf_counter()
            metrics = []
            if learner:
                metrics = learner.finish()
                assert learner.issued == updates == len(metrics)
                optimizer_seconds = learner.seconds
                learner_wait_seconds = learner.wait_seconds
            else:
                for _ in range(updates):
                    metrics.append(train_step(model, optimizer, replay, rng, device,
                                              args.batch_size, args.bf16, **loss_options))
                    if ema is not None:
                        ema.update()
                    scheduler.step()
                optimizer_seconds = perf_counter() - update_start
                learner_wait_seconds = 0.
            optimizer_tail_seconds = perf_counter() - update_start
        if args.async_learner:
            # Same tensor addresses: captured actor graphs read new parameters.
            actor.load_state_dict(model.state_dict(), strict=True)
            if device.type == "cuda":
                torch.cuda.current_stream(device).synchronize()
        if teaching:
            teacher_done += wave_games
            if teacher_done >= teacher_spec["games"]:
                teacher = teacher_evaluator = None
        training_seconds = perf_counter()-start
        cumulative_seconds += training_seconds
        cumulative_games += stats["completed"]
        stats.update(training_seconds=training_seconds,
                     training_games_per_minute=60*stats["completed"]/training_seconds,
                     positions_per_second=stats["decisions"]/training_seconds,
                     simulations_per_second=stats["simulations"]/training_seconds if "simulations" in stats else None,
                     nn_rows_per_second=stats["eval_rows"]/elapsed,
                     padding_fraction=stats["padded_rows"]/max(1,stats["eval_rows"]+stats["padded_rows"]),
                     optimizer_tail_seconds=optimizer_tail_seconds,
                     learner_wait_seconds=learner_wait_seconds,
                     cumulative_completed_games=cumulative_games,
                     cumulative_training_seconds=cumulative_seconds)
        if device.type == "cuda":
            stats.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                         cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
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
                              arena_seconds=arena_seconds, teaching=teaching, teacher_done=teacher_done,
                              ema_decay=decay)), flush=True)
        if args.smoke:
            assert stats["completed"] > 0 and stats["full_samples"] > 0
            assert stats["started"] == stats["completed"] + stats["truncated"] == wave_games
            assert stats["eval_rows"] > 0 and stats["mean_leaf_batch"] > 0
            assert np.isfinite(fresh_ce)
            assert all(np.isfinite(v) for m in metrics for v in m.values())
            if iteration == 1:
                assert updates == 0
            if iteration == target_iteration:
                assert total_updates > 0 and report is not None and report["unfinished"] == 0
        replay_state = replay.snapshot() if args.auto_resume else {}
        path = checkpoints.save(dict(config=asdict(config), model=model.state_dict(), optimizer=optimizer.state_dict(),
                        iteration=iteration, rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state(), scheduler=scheduler.state_dict(),
                        schedule_config=schedule_config, total_updates=total_updates,
                        cumulative_training_seconds=cumulative_seconds,
                        cumulative_completed_games=cumulative_games,
                        async_learner=args.async_learner, optimizer_kind=optimizer_kind,
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                        replay_budget=asdict(budget), ema_model=ema.state_dict() if ema is not None else None,
                        ema_decay=decay, teacher_spec=teacher_spec, teacher_done=teacher_done,
                        **replay_state), report, latest=args.auto_resume)
        if args.smoke and iteration == target_iteration:
            assert path.is_file() and checkpoints.best_path.is_file()
            assert len(list(args.output.glob("iteration-*.pt"))) == 1
            print("SMOKE_OK", flush=True)
        if stop_requested:
            print(json.dumps(dict(paused_at=iteration)), flush=True)
            break


if __name__ == "__main__":
    main()
