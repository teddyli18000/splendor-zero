"""Paired duplicate matches with arbitrary trusted local agent plugins."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
from time import perf_counter

import numpy as np
import torch

from splendor_zero.arena.agents import Baseline, Neural, paired_agents
from splendor_zero.arena.plugin import Plugin
from splendor_zero.arena.analytics import enrich
from splendor_zero.engine import GameBatch
from splendor_zero.inference import SplendorAgent
from splendor_zero.nn.onnx_runtime import load_checkpoint
from splendor_zero.search import SearchConfig


class Deployment:
    def __init__(self, agent):
        self.agent = agent
        # Warm the backend on a public synthetic initial position outside match timing.
        obs, mask = GameBatch(2, [0]).observations()
        agent.warmup(obs[0], mask[0])

    def start_game(self, seed):
        self.agent.reset()
        self.agent.rng = np.random.default_rng(seed)

    def choose(self, decision, rng):
        return self.agent.choose(decision.obs, decision.mask)

    @property
    def dag_hits(self):
        return self.agent.dag_hits

    @property
    def dag_lookups(self):
        return self.agent.dag_lookups


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def add_side(parser, side):
    add = lambda name, **kwargs: parser.add_argument(f"--{name}-{side}", **kwargs)
    add("agent", choices=("deploy", "neural", "l0", "l1", "l2", "plugin"), required=True)
    add("checkpoint", type=Path)
    add("onnx", type=Path)
    add("device", choices=("cpu", "cuda"), default="cpu")
    add("bf16", action="store_true")
    add("sims", type=int, help="fixed simulations, or cap per deployment tree")
    add("seconds", type=float, default=5.)
    add("trees", type=int, default=8)
    add("crn", action="store_true")
    add("c-scale", type=float, default=0.5)
    add("q-norm", choices=("none", "minmax"), default="none")
    add("gumbel-scale", type=float, default=0.)
    add("search", choices=("puct", "gumbel", "bifv"), help="default deploy=puct, neural=gumbel")
    add("wave-batch-size", type=int, default=16)
    add("candidate-cap", type=int, default=None, help="root candidate cap (default: gumbel=16, bifv=unlimited)")
    add("cache-size", type=int, default=16384)
    parser.add_argument(f"--endgame-cert-{side}", f"--endgame-solver-{side}",
                        dest=f"endgame_cert_{side}",
                        action=argparse.BooleanOptionalAction, default=None)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(f"--plugin-cmd-{side}")
    group.add_argument(f"--plugin-arg-{side}", action="append",
                       help="repeat with = for arguments beginning with --")


def build(args, side, stack):
    def val(name):
        return getattr(args, name + "_" + side)
    kind = val("agent")
    checkpoint, onnx = val("checkpoint"), val("onnx")
    config = dict(type=kind)
    if kind == "plugin":
        command = val("plugin_arg") or shlex.split(val("plugin_cmd") or "")
        agent = stack.enter_context(Plugin(command, args.plugin_timeout))
        config.update(command=command, timeout=args.plugin_timeout,
                      plugin=agent.info)
    elif kind in ("l0", "l1", "l2"):
        sims = val("sims") if val("sims") is not None else 128
        if kind == "l2" and sims < 1:
            raise ValueError("L2 simulations must be positive")
        # L0 is the solo diagnostic using native L1. Its policy in a
        # paired two-player game is exactly L1, not a separate weaker bot.
        agent = Baseline(sims=sims if kind == "l2" else 0)
        config.update(sims=agent.sims, policy="l2" if kind == "l2" else "l1")
        if kind == "l0":
            config["note"] = "L0 solo policy (L1) in a two-player match"
    else:
        if (checkpoint is None) == (onnx is None) or (kind == "neural" and onnx is not None):
            raise ValueError(f"{kind} requires one checkpoint (deploy also accepts ONNX)")
        sims = val("sims") if val("sims") is not None else (2048 if kind == "deploy" else 128)
        c_scale, gumbel = val("c_scale"), val("gumbel_scale")
        if sims < 1 or not all(math.isfinite(v) and v >= 0 for v in (c_scale, gumbel)):
            raise ValueError("invalid search configuration")
        device, bf16 = val("device"), val("bf16")
        if bf16 and (device != "cuda" or onnx is not None):
            raise ValueError("BF16 requires a CUDA PyTorch checkpoint")
        endgame = val("endgame_cert")
        endgame = (args.endgame_solver or kind == "deploy") if endgame is None else endgame
        config.update(sims=sims, device=device, bf16=bf16, crn=val("crn"),
                      c_scale=c_scale, q_norm=val("q_norm"), endgame_cert=endgame,
                      checkpoint=str(checkpoint or onnx), checkpoint_sha256=digest(checkpoint or onnx))
        mode = val("search") or ("gumbel" if kind == "neural" else "puct")
        wave, cache, candidate_cap = val("wave_batch_size"), val("cache_size"), val("candidate_cap")
        if wave < 1 or cache < 0:
            raise ValueError("invalid wave/cache size")
        if candidate_cap is not None and candidate_cap < 1:
            raise ValueError("invalid candidate cap")
        if mode != "gumbel" and gumbel != 0:
            raise ValueError("gumbel-scale requires Gumbel search")
        if mode == "puct" and candidate_cap is not None:
            raise ValueError("candidate-cap requires Gumbel or BIFV search")
        config.update(search=mode, wave_batch_size=wave, candidate_cap=candidate_cap,
                      cache_size=cache, gumbel_scale=gumbel)
        if kind == "neural":
            agent = Neural(load_checkpoint(checkpoint, device), torch.device(device), sims,
                           mode, bf16, SearchConfig(c_scale=c_scale, q_norm=val("q_norm"),
                           gumbel_scale=gumbel, crn=val("crn"), candidate_cap=candidate_cap),
                           endgame, wave, cache)
        else:
            seconds, trees = val("seconds"), val("trees")
            if not math.isfinite(seconds) or seconds <= 0 or trees < 1:
                raise ValueError("invalid deployment budget")
            options = dict(seconds=seconds, safety=min(.05, seconds/10), trees=trees,
                           sims_per_tree=sims, crn=val("crn"), endgame=endgame,
                           c_scale=c_scale, q_norm=val("q_norm"), search=mode,
                           wave_batch_size=wave, cache_size=cache, gumbel_scale=gumbel,
                           candidate_cap=candidate_cap)
            if onnx:
                provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
                agent = SplendorAgent.from_onnx(onnx, provider=provider, **options)
                config.update(provider=provider, format="onnx")
            else:
                agent = SplendorAgent.from_checkpoint(checkpoint, device=device, bf16=bf16, **options)
                config.update(format="pytorch")
            agent = Deployment(agent)
            config.update(seconds=seconds, trees=trees,
                          sims_kind="single tree total cap = trees * sims" if mode == "gumbel" else "per-tree maximum")
    return agent, config


def publish(path, report):
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)


def scoreboard(report):
    def number(x, digits=3):
        return "N/A" if x is None else f"{x:.{digits}f}"
    def interval(x):
        return "N/A" if x is None else f"[{number(x[0])}, {number(x[1])}]"
    a,b = report["agent_a"],report["agent_b"]
    lines = ["# Paired duplicate Arena", "",
             f"A: {a['type']} ({a.get('plugin',{}).get('name','internal')}); "
             f"B: {b['type']} ({b.get('plugin',{}).get('name','internal')})", "",
             f"Pairs: {report['completed_pairs']}/{report['pairs']}; "
             f"A W-D-L: {report['wins']}-{report['draws']}-{report['losses']}; "
             f"unfinished: {report['unfinished']}", "",
             f"A score: {number(report['score_rate'])}; 95% CI: {interval(report['ci95'])}",
             f"Elo delta (A-B): {number(report['elo_delta'],1)}; 95% CI: {interval(report['elo_ci95'])}",
             f"Paired permutation p (two-sided): {number((report['permutation_p'] or {}).get('two_sided'),6)}",
             f"Mean player turns: {number(report['mean_player_turns'])}; "
             f"A-B mean points: {number(report['mean_score_diff'])}", "",
             "| Metric | A | B |", "|---|---:|---:|"]
    for kind in ("microstep","turn"):
        for metric in ("mean","p50","p95","max"):
            lines.append(f"| {kind} {metric} (s) | " +
                         " | ".join(number(report["latency"][side][kind][metric],6) for side in ("A","B"))+" |")
    for key in report["action_profile"]["A"]:
        lines.append(f"| {key}/game | " +
                     " | ".join(number(report["action_profile"][side][key]) for side in ("A","B"))+" |")
    if report.get("dag_telemetry") and any(report["dag_telemetry"].get(s) for s in ("A", "B")):
        lines.append("| DAG hit rate | " +
                     " | ".join(number((report["dag_telemetry"].get(side) or {}).get("hit_rate")) for side in ("A", "B")) + " |")
    return "\n".join(lines)+"\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endgame-solver", action="store_true",
                        help="enable race proofs for both neural sides unless overridden per side")
    for side in ("a", "b"):
        add_side(parser, side)
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=950000000)
    parser.add_argument("--rng-seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--warmup-pairs", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summary-md", type=Path)
    parser.add_argument("--plugin-timeout", type=float, default=120)
    args = parser.parse_args(argv)
    if args.pairs < 1 or args.limit < 1 or not 0 <= args.seed < args.seed+args.pairs <= 2**64 or args.rng_seed < 0:
        parser.error("invalid pairs, seeds or turn limit")
    if args.warmup_pairs < 0 or args.warmup_pairs > 2**64-args.pairs:
        parser.error("invalid warmup count")
    if args.resume and (args.output is None or not args.output.is_file()):
        parser.error("--resume requires an existing --output report")
    if not args.resume and args.output is not None and args.output.exists():
        parser.error("output exists; use --resume or a different path")
    with ExitStack() as stack:
        a, config_a = build(args, "a", stack)
        b, config_b = build(args, "b", stack)
        provenance = dict(agent_a=config_a, agent_b=config_b, git_commit=git_commit(),
                          seed=args.seed, rng_seed=args.rng_seed, limit=args.limit,
                          warmup_pairs=args.warmup_pairs, requested_pairs=args.pairs,
                          rules="splendor-zero-v1", protocol=1, report_schema=1)
        previous = []
        prior_wall = 0.
        if args.resume:
            saved = json.loads(args.output.read_text(encoding="utf-8"))
            if any(saved.get(k) != v for k,v in provenance.items()):
                raise ValueError("resume configuration/provenance differs from saved report")
            previous = saved["games"]
            if len(previous)%2 or len(previous)>2*args.pairs:
                raise ValueError("resume report does not contain whole pairs")
            expected = [(args.seed+i//2,i%2) for i in range(len(previous))]
            if [(g["seed"],g["a_seat"]) for g in previous] != expected:
                raise ValueError("resume report has incorrect pair sequence")
            prior_wall = saved.get("wall_seconds",0.)
        if args.warmup_pairs and len(previous)<2*args.pairs:
            # Disjoint board seeds and RNG stream, never counted in report.
            warm_seeds = ((args.seed+args.pairs+i) % 2**64 for i in range(args.warmup_pairs))
            paired_agents(a,b,warm_seeds,limit=args.limit,bootstrap=0,
                          rng_seed=args.rng_seed+1,game_index_offset=-2*args.warmup_pairs)
        started = perf_counter()

        def update(report):
            enrich(report)
            report.update(provenance,status="running",wall_seconds=prior_wall+perf_counter()-started)
            publish(args.output,report)
            print(json.dumps({k:report[k] for k in
                  ("pairs","wins","draws","losses","unfinished","score_rate",
                   "mean_player_turns","seconds_per_turn")},allow_nan=False),flush=True)

        result = paired_agents(a,b,range(args.seed+len(previous)//2,args.seed+args.pairs),
                               limit=args.limit,rng_seed=args.rng_seed,on_pair=update,
                               previous_games=previous,telemetry=True)
    enrich(result)
    result.update(provenance,status="complete",wall_seconds=prior_wall+perf_counter()-started)
    publish(args.output,result)
    summary = scoreboard(result)
    if args.summary_md:
        args.summary_md.parent.mkdir(parents=True,exist_ok=True)
        args.summary_md.write_text(summary,encoding="utf-8")
    print(summary,end="",flush=True)
    return result


if __name__ == "__main__":
    main()
