"""Frozen-model CPU/GPU throughput matrix; no training or checkpoint mutation."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from splendor_zero.nn.onnx_runtime import load_checkpoint
from splendor_zero.search import PipelineEvaluator, SearchConfig
from splendor_zero.train.replay import Replay
from splendor_zero.train.selfplay import selfplay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--games", type=int, default=4096)
    p.add_argument("--slots", type=int, nargs="+", default=[256,512,1024])
    p.add_argument("--waves", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fast", type=int, default=16)
    p.add_argument("--full", type=int, default=128)
    p.add_argument("--full-prob", type=float, default=.25)
    p.add_argument("--c-scale", type=float, default=.3)
    p.add_argument("--crn", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(args.games,args.waves,args.fast,args.full,*args.slots) <= 0:
        p.error("positive games/waves/budgets/slots required")
    device = torch.device(args.device)
    model = load_checkpoint(args.checkpoint,device).eval().requires_grad_(False)
    with args.checkpoint.open('rb') as f:
        checkpoint_sha256 = hashlib.file_digest(f, 'sha256').hexdigest()
    provenance = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=checkpoint_sha256,
                      model_config=vars(model.config), torch_version=str(torch.__version__),
                      device=str(device), bf16=args.bf16, compile=args.compile, seed=args.seed,
                      games=args.games, fast=args.fast, full=args.full, full_prob=args.full_prob,
                      crn=args.crn, c_scale=args.c_scale)
    records = []
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for per_pool in args.slots:
        for count in (1,2):
            slots = count*per_pool
            if slots > args.games:
                continue
            evaluator = PipelineEvaluator(model,device,args.bf16,per_pool,args.compile,pools=count)
            # Same seeds and same physical per-pool batch in each comparison.
            # Small ring sufficient for frozen collection; no learner reads.
            replay = Replay(4096,ownership=model.config.arch_version>=3,dense=model.config.arch_version==4)
            for wave in range(args.waves+1):
                if device.type=="cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                started = perf_counter()
                stats = selfplay(model,replay,np.random.default_rng([args.seed,wave]),device,
                                 games=args.games,pool_slots=slots,double_buffer=count==2,
                                 fast=args.fast,full=args.full,full_prob=args.full_prob,
                                 config=SearchConfig(c_scale=args.c_scale,crn=args.crn),bf16=args.bf16,
                                 evaluator=evaluator)
                seconds = perf_counter()-started
                row = dict(pools=count,slots=slots,per_pool=per_pool,wave=wave,
                           warmup=wave==0,seconds=seconds,**stats)
                row.update(games_per_minute=60*stats["completed"]/seconds,
                           positions_per_second=stats["decisions"]/seconds,
                           simulations_per_second=stats["simulations"]/seconds,
                           nn_rows_per_second=stats["eval_rows"]/seconds,
                           padding_fraction=stats["padded_rows"]/max(1,stats["eval_rows"]+stats["padded_rows"]))
                if device.type=="cuda":
                    free,total = torch.cuda.mem_get_info(device)
                    row.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                               cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                               device_used_at_barrier_bytes=total-free)
                records.append(row)
                print(json.dumps(row),flush=True)
                args.output.write_text(json.dumps(dict(config=provenance, waves=records),indent=2),encoding="utf-8")
            del evaluator
            if device.type=="cuda":
                torch.cuda.empty_cache()


if __name__=="__main__":
    main()
