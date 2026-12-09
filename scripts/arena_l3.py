"""Paired local L3 experiment on the strict M1 engine, not an upstream-rule pit."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from splendor_zero.arena.agents import External, Neural, paired_agents
from splendor_zero.arena.external_l3 import CEST_COMMIT, Cestpasphoto, LocalWorker, spendoo_zero_unavailable
from splendor_zero.nn.onnx_runtime import load_checkpoint
from splendor_zero.search import SearchConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--opponent", choices=("cestpasphoto", "spendoo-zero"), default="cestpasphoto")
    parser.add_argument("--upstream-python")
    parser.add_argument("--checkout")
    parser.add_argument("--upstream-checkpoint", type=Path)
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=930000000)
    parser.add_argument("--sims", type=int, default=128)
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--crn", action="store_true")
    parser.add_argument("--endgame", action="store_true")
    args = parser.parse_args()
    if args.opponent == "spendoo-zero":
        spendoo_zero_unavailable()
    if not all((args.upstream_python, args.checkout, args.upstream_checkpoint)):
        parser.error("provide pinned checkout, upstream Python and trusted checkpoint")
    device = torch.device(args.device)
    model = load_checkpoint(args.checkpoint, device)
    neural = Neural(model, device, args.sims, "gumbel", args.bf16,
                    SearchConfig(c_scale=0.3, gumbel_scale=0.0, crn=args.crn), args.endgame)
    with LocalWorker(args.upstream_python, args.checkout, args.upstream_checkpoint, args.sims) as worker:
        adapter = Cestpasphoto(worker, worker.catalog, args.worlds)
        result = paired_agents(neural, External(adapter), range(args.seed, args.seed+args.pairs))
    print(json.dumps(dict(arena=result, adapter=adapter.report(), upstream_commit=CEST_COMMIT,
                          checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                          upstream_sha256=hashlib.sha256(args.upstream_checkpoint.read_bytes()).hexdigest(),
                          neural_sims=args.sims, upstream_sims_per_world=args.sims,
                          worlds=args.worlds, seed=args.seed, crn=args.crn, endgame=args.endgame, rules="M1 strict; restricted L3 root")))


if __name__ == "__main__":
    main()
