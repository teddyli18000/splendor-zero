"""Standalone JSON-lines bridge to a user-installed Arkenstone checkout."""
import argparse
import base64
import contextlib
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arkenstone-repo", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--cards", type=Path)
    p.add_argument("--nobles", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--simulations", type=int, default=128)
    p.add_argument("--determinization-pool", type=int, default=4)
    p.add_argument("--c-scale", type=float, default=1.)
    p.add_argument("--c-visit", type=float, default=50.)
    p.add_argument("--candidates", type=int)
    p.add_argument("--auto-candidates", action="store_true")
    p.add_argument("--q-norm", choices=("none", "minmax"), default="none")
    p.add_argument("--gumbel-scale", type=float, default=0.)
    p.add_argument("--progressive-widening", action="store_true")
    p.add_argument("--endgame-solver", action="store_true")
    args = p.parse_args(argv)
    if args.simulations < 0 or (args.cards is None) != (args.nobles is None):
        p.error("nonnegative simulations and both catalog overrides (or neither) required")
    return args


def make_catalog(cards, nobles, args):
    from engine.catalog import Card, Noble, Catalog, COLORS

    if args.cards is not None:
        return Catalog.load(args.cards, args.nobles)
    canonical = ("white", "blue", "green", "red", "black")
    local = tuple(canonical.index(c) for c in COLORS)
    return Catalog(tuple(Card(i, tier, points, COLORS.index(canonical[bonus]),
                              tuple(cost[j] for j in local))
                         for i, (tier, bonus, points, cost) in enumerate(cards)),
                   tuple(Noble(i, points, tuple(req[j] for j in local))
                         for i, (points, req) in enumerate(nobles)))


def initialize(args, message):
    if message.get("op") != "init" or message.get("protocol") != 1 or (message.get("obs_size"), message.get("action_count")) != (494, 149):
        raise ValueError("expected Splendor-Zero V1 init")
    sys.path.insert(0, str(args.arkenstone_repo.resolve()))
    import numpy as np
    import torch
    from agents.neural import NeuralAgent
    from search.gumbel import SearchConfig, gumbel_search
    from eval.splendor_zero_adapter import ArenaAdapter

    torch.set_num_threads(1)
    cards, nobles = message["cards"], message["nobles"]
    catalog = make_catalog(cards, nobles, args)
    tuning = {k: getattr(args, k) for k in
              ("determinization_pool", "c_scale", "c_visit", "candidates", "auto_candidates",
               "q_norm", "gumbel_scale", "progressive_widening", "endgame_solver")}
    config = SearchConfig(simulations=max(1, args.simulations), **tuning)
    agent = NeuralAgent.from_checkpoint(args.checkpoint, device=args.device, amp=args.amp)
    if args.simulations and args.endgame_solver:
        from agents.hybrid import HybridAgent
        hybrid = HybridAgent(agent, mode='always', endgame=True, search=config)
    else:
        hybrid = None

    def policy(obs, mask, rng):
        if mask.bits.bit_count() == 1:
            return next(mask.actions())
        if args.simulations == 0:
            return agent.select_action(obs, mask)
        if hybrid is not None:
            hybrid.rng = rng
            return hybrid.select_action(obs, mask)
        root = agent.decide(obs, mask)
        return gumbel_search(obs, mask, root, agent, rng, config).action

    adapter = ArenaAdapter(catalog, cards, nobles, policy)
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    try:
        commit = subprocess.check_output(["git", "-C", str(args.arkenstone_repo), "rev-parse", "HEAD"],
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    info = dict(ok=True, name="Arkenstone", config=dict(
        checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=digest, git_commit=commit,
        device=args.device, amp=args.amp, simulations=args.simulations,
        cards=str(args.cards) if args.cards else None, nobles=str(args.nobles) if args.nobles else None,
        **tuning))

    def start_game():
        if hybrid is not None:
            hybrid.telemetry.clear()

    def act(message):
        obs = base64.b64decode(message["obs_b64"], validate=True)
        mask = base64.b64decode(message["mask_b64"], validate=True)
        if len(obs) != 494 or len(mask) != 149:
            raise ValueError("wrong observation/mask length")
        rng = np.random.default_rng(message["rng_seed"])
        action = int(adapter(obs, mask, rng))
        if not 0 <= action < 149 or mask[action] != 1:
            raise ValueError("translated action is illegal")
        return dict(action=action)

    return info, act, start_game


def main():
    args = parse_args()
    protocol = sys.stdout

    def send(value):
        print(json.dumps(value, allow_nan=False), file=protocol, flush=True)

    try:
        with contextlib.redirect_stdout(sys.stderr):
            info, act, start_game = initialize(args, json.loads(sys.stdin.readline()))
        send(info)
        for line in sys.stdin:
            message = json.loads(line)
            if message["op"] == "close":
                return
            if message["op"] in ("game_start", "game_end"):
                if message["op"] == "game_start":
                    start_game()
                send(dict(ok=True))
                continue
            if message["op"] != "act":
                raise ValueError("expected act or close")
            with contextlib.redirect_stdout(sys.stderr):
                reply = act(message)
            send(reply)
    except Exception as exc:
        send(dict(error=str(exc)))
        raise


if __name__ == "__main__":
    main()
