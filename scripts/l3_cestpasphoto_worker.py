"""Opt-in local subprocess; runs only inside the user-installed upstream environment."""
import contextlib
import json
import os
from pathlib import Path
import sys


def main():
    checkout, checkpoint, sims = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    # Keep stdout exclusively for JSON; upstream diagnostics go to stderr.
    protocol = sys.stdout
    os.chdir(checkout)
    sys.path.insert(0, str(checkout))
    with contextlib.redirect_stdout(sys.stderr):
        import numpy as np
        import torch
        from splendor.SplendorGame import SplendorGame
        from splendor.NNet import NNetWrapper
        from splendor.SplendorLogic import all_cards
        from MCTS import MCTS
        from utils import dotdict

        game = SplendorGame()
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        nn_args = dict(lr=None, dropout=0., epochs=None, batch_size=None,
                       learn_rate=None, no_compression=False, q_weight=0.)
        nn_args.update(ckpt["nn_args"])
        net = NNetWrapper(game, nn_args)
        net.load_network(ckpt)
        if net.requestKnowledgeTransfer:
            raise RuntimeError("upstream checkpoint failed strict/compatible loading")
        net.device["inference"] = "cpu"
        net.nnet.eval()
        del ckpt
        catalog = []
        for tier, colors in enumerate(all_cards, 1):
            catalog.append([[(tier, gain[:5].index(1), gain[6], cost[:5])
                             for cost, gain in cards] for cards in colors])
        args = dotdict(dict(numMCTSSims=sims, cpuct=1.0, fpu=0.1, fpu_root=0.0,
                            universes=1, prob_fullMCTS=1., forced_playouts=False,
                            forced_playouts_k=1.5, no_mem_optim=True))
    print(json.dumps(dict(catalog=catalog)), file=protocol, flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            state = np.asarray(request["state"], dtype=np.int8)
            seed = request["seed"]
            with contextlib.redirect_stdout(sys.stderr):
                np.random.seed(seed)
                search = MCTS(game, net, args)
                search.rng = np.random.default_rng(seed)
                valid = game.getValidMoves(state, 0).copy()
                pi, _, _ = search.getActionProb(state, temp=1, force_full_search=True)
            print(json.dumps(dict(policy=list(map(float, pi)), valid=valid.astype(int).tolist())),
                  file=protocol, flush=True)
        except Exception as exc:
            print(json.dumps(dict(error=str(exc))), file=protocol, flush=True)
            return


if __name__ == "__main__":
    main()
