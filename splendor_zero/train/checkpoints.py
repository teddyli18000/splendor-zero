"""Keep recent checkpoints and the best completed paired Arena result."""

from pathlib import Path
import re

import torch


def atomic_save(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


class Checkpoints:
    def __init__(self, output, keep_last=3):
        self.output = Path(output)
        self.keep_last = keep_last
        self.best_path = self.output / "best.pt"
        self.best = None
        if self.best_path.exists():
            self.best = torch.load(self.best_path, map_location="cpu", weights_only=False)["best_arena"]

    def save(self, state, report):
        score = report["score_rate"] if report and not report["unfinished"] else None
        improved = score is not None and (self.best is None or score > self.best["score_rate"])
        if improved:
            self.best = dict(score_rate=score, iteration=state["iteration"])
        state = dict(state, best_arena=self.best)
        path = self.output / f'iteration-{state["iteration"]:06d}.pt'
        atomic_save(state, path)
        if improved:
            atomic_save(state, self.best_path)
        # Only prune numbered checkpoints, never best.pt or other files.
        numbered = sorted(
            (p for p in self.output.glob("iteration-*.pt")
             if re.fullmatch(r"iteration-\d+\.pt", p.name)),
            key=lambda p: int(p.stem.split("-")[1]),
        )
        for old in numbered[:-self.keep_last]:
            old.unlink()
        return path
