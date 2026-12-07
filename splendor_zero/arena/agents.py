"""Arena agent API. External adapters see only the masked observation and legal mask."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from splendor_zero.engine import GameBatch
from splendor_zero.search import evaluate_search
from splendor_zero.train.selfplay import turn_number
from splendor_zero.arena import summarize


@dataclass(frozen=True)
class Baseline:
    sims: int = 0

    def choose(self, decision, rng):
        return decision.baseline(int(rng.integers(0, 2**64, dtype=np.uint64)), self.sims)


@dataclass
class Neural:
    model: torch.nn.Module
    device: torch.device
    sims: int = 128
    mode: str = "gumbel"
    bf16: bool = False

    def choose(self, decision, rng):
        search = decision.search(self.sims, int(rng.integers(0, 2**64, dtype=np.uint64)), self.mode)
        actions, _ = evaluate_search(search, self.model, self.device, self.bf16)
        return int(actions[0])


@dataclass
class External:
    """Isolated adapter hook; translate canonical observation/actions externally.

    An adapter must enforce rule compatibility and return a legal M1 action.
    No hidden state, external code imports, or silent fallback is provided.
    """
    adapter: object

    def choose(self, decision, rng):
        return int(self.adapter(decision.obs, decision.mask, rng))


@dataclass(frozen=True)
class Decision:
    obs: np.ndarray
    mask: np.ndarray
    baseline: object
    search: object


def play(a, b, seed, agent_seeds, limit=400):
    batch = GameBatch(2, [seed])
    rngs = [np.random.default_rng(s) for s in agent_seeds]
    seconds = [0., 0.]
    turn_counts = [0, 0]
    agents = (a, b)
    while True:
        obs, masks = batch.observations()
        row, mask = obs[0], masks[0]
        turns = turn_number(row)
        outcome = batch.outcomes()[0]
        if outcome is not None or turns >= limit:
            return dict(outcome=outcome, scores=list(batch._native.scores()[0]),
                        turns=turns, seconds=seconds, turn_counts=turn_counts)
        seat = int(row[1])
        start = perf_counter()
        decision = Decision(row, mask,
                            lambda seed, sims: batch._native.baseline(0, seed, sims),
                            lambda sims, seed, mode: batch._native.search([0], [sims], [seed], mode))
        action = int(agents[seat].choose(decision, rngs[seat]))
        if not 0 <= action < len(mask) or not mask[action]:
            raise ValueError(f"agent returned illegal action {action}")
        batch.step([action])
        seconds[seat] += perf_counter() - start
        after, _ = batch.observations()
        turn_counts[seat] += turn_number(after[0]) - turns


def paired_agents(a, b, seeds, limit=400, bootstrap=2000, rng_seed=0):
    """Agent A perspective, independently seeded agents, duplicate setups."""
    rng = np.random.default_rng(rng_seed)
    pairs, games = [], []
    for seed in seeds:
        pair = []
        for seat in (0, 1):
            agent_seeds = [int(x) for x in rng.integers(0, 2**64, size=2, dtype=np.uint64)]
            result = play(a, b, seed, agent_seeds, limit) if seat == 0 else play(b, a, seed, agent_seeds, limit)
            result.update(seed=seed, a_seat=seat, agent_seeds=agent_seeds)
            pair.append(None if result["outcome"] is None else result["outcome"][seat])
            games.append(result)
        pairs.append(pair)
    report = summarize(pairs, bootstrap, rng_seed)
    finished = [g for g in games if g["outcome"] is not None]
    report["first_player_win_rate"] = (
        sum(g["outcome"][0] == 1.0 for g in finished) / len(finished) if finished else None
    )
    for seat in (0, 1):
        group = [g for g in finished if g["a_seat"] == seat]
        report[f"a_seat_{seat}_win_rate"] = (
            sum(g["outcome"][seat] == 1.0 for g in group) / len(group) if group else None
        )
    report["seconds_per_turn"] = {
        name: sum(g["seconds"][g["a_seat"] if name == "A" else 1-g["a_seat"]] for g in games)
        / max(1, sum(g["turn_counts"][g["a_seat"] if name == "A" else 1-g["a_seat"]] for g in games))
        for name in ("A", "B")
    }
    report["games"] = games
    return report
