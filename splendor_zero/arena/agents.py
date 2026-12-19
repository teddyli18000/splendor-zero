"""Arena agent API. External adapters see only the masked observation and legal mask."""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import torch

from splendor_zero import _engine
from splendor_zero.engine import GameBatch
from splendor_zero.search import SearchConfig, evaluate_search, LeafEvaluator
from splendor_zero.cache import ObservationCache
from splendor_zero.engine import OBS_SIZE, ACTION_COUNT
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
    config: SearchConfig = field(default_factory=lambda: SearchConfig(gumbel_scale=0.0))
    endgame: bool = False
    wave_batch_size: int = 16
    cache_size: int = 16384

    def __post_init__(self):
        if self.mode not in ("gumbel", "puct", "bifv"):
            raise ValueError(f"unknown search mode: {self.mode}")
        if self.wave_batch_size < 1:
            raise ValueError("wave batch size must be positive")
        self._evaluator = None
        self._cache = ObservationCache(self._evaluate_arrays, self.cache_size)
        self.dag_hits = 0
        self.dag_lookups = 0

    def start_game(self, seed=None):
        self.dag_hits = 0
        self.dag_lookups = 0
        self._cache.clear_cache()

    def _evaluate_arrays(self, obs, mask):
        if self._evaluator is None:
            self._evaluator = LeafEvaluator(self.model, self.device, self.bf16, self.wave_batch_size)
        p, v = self._evaluator((range(len(obs)), obs.tobytes(), mask.tobytes()))
        return np.frombuffer(p, dtype="<f4").reshape(-1, ACTION_COUNT), np.frombuffer(v, dtype="<f4").reshape(-1, 4)

    def _evaluate_request(self, request):
        _, rows, masks = request
        obs = np.frombuffer(rows, dtype=np.uint8).reshape(-1, OBS_SIZE)
        mask = np.frombuffer(masks, dtype=np.uint8).reshape(-1, ACTION_COUNT)
        p, v = self._cache.evaluate_cached(obs, mask)
        return p.astype("<f4", copy=False).tobytes(), v.astype("<f4", copy=False).tobytes()

    def choose(self, decision, rng):
        if self.endgame:
            proven = _engine.observation_endgame(decision.obs.tobytes())
            if proven is not None:
                return proven
        seed = int(rng.integers(0, 2**64, dtype=np.uint64))
        options = self.config.native(self.config.candidates_for(self.mode))
        if self.mode == "gumbel":
            search = _engine.observation_wave_search(decision.obs.tobytes(), self.sims, seed,
                                                    self.config.crn, options, self.wave_batch_size)
        else:
            search = decision.search(self.sims, seed, self.mode, options, self.config.crn)
        actions, _ = evaluate_search(search, self.model, self.device, self.bf16, evaluator=self._evaluate_request)
        hits, lookups = search.dag_stats()
        self.dag_hits += hits
        self.dag_lookups += lookups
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


def play(a, b, seed, agent_seeds, limit=400, *, game_index=0, telemetry=False):
    batch = GameBatch(2, [seed])
    rngs = [np.random.default_rng(s) for s in agent_seeds]
    seconds = [0., 0.]
    turn_counts = [0, 0]
    agents = (a, b)
    if telemetry:
        from splendor_zero.arena.analytics import Trajectory
        trace = Trajectory()
    for seat, (agent, agent_seed) in enumerate(zip(agents, agent_seeds)):
        if hasattr(agent, 'start_game'):
            agent.start_game(agent_seed)
        if hasattr(agent, 'game_start'):
            # Board seed reconstructs the hidden deck. Only the policy seed is public.
            agent.game_start(game_index, agent_seed, seat)
    while True:
        obs, masks = batch.observations()
        row, mask = obs[0], masks[0]
        turns = turn_number(row)
        outcome = batch.outcomes()[0]
        if outcome is not None or turns >= limit:
            result = dict(outcome=outcome, scores=list(batch._native.scores()[0]),
                          turns=turns, seconds=seconds, turn_counts=turn_counts)
            if telemetry:
                result.update(trace.finish(row))
                result["dag_stats"] = [
                    dict(hits=agent.dag_hits, lookups=agent.dag_lookups,
                         hit_rate=agent.dag_hits / max(1, agent.dag_lookups))
                    if hasattr(agent, "dag_hits") and hasattr(agent, "dag_lookups") else None
                    for agent in agents
                ]
            for agent in agents:
                if hasattr(agent, 'game_end'):
                    agent.game_end(result)
            return result
        seat = int(row[1])
        start = perf_counter()
        decision = Decision(row, mask,
                            lambda seed, sims: batch._native.baseline(0, seed, sims),
                            lambda sims, seed, mode, options=None, crn=False: batch._native.search([0], [sims], [seed], mode, options, crn))
        action = int(agents[seat].choose(decision, rngs[seat]))
        if not 0 <= action < len(mask) or not mask[action]:
            raise ValueError(f"agent returned illegal action {action}")
        batch.step([action])
        elapsed = perf_counter() - start
        seconds[seat] += elapsed
        after, _ = batch.observations()
        turn_counts[seat] += turn_number(after[0]) - turns
        if telemetry:
            trace.record(row, action, after[0], elapsed)


def paired_agents(a, b, seeds, limit=400, bootstrap=2000, rng_seed=0, on_pair=None, *, previous_games=(), telemetry=False, game_index_offset=0):
    """Agent A perspective, independently seeded agents, duplicate setups."""
    rng = np.random.default_rng(rng_seed)
    games = list(previous_games)
    pairs = [[None if g['outcome'] is None else g['outcome'][g['a_seat']]
              for g in games[i:i+2]] for i in range(0, len(games), 2)]
    for _ in games:
        rng.integers(0, 2**64, size=2, dtype=np.uint64)
    for seed in seeds:
        pair = []
        for seat in (0, 1):
            agent_seeds = [int(x) for x in rng.integers(0, 2**64, size=2, dtype=np.uint64)]
            sides = (a,b) if seat == 0 else (b,a)
            result = play(*sides, seed, agent_seeds, limit,
                          game_index=game_index_offset+len(games), telemetry=telemetry)
            result.update(seed=seed, a_seat=seat, agent_seeds=agent_seeds)
            pair.append(None if result["outcome"] is None else result["outcome"][seat])
            games.append(result)
        pairs.append(pair)
        if on_pair is not None:
            on_pair(_report(pairs, games.copy(), bootstrap, rng_seed))
    return _report(pairs, games, bootstrap, rng_seed)


def _report(pairs, games, bootstrap, rng_seed):
    report = summarize(pairs, bootstrap, rng_seed)
    finished = [g for g in games if g["outcome"] is not None]
    report["mean_player_turns"] = sum(g["turns"] for g in finished) / (2 * len(finished)) if finished else None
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


def paired_agents_batched(a, b, seeds, limit=400, bootstrap=2000, rng_seed=0):
    """Play paired duplicate games together, grouping each wave by agent.

    Each game keeps its own RNG per seat. Group elapsed time is charged to
    each participating game as decision latency, not divided by group size.
    Whole-batch throughput is measured separately.
    """
    started = perf_counter()
    rng = np.random.default_rng(rng_seed)
    games = []
    for seed in seeds:
        for seat in (0, 1):
            agent_seeds = [int(x) for x in rng.integers(0, 2**64, size=2, dtype=np.uint64)]
            games.append(dict(seed=seed, a_seat=seat, agent_seeds=agent_seeds,
                              seconds=[0., 0.], turn_counts=[0, 0]))
    if not games:
        return _report([], [], bootstrap, rng_seed)
    batch = GameBatch(2, [g["seed"] for g in games])
    rngs = [[np.random.default_rng(s) for s in g["agent_seeds"]] for g in games]
    active = list(range(len(games)))
    while active:
        obs, masks = batch.observations()
        outcomes = batch.outcomes()
        scores = batch._native.scores()
        current = []
        for i in active:
            turns = turn_number(obs[i])
            if outcomes[i] is not None or turns >= limit:
                games[i].update(outcome=outcomes[i], scores=list(scores[i]), turns=turns)
            else:
                current.append(i)
        active = current
        if not active:
            break

        actions = [int(np.flatnonzero(m)[0]) if m.any() else 255 for m in masks]
        for side, agent in enumerate((a, b)):
            indices = [i for i in active if (int(obs[i, 1]) == games[i]["a_seat"]) == (side == 0)]
            if not indices:
                continue
            start = perf_counter()
            if isinstance(agent, Neural):
                if agent.endgame:
                    remaining = []
                    for i in indices:
                        proven = _engine.observation_endgame(obs[i].tobytes())
                        if proven is None:
                            remaining.append(i)
                        else:
                            actions[i] = proven
                            games[i]['seconds'][int(obs[i, 1])] += perf_counter() - start
                    indices = remaining
                    if not indices:
                        continue
                agent_seeds = [int(rngs[i][int(obs[i, 1])].integers(0, 2**64, dtype=np.uint64)) for i in indices]
                search = batch._native.search(
                    indices, [agent.sims] * len(indices), agent_seeds, agent.mode,
                    agent.config.native(agent.config.candidates_for(agent.mode, len(indices))), agent.config.crn)
                choices, _ = evaluate_search(search, agent.model, agent.device, agent.bf16)
                hits, lookups = search.dag_stats()
                agent.dag_hits += hits
                agent.dag_lookups += lookups
                elapsed = perf_counter() - start
                for i, action in zip(indices, choices):
                    actions[i] = int(action)
                    games[i]["seconds"][int(obs[i, 1])] += elapsed
            else:
                for i in indices:
                    start = perf_counter()
                    seat = int(obs[i, 1])
                    decision = Decision(
                        obs[i], masks[i],
                        lambda seed, sims: batch._native.baseline(i, seed, sims),
                        lambda sims, seed, mode, options=None, crn=False: batch._native.search([i], [sims], [seed], mode, options, crn),
                    )
                    actions[i] = int(agent.choose(decision, rngs[i][seat]))
                    games[i]["seconds"][seat] += perf_counter() - start
        for i in active:
            action = actions[i]
            if not 0 <= action < len(masks[i]) or not masks[i, action]:
                raise ValueError(f"agent returned illegal action {action}")
        batch.step(actions)
        after, _ = batch.observations()
        for i in active:
            games[i]["turn_counts"][int(obs[i, 1])] += turn_number(after[i]) - turn_number(obs[i])

    pairs = [[None if g["outcome"] is None else g["outcome"][g["a_seat"]]
              for g in games[i:i+2]] for i in range(0, len(games), 2)]
    report = _report(pairs, games, bootstrap, rng_seed)
    report["wall_seconds"] = perf_counter() - started
    report["games_per_minute"] = 60 * (len(games) - report["unfinished"]) / report["wall_seconds"]
    report["seconds_per_turn_kind"] = "sum of decision-group latencies per game / complete turns"
    return report
