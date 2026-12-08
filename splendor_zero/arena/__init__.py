"""Paired duplicate Arena with seed-pair bootstrap confidence intervals."""

import random

from splendor_zero import _engine


def summarize(pairs, bootstrap=2000, seed=0):
    """Each pair contains two L2-perspective scores (1, .5, 0)."""
    completed = [p for p in pairs if all(x is not None for x in p)]
    results = [x for pair in pairs for x in pair if x is not None]
    wins = results.count(1.0)
    draws = results.count(0.5)
    losses = results.count(0.0)
    missing = 2 * len(pairs) - len(results)
    # No silently dropped or relabeled unfinished games in the primary estimate.
    rate = sum(results) / len(results) if results and not missing else None
    ci = None
    if completed and not missing and bootstrap > 0:
        rng = random.Random(seed)
        means = [sum(pair) / 2 for pair in completed]
        samples = sorted(
            sum(rng.choice(means) for _ in means) / len(means)
            for _ in range(bootstrap)
        )
        ci = [samples[int((bootstrap - 1) * q)] for q in (0.025, 0.975)]
    return dict(wins=wins, draws=draws, losses=losses, unfinished=missing,
                score_rate=rate, ci95=ci, pairs=len(pairs))


def paired_arena(seeds, sims=64, limit=300, bootstrap=2000, rng_seed=0):
    """L2 vs L1, swapped seats with identical setup and independent agent RNGs."""
    rng = random.Random(rng_seed)
    pairs = []
    games = []
    for seed in seeds:
        pair = []
        for l2_seat in (0, 1):
            search = [seat == l2_seat for seat in (0, 1)]
            agent_seeds = [rng.getrandbits(64), rng.getrandbits(64)]
            outcome, scores, turns, seconds = _engine.play_match(
                seed, agent_seeds, search, sims, limit
            )
            pair.append(None if outcome is None else outcome[l2_seat])
            games.append(dict(seed=seed, l2_seat=l2_seat, outcome=outcome,
                              scores=list(scores), turns=turns, seconds=seconds,
                              agent_seeds=agent_seeds))
        pairs.append(pair)
    result = summarize(pairs, bootstrap, rng_seed)
    # Report first-player win rates and L2's own seat-specific win rates.
    finished = [g for g in games if g["outcome"] is not None]
    result["mean_player_turns"] = sum(g["turns"] for g in finished) / (2 * len(finished)) if finished else None
    result["first_player_win_rate"] = (
        sum(g["outcome"][0] == 1.0 for g in finished) / len(finished)
        if finished else None
    )
    for seat in (0, 1):
        group = [g for g in finished if g["l2_seat"] == seat]
        result[f"l2_seat_{seat}_win_rate"] = (
            sum(g["outcome"][seat] == 1.0 for g in group) / len(group)
            if group else None
        )
    result["seconds_per_turn"] = {
        f"L{level}": (
            sum(g["seconds"][g["l2_seat"] if level == 2 else 1 - g["l2_seat"]] for g in games)
            / max(1, sum((g["turns"] + (1 if (g["l2_seat"] if level == 2 else 1-g["l2_seat"]) == 0 else 0)) // 2 for g in games))
        )
        for level in (1, 2)
    }
    result["games"] = games
    return result
