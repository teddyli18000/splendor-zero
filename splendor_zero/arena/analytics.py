"""Trajectory telemetry and exact paired randomization statistics."""
from collections import Counter
from math import log10

import numpy as np

from splendor_zero.data import CARDS

PROFILE = ("t1", "t2", "t3", "buy_board", "buy_reserved", "reserve_board",
           "reserve_blind", "nobles_claimed", "take_3", "take_2", "take_other",
           "discards", "passes")


class Trajectory:
    def __init__(self):
        self.profile = [Counter(), Counter()]
        self.micro = [[], []]
        self.turns = [[], []]
        self.pending = [0., 0.]

    def record(self, row, action, after, elapsed):
        seat = int(row[1])
        p = self.profile[seat]
        base = 34 + 115*seat
        if action < 15:
            cid = int(row[22+action] if action < 12 else row[base+103+3*(action-12)])
            p[f"t{CARDS[cid][0]}"] += 1
            p["buy_board" if action < 12 else "buy_reserved"] += 1
        elif action < 27:
            p["reserve_board"] += 1
        elif action < 30:
            p["reserve_blind"] += 1
        elif action < 60:
            # Native takes: 5 singles, 10 distinct pairs, 10 triples,
            # 5 doubles of one color.
            p["take_3" if 45 <= action < 55 else "take_2" if action >= 35 else "take_other"] += 1
        elif action == 60:
            p["passes"] += 1
        elif action < 144:
            p["discards"] += 1
        before = int.from_bytes(row[base+112:base+114].tobytes(), "little")
        claimed = int.from_bytes(after[base+112:base+114].tobytes(), "little")
        p["nobles_claimed"] += (claimed & ~before).bit_count()
        self.micro[seat].append(elapsed)
        self.pending[seat] += elapsed
        if row[4:8].tobytes() != after[4:8].tobytes():
            self.turns[seat].append(self.pending[seat])
            self.pending[seat] = 0.

    def finish(self, row):
        return dict(profile=[{k:p[k] for k in PROFILE} for p in self.profile],
                    microstep_seconds=self.micro, completed_turn_seconds=self.turns,
                    bought_cards=[int(row[34+115*s+12]) for s in (0,1)])


def sign_permutation(differences):
    # Exact distribution of sum of independent sign flips, using integer
    # counts (including zero differences). No exponential enumeration.
    counts = Counter({0:1})
    for d in differences:
        next_counts = Counter()
        for total, count in counts.items():
            next_counts[total+d] += count
            next_counts[total-d] += count
        counts = next_counts
    observed = sum(differences)
    denominator = 2**len(differences)
    return dict(two_sided=sum(n for k,n in counts.items() if abs(k)>=abs(observed))/denominator,
                a_greater=sum(n for k,n in counts.items() if k>=observed)/denominator,
                b_greater=sum(n for k,n in counts.items() if k<=observed)/denominator)


def distribution(values):
    if not values:
        return dict(mean=None,p50=None,p95=None,max=None)
    return dict(mean=float(np.mean(values)),p50=float(np.percentile(values,50)),
                p95=float(np.percentile(values,95)),max=max(values))


def average(values):
    return sum(values)/len(values) if values else None


def enrich(report):
    games = report["games"]
    finished = [g for g in games if g["outcome"] is not None]
    a_score = lambda g: g["outcome"][g["a_seat"]]
    paired = [games[i:i+2] for i in range(0,len(games),2)]
    scores = [sum(map(a_score,p)) for p in paired if all(g["outcome"] is not None for g in p)]
    hist = {"2-0":0,"1.5-0.5":0,"1-1":0,"0.5-1.5":0,"0-2":0}
    for score in scores:
        hist[f"{score:g}-{2-score:g}"] += 1
    report["pair_score_histogram"] = hist
    report["completed_pairs"] = len(scores)
    report["permutation_p"] = sign_permutation([int(2*s-2) for s in scores]) if scores and not report["unfinished"] else None
    def elo(p):
        p = min(1-1e-6,max(1e-6,p))
        return 400*log10(p/(1-p))
    report["elo_delta"] = elo(report["score_rate"]) if report["score_rate"] is not None else None
    report["elo_ci95"] = [elo(x) for x in report["ci95"]] if report["ci95"] is not None else None
    for seat in (0,1):
        report[f"a_seat_{seat}_score_rate"] = average([a_score(g) for g in finished if g["a_seat"]==seat])
    report["mean_player_turns_a_wins"] = average([g["turns"]/2 for g in finished if a_score(g)==1])
    report["mean_player_turns_b_wins"] = average([g["turns"]/2 for g in finished if a_score(g)==0])
    report["mean_scores"],report["tie_break_wins"],report["latency"],report["action_profile"] = {},{},{},{}
    report["dag_telemetry"] = {}
    for name in ("A","B"):
        def seat(g):
            return g["a_seat"] if name=="A" else 1-g["a_seat"]
        report["mean_scores"][name] = average([g["scores"][seat(g)] for g in finished])
        report["tie_break_wins"][name] = sum(g["scores"][0]==g["scores"][1] and
             g["outcome"][seat(g)]==1 and g["bought_cards"][seat(g)]<g["bought_cards"][1-seat(g)] for g in finished)
        report["latency"][name] = {kind:distribution([x for g in games for x in g[field][seat(g)]])
            for kind,field in (("microstep","microstep_seconds"),("turn","completed_turn_seconds"))}
        report["action_profile"][name] = {k:average([g["profile"][seat(g)][k] for g in finished]) for k in PROFILE}
        dag_entries = [g["dag_stats"][seat(g)] for g in games if g.get("dag_stats") and g["dag_stats"][seat(g)] is not None]
        if dag_entries:
            hits = sum(e["hits"] for e in dag_entries)
            lookups = sum(e["lookups"] for e in dag_entries)
            report["dag_telemetry"][name] = dict(hits=hits, lookups=lookups, hit_rate=hits / max(1, lookups))
        else:
            report["dag_telemetry"][name] = None
    report["mean_score_diff"] = average([g["scores"][g["a_seat"]]-g["scores"][1-g["a_seat"]] for g in finished])
    return report
