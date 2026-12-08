"""Local-only L3 bridge. Never import upstream engines into the core process."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import subprocess

import numpy as np

from splendor_zero import _engine
from splendor_zero.data import CARDS, NOBLES

CEST_COMMIT = "c027a37f33a69d78c84c956e78b1bd962294b288"
SPENDOO_COMMIT = "7451e107189c726345042a62c67b279bc16d3f64"


def signature(card):
    tier, bonus, points, cost = card
    return int(tier), int(bonus), int(points), tuple(map(int, cost))


def catalog_mapping(catalog):
    """Map canonical card IDs to upstream tier/color/bit positions by semantics."""
    entries = {}
    for tier, colors in enumerate(catalog, 1):
        for color, cards in enumerate(colors):
            for bit, card in enumerate(cards):
                key = signature(card)
                if key in entries or key[:2] != (tier, color):
                    raise ValueError("invalid upstream catalog")
                entries[key] = (tier - 1, color, bit)
    if len(entries) != 90 or set(entries) != set(map(signature, CARDS)):
        raise ValueError("upstream card inventory differs")
    return [entries[signature(c)] for c in CARDS]


# M1 uses increasing bit-mask order within each take cardinality;
# upstream uses lexicographic combinations of color indices.
M1_TAKES = [c for n in range(1, 4) for c in sorted(
    combinations(range(5), n), key=lambda x: sum(1 << i for i in x))]
CEST_TAKES = [c for n in range(1, 4) for c in combinations(range(5), n)]


def encode_cest(obs, mapping, rng):
    """Actor-canonical 56x7 invented world. Opponent blind cards are sampled,
    not recovered; deck bitsets are conditional on that invented world.
    Returns an upstream-action -> canonical-action mapping.
    """
    row = np.asarray(obs, dtype=np.uint8)
    if row[0] != 2 or row[2] != 0:
        raise ValueError("cestpasphoto supports only 2P Main")
    actor = int(row[1])
    blocks = row[34:].reshape(4, 115)[[actor, 1-actor]]
    known = set(int(x) for x in row[22:34] if x != 255)
    reserves = [[], []]
    bought = []
    for seat, block in enumerate(blocks):
        ids = np.flatnonzero(block[13:103]).tolist()
        bought.append(ids)
        known.update(ids)
        for slot, (cid, tier, blind) in enumerate(block[103:112].reshape(3, 3)):
            if tier == 0:
                continue
            cid = int(cid) if seat == 0 or not blind else 255
            reserves[seat].append([slot, cid, int(tier)])
            if cid != 255:
                known.add(cid)
    remaining = [[i for i, c in enumerate(CARDS) if c[0] == tier and i not in known]
                 for tier in (1, 2, 3)]
    for reserve in reserves:
        for entry in reserve:
            if entry[1] == 255:
                candidates = remaining[entry[2]-1]
                entry[1] = candidates.pop(int(rng.integers(len(candidates))))
    state = np.zeros((56, 7), dtype=np.int8)
    state[0, :6] = row[8:14]
    state.view(np.uint8)[0, 6] = int.from_bytes(row[4:8].tobytes(), "little")
    def put_card(offset, cid):
        _, bonus, points, cost = CARDS[cid]
        state[offset, :5] = cost
        state[offset+1, bonus] = 1
        state[offset+1, 6] = points
    def put_noble(offset, nid):
        points, req = NOBLES[nid]
        state[offset, :5] = req
        state[offset, 6] = points

    for i, cid in enumerate(row[22:34]):
        if cid != 255:
            put_card(1 + 2*i, int(cid))
    for tier, candidates in enumerate(remaining):
        if len(candidates) != row[14+tier]:
            raise ValueError("invalid invented deck count")
        for cid in candidates:
            t, color, bit = mapping[cid]
            assert t == tier
            state[25+2*tier, color] += 1
            state.view(np.uint8)[26+2*tier, color] |= 128 >> bit

    # Upstream stores three noble slots, with each claimed noble at its
    # original shared slot. M1 doesn't retain a claimed noble's old slot;
    # reconstruct a consistent assignment from the visible/claimed identities.
    public = [int(x) for x in row[17:22] if x != 255]
    for i, nid in enumerate(public):
        put_noble(31+i, nid)
    next_noble = len(public)
    translation = {i: i for i in range(12)}
    translation.update({i: i+3 for i in range(12, 27)})
    translation.update({30+i: 30+M1_TAKES.index(c) for i, c in enumerate(CEST_TAKES)})
    translation.update({i: i for i in range(55, 60)})
    translation[80] = 60
    for seat, block in enumerate(blocks):
        state[34+seat, :6] = block[:6]
        state[42+seat, :5] = block[6:11]
        state[42+seat, 6] = sum(CARDS[i][2] for i in bought[seat])
        bits = int.from_bytes(block[112:114].tobytes(), "little")
        for nid in range(10):
            if bits & (1 << nid):
                put_noble(36+3*seat+next_noble, nid)
                next_noble += 1
        for compact, (slot, cid, _) in enumerate(reserves[seat]):
            put_card(44+6*seat+2*compact, cid)
            if seat == 0:
                translation[27+compact] = 12+slot
    return state, translation


class Cestpasphoto:
    """External adapter with explicit restricted-root and fallback statistics.

    worker(state, seed) -> (81 probabilities, 81 upstream legal mask).
    Only a local, observation-derived invented world reaches the worker.
    """
    def __init__(self, worker, catalog, worlds=4):
        if worlds < 1:
            raise ValueError("positive invented worlds required")
        self.worker = worker
        self.mapping = catalog_mapping(catalog)
        self.worlds = worlds
        self.counts = Counter()

    def _fallback(self, obs, rng, reason):
        self.counts["fallback"] += 1
        self.counts["fallback_" + reason] += 1
        return int(_engine.observation_baseline(bytes(obs), int(rng.integers(0, 2**64, dtype=np.uint64))))

    def __call__(self, obs, mask, rng):
        if obs[0] != 2:
            raise ValueError("L3 cestpasphoto is 2P only")
        self.counts["decisions"] += 1
        phase = int(obs[2])
        if phase:
            return self._fallback(obs, rng, "discard" if phase == 1 else "noble")
        self.counts["main_decisions"] += 1
        turn = int.from_bytes(obs[4:8].tobytes(), "little")
        if turn >= 124:
            return self._fallback(obs, rng, "upstream_horizon")
        held = int(obs[34+115*int(obs[1]):40+115*int(obs[1])].sum())
        allowed = np.zeros(149, dtype=bool)
        scores = np.zeros(149, dtype=np.float64)
        # Average independent invented worlds. Root legality is public; no
        # actual opponent blind identities or actual deck order are supplied.
        for _ in range(self.worlds):
            state, translation = encode_cest(obs, self.mapping, rng)
            probabilities, valid = self.worker(state, int(rng.integers(0, 2**32)))
            probabilities, valid = np.asarray(probabilities), np.asarray(valid, dtype=bool)
            if probabilities.shape != (81,) or valid.shape != (81,) or not np.isfinite(probabilities).all():
                raise ValueError("invalid upstream response")
            for old, new in translation.items():
                # At 10 gems upstream skips collecting available gold on reserve;
                # M1 collects then discards. Exclude this mismatching transition.
                overflow_reserve = 15 <= new <= 29 and held == 10 and obs[13] > 0
                overflow_take = 30 <= new <= 59 and held + (len(M1_TAKES[new-30]) if new < 55 else 2) > 10
                if mask[new] and valid[old] and not overflow_reserve and not overflow_take:
                    allowed[new] = True
                    scores[new] += max(0.0, float(probabilities[old]))
        self.counts["restricted_root_actions"] += int(np.count_nonzero(mask & ~allowed))
        self.counts["legal_root_actions"] += int(np.count_nonzero(mask))
        if not allowed.any():
            return self._fallback(obs, rng, "no_common_action")
        if not (scores[allowed] > 0).any():
            return self._fallback(obs, rng, "no_common_search_mass")
        return int(np.argmax(np.where(allowed, scores, -np.inf)))

    def report(self):
        result = dict(self.counts)
        result["fallback_rate"] = self.counts["fallback"] / max(1, self.counts["decisions"])
        result["main_fallback_rate"] = (self.counts["fallback"] - self.counts["fallback_discard"] -
                                        self.counts["fallback_noble"]) / max(1, self.counts["main_decisions"])
        return result


class LocalWorker:
    """JSON-lines subprocess in a separate user-installed upstream environment."""
    def __init__(self, python, checkout, checkpoint, sims):
        checkout, checkpoint = Path(checkout).resolve(), Path(checkpoint).resolve()
        version = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
        if version != CEST_COMMIT:
            raise ValueError(f"expected pinned upstream {CEST_COMMIT}, got {version}")
        worker = Path(__file__).resolve().parents[2] / "scripts" / "l3_cestpasphoto_worker.py"
        self.process = subprocess.Popen([str(python), str(worker), str(checkout), str(checkpoint), str(sims)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        try:
            ready = self._read()
            self.catalog = ready["catalog"]
        except BaseException:
            self.close()
            raise

    def _read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("L3 worker exited; inspect its stderr")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def __call__(self, state, seed):
        self.process.stdin.write(json.dumps(dict(state=state.tolist(), seed=seed)) + "\n")
        self.process.stdin.flush()
        result = self._read()
        return result["policy"], result["valid"]

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def spendoo_zero_unavailable():
    raise RuntimeError("spendoo-zero: pinned public tree has no champion checkpoint or license; see docs/L3.md")
