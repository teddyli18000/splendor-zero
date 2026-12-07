"""Classic inventory and exact color automorphisms.

The Rust arrays are the single source of truth. Tuple positions are stable IDs.
"""

from itertools import permutations

from splendor_zero import _engine

COLORS = ("white", "blue", "green", "red", "black")
CARDS = tuple((tier, bonus, points, tuple(cost)) for tier, bonus, points, cost in _engine.cards())
NOBLES = tuple((points, tuple(cost)) for points, cost in _engine.nobles())


def _permute(cost, permutation):
    """Map old color i to new color permutation[i]."""
    result = [0] * 5
    for old, new in enumerate(permutation):
        result[new] = cost[old]
    return tuple(result)


def color_automorphisms():
    """Enumerate every S5 permutation preserving both inventory multisets."""
    original_cards = sorted(CARDS)
    original_nobles = sorted(NOBLES)
    return tuple(
        p
        for p in permutations(range(5))
        if sorted((tier, p[bonus], points, _permute(cost, p))
                  for tier, bonus, points, cost in CARDS) == original_cards
        and sorted((points, _permute(cost, p))
                   for points, cost in NOBLES) == original_nobles
    )
