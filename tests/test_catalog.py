from collections import Counter

from splendor_zero.data import CARDS, NOBLES, color_automorphisms


def test_card_inventory():
    assert len(CARDS) == len(set(CARDS)) == 90
    assert Counter(tier for tier, *_ in CARDS) == {1: 40, 2: 30, 3: 20}
    assert Counter((tier, bonus) for tier, bonus, *_ in CARDS) == {
        (tier, bonus): count
        for tier, count in ((1, 8), (2, 6), (3, 4))
        for bonus in range(5)
    }
    assert all(len(cost) == 5 and all(0 <= c <= 7 for c in cost)
               for _, _, _, cost in CARDS)
    assert {
        tier: Counter(points for t, _, points, _ in CARDS if t == tier)
        for tier in (1, 2, 3)
    } == {1: {0: 35, 1: 5}, 2: {1: 10, 2: 15, 3: 5}, 3: {3: 5, 4: 10, 5: 5}}
    assert {
        tier: Counter(sum(cost) for t, _, _, cost in CARDS if t == tier)
        for tier in (1, 2, 3)
    } == {1: {3: 10, 4: 15, 5: 15},
          2: {5: 5, 6: 5, 7: 10, 8: 10},
          3: {7: 5, 10: 5, 12: 5, 14: 5}}


def test_nobles():
    assert len(NOBLES) == len(set(NOBLES)) == 10
    assert all(points == 3 and len(cost) == 5 for points, cost in NOBLES)
    assert Counter(tuple(sorted(cost)) for _, cost in NOBLES) == {
        (0, 0, 0, 4, 4): 5, (0, 0, 3, 3, 3): 5,
    }


def test_exact_color_automorphism_group():
    assert color_automorphisms() == ((0, 1, 2, 3, 4),)
