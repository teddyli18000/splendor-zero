"""Offline, full multiset comparison against the three pinned references.

Usage: python scripts/verify_sources.py verified_card_properties.csv SplendorLogic.py catalog.py
"""

import ast
import csv
import sys
from collections import Counter
from pathlib import Path

from splendor_zero.data import CARDS, COLORS, NOBLES, color_automorphisms


def literals(path):
    """Read literal data only; do not execute external code."""
    values = {}
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        elif isinstance(node, ast.AnnAssign):
            target = node.target
        else:
            continue
        if isinstance(target, ast.Name) and target.id in {
            "all_cards_1", "all_cards_2", "all_cards_3", "all_nobles",
            "SPENDEE_CARD_CONSTANTS", "SPENDEE_NOBLE_CONSTANTS",
        }:
            values[target.id] = ast.literal_eval(node.value)
    return values


def compare(csv_path, logic_path, spendee_path):
    with open(csv_path, newline="", encoding="utf-8") as handle:
        physical = Counter(
            (int(row["id"].split("-")[1][1:]),
             COLORS.index(row["id"].split("-")[0]), int(row["prestige_points"]),
             tuple(int(row[c]) for c in COLORS))
            for row in csv.DictReader(handle)
        )
    logic = literals(logic_path)
    logic_cards = Counter(
        (tier, gain[:5].index(1), gain[6], tuple(cost[:5]))
        for tier in (1, 2, 3)
        for color_cards in logic[f"all_cards_{tier}"]
        for cost, gain in color_cards
    )
    logic_nobles = Counter((row[6], tuple(row[:5])) for row in logic["all_nobles"])
    spendee = literals(spendee_path)
    spendee_cards = Counter(
        (row["level"] + 1, row["discount"], row["score"], row["costs"])
        for row in spendee["SPENDEE_CARD_CONSTANTS"]
    )
    spendee_nobles = Counter(
        (row["score"], row["costs"]) for row in spendee["SPENDEE_NOBLE_CONSTANTS"]
    )
    assert Counter(CARDS) == physical == logic_cards == spendee_cards
    assert Counter(NOBLES) == logic_nobles == spendee_nobles
    print("90 development cards match all three references; 10 nobles match both references.")
    print("Exact color automorphisms:", color_automorphisms())


if __name__ == "__main__":
    compare(*sys.argv[1:])
