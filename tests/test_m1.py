import numpy as np
import pytest

from splendor_zero import _engine
from splendor_zero.arena import paired_arena, summarize
from splendor_zero.engine import ACTION_COUNT, OBS_SIZE, GameBatch


def test_batch_layout_and_atomic_validation():
    game = GameBatch(2, [42, 43])
    obs, mask = game.observations()
    assert obs.shape == (2, OBS_SIZE)
    assert mask.shape == (2, ACTION_COUNT)
    assert obs.flags.c_contiguous and mask.flags.c_contiguous
    assert not obs.flags.writeable
    assert np.array_equal(obs, GameBatch(2, [42, 43]).observations()[0])
    assert np.all(obs[:, 1] == 0)
    with pytest.raises(ValueError):
        game.step([27, 144])
    assert np.array_equal(obs, game.observations()[0])
    game.step([27, 15])
    after, _ = game.observations()
    # Opponent blind reservation: tier known, card ID masked.
    assert after[0, 34 + 103:34 + 106].tolist() == [255, 1, 1]
    # Public reservation: card identity remains visible.
    assert after[1, 34 + 103] == obs[1, 22]
    assert np.all(after[:, 1] == 1)


def test_bootstrap_pairs():
    report = summarize([(1.0, 0.0), (0.5, 0.5)], bootstrap=100)
    assert report["wins"] == report["losses"] == 1
    assert report["draws"] == 2
    assert report["score_rate"] == 0.5
    assert report["ci95"] == [0.5, 0.5]
    assert summarize([(1.0, None)])["ci95"] is None


def test_native_smoke():
    assert _engine.solo_turns(123, 300) is not None
    report = paired_arena([42], sims=8, limit=300, bootstrap=100)
    assert len(report["games"]) == 2
    assert report["unfinished"] == 0
    assert report["wins"] + report["draws"] + report["losses"] == 2
    assert [g["l2_seat"] for g in report["games"]] == [0, 1]
    print("M1 smoke:", report)
