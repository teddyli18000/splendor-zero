"""Contiguous actor-observation batches backed by immutable native byte buffers."""

import numpy as np

from splendor_zero import _engine

OBS_SIZE = _engine.OBS_SIZE
ACTION_COUNT = _engine.ACTION_COUNT


class GameBatch:
    def __init__(self, players, seeds):
        self._native = _engine.GameBatch(players, list(seeds))

    def observations(self):
        rows, masks = self._native.observations()
        return (
            np.frombuffer(rows, dtype=np.uint8).reshape(-1, OBS_SIZE),
            np.frombuffer(masks, dtype=np.uint8).reshape(-1, ACTION_COUNT),
        )

    def step(self, actions):
        self._native.step(list(map(int, actions)))

    def outcomes(self):
        return self._native.outcomes()
