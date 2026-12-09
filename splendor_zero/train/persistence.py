"""Iteration-transactional mmap replay for one training process per output directory.

The active committed file is mapped copy-on-write. Publish the inactive
snapshot first, then latest.pt atomically. An interrupted wave cannot overwrite
the replay generation referenced by the previous checkpoint.
"""
import os
from pathlib import Path

import numpy as np

from splendor_zero.train.replay import Replay, SAMPLE_DTYPE, OWNERSHIP_DTYPE

SCHEMA = "m6a-replay-966-v1"
FILES = ("replay.bin", "replay-alt.bin")


class PersistentReplay(Replay):
    def __init__(self, capacity, output, checkpoint=None, ownership=False):
        self.output = Path(output)
        self.capacity = capacity
        self.ownership = ownership
        self.dtype = OWNERSHIP_DTYPE if ownership else SAMPLE_DTYPE
        self.schema = 'm6b-replay-983-v2' if ownership else SCHEMA
        self.size = self.cursor = 0
        self.restored = False
        checkpoint = checkpoint or {}
        previous = checkpoint.get("replay_file")
        self.current = previous if previous in FILES else None
        path = self.output / self.current if self.current else None
        if (path is not None and path.is_file()
                and checkpoint.get("replay_schema") == self.schema
                and checkpoint.get("replay_capacity") == capacity
                and path.stat().st_size == capacity * self.dtype.itemsize
                and 0 <= checkpoint.get("replay_cursor", -1) < capacity
                and 0 <= checkpoint.get("replay_size", -1) <= capacity):
            self.data = np.memmap(path, mode="c", dtype=self.dtype, shape=(capacity,))
            self.cursor = checkpoint["replay_cursor"]
            self.size = checkpoint["replay_size"]
            self.restored = True
        else:
            # First wave / incompatible replay: keep previous committed file
            # untouched until the new generation and checkpoint are published.
            self.data = np.zeros(capacity, dtype=self.dtype)

    def snapshot(self):
        name = FILES[1] if self.current == FILES[0] else FILES[0]
        path = self.output / name
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            self.data.tofile(stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        self.current = name
        self.data = np.memmap(path, mode="c", dtype=self.dtype, shape=(self.capacity,))
        return dict(replay_schema=self.schema, replay_file=name, replay_capacity=self.capacity,
                    replay_cursor=self.cursor, replay_size=self.size)
