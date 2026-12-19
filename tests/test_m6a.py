import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import numpy as np
import pytest
import torch

from splendor_zero import _engine
from splendor_zero.engine import GameBatch
from splendor_zero.inference import SplendorAgent
from splendor_zero.train.persistence import PersistentReplay
from splendor_zero.train.replay import SAMPLE_DTYPE


def test_cache_deduplicates_and_is_bounded():
    calls = []
    def evaluate(obs, mask):
        calls.append(len(obs))
        return np.zeros((len(obs), 149), np.float32), np.tile([.5,.5,0,0], (len(obs),1))
    agent = SplendorAgent(evaluate, cache_size=1)
    obs, mask = GameBatch(2, [7,8]).observations()
    agent.evaluate_cached(obs[[0,0]], mask[[0,0]])
    agent.evaluate_cached(obs[:1], mask[:1])
    assert calls == [1]
    assert agent.cache_hits == 2 and agent.cache_misses == 1
    agent.evaluate_cached(obs[1:], mask[1:])
    agent.evaluate_cached(obs[:1], mask[:1])
    assert calls == [1,1,1] and len(agent.cache) == 1
    agent.reset()
    assert not agent.cache and agent.cache_hits == agent.cache_misses == 0


def test_locked_cap_and_crn():
    obs, mask = GameBatch(2, [7]).observations()
    row = obs[0].tobytes()
    search = _engine.observation_search(row, [9,9], [1,2], True)
    assert search.partial_choice(True) is None
    action = int(np.flatnonzero(mask[0])[0])
    locked = None
    while True:
        indices, rows, masks = search.request()
        if not indices:
            break
        n = len(indices)
        legal = np.frombuffer(masks, np.uint8).reshape(n,149)
        logits = np.full((n,149), -100., np.float32)
        logits[:, action] = np.where(legal[:,action], 100., -100.)
        values = np.tile(np.array([.5,.5,0,0],np.float32),(n,1))
        search.accept(logits.tobytes(),values.tobytes())
        choice = search.partial_choice(True)
        if locked is None and choice is not None:
            locked = choice
    assert locked is not None and locked[1] < 18
    assert search.partial_choice()[0] == locked[0] == action


def test_snapshot_rollback_and_rebuild(tmp_path):
    replay = PersistentReplay(4, tmp_path)
    replay.data["turns_remaining"] = np.arange(4)
    replay.cursor, replay.size = 2,4
    state = replay.snapshot()
    expected = replay.data.copy()
    replay.data["turns_remaining"] = 99
    replay.cursor = 0
    # Hard kill after writing the next snapshot but before latest.pt:
    # old generation still points to the untouched committed file.
    replay.snapshot()
    restored = PersistentReplay(4,tmp_path,state)
    assert restored.restored and restored.cursor == 2 and restored.size == 4
    np.testing.assert_array_equal(restored.data,expected)
    assert not PersistentReplay(5,tmp_path,state).restored
    (tmp_path/state["replay_file"]).unlink()
    assert not PersistentReplay(4,tmp_path,state).restored


@pytest.mark.parametrize('pipeline', [False, True, 'v4'])
def test_same_command_pause_resume(tmp_path, pipeline):
    script = Path(__file__).resolve().parents[1] / "scripts" / "train.py"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", RAYON_NUM_THREADS="2")
    def command(out):
        return [sys.executable,str(script),"--smoke","--auto-resume",
                "--target-iterations","3","--output",str(out)] + (["--double-buffer","--async-learner"] if pipeline else []) + (["--arch-version","4","--surprise","--optimizer","muon","--short-weight",".1","--opponent-weight",".05"] if pipeline=="v4" else [])
    interrupted = tmp_path/"paused"
    proc = subprocess.Popen(command(interrupted),stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,text=True,env=env)
    lines = []
    try:
        for line in proc.stdout:
            lines.append(line)
            if '"iteration": 1' in line and '"updates":' in line:
                proc.send_signal(signal.SIGINT)
                break
        rest,_ = proc.communicate(timeout=60)
        assert proc.returncode == 0, "".join(lines)+rest
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    paused = torch.load(interrupted/"latest.pt",weights_only=False)
    assert 1 <= paused["iteration"] < 3
    result = subprocess.run(command(interrupted),env=env,check=True,
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60)
    header = json.loads(result.stdout.splitlines()[0])
    assert header["resumed_iteration"] == paused["iteration"] and header["replay_restored"]
    assert header["warmup_completed"] == paused["replay_budget"]["completed"]
    reference = tmp_path/"reference"
    subprocess.run(command(reference),env=env,check=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
    a = torch.load(interrupted/"latest.pt",weights_only=False)
    b = torch.load(reference/"latest.pt",weights_only=False)
    assert a["iteration"] == b["iteration"] == 3
    for key in ("scheduler","rng","replay_budget","replay_size","replay_cursor","total_updates","best_arena"):
        assert a[key] == b[key], key
    torch.testing.assert_close(a["model"],b["model"],rtol=0,atol=0)
    torch.testing.assert_close(a["ema_model"],b["ema_model"],rtol=0,atol=0)
    assert a["replay_schema"] == ("m7-v4" if pipeline=="v4" else "m6b-replay-983-v2")
    torch.testing.assert_close(a["optimizer"],b["optimizer"],rtol=0,atol=0)
    torch.testing.assert_close(a["torch_rng"],b["torch_rng"],rtol=0,atol=0)
    assert (interrupted/a["replay_file"]).read_bytes() == (reference/b["replay_file"]).read_bytes()
    assert (interrupted/"best.pt").is_file()
    done = subprocess.run(command(interrupted),env=env,check=True,stdout=subprocess.PIPE,text=True,timeout=60)
    assert json.loads(done.stdout.splitlines()[0])["resumed_iteration"] == 3
    assert '"updates":' not in done.stdout
