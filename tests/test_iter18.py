"""Tests for ITER18 MiniGrid symbolic world runner."""
import json
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

minigrid = pytest.importorskip("minigrid")
gym = pytest.importorskip("gymnasium")


def test_minigrid_episode_shapes():
    import experiments.minigrid.run_iter18 as R

    env = gym.make(R.ENV_ID)
    obs, act, obs_next, rew = R.collect_minigrid_episode(env, 16, random.Random(0))
    env.close()
    assert obs.ndim == 2 and obs.shape[1] == R.D_OBS
    assert obs_next.shape == obs.shape
    assert act.shape == (obs.shape[0],)
    assert rew.shape == (obs.shape[0],)
    assert float(obs.max()) <= 1.0 and float(obs.min()) >= 0.0


def test_run_iter18_tiny_and_resume(tmp_path, monkeypatch):
    import experiments.minigrid.run_iter18 as R

    monkeypatch.setattr(R, "OUT", tmp_path)
    rec = R.run_iter18(
        0,
        torch.device("cpu"),
        cycles=4,
        episodes_per_cycle=2,
        horizon=16,
        wake_batches=2,
        batch=8,
        t_win=4,
        dream_pre=4,
        d_h=16,
        hidden=16,
        eval_every=2,
        save_every=2,
        eval_episodes=4,
    )
    final = tmp_path / "iter18_mg_s0.final.json"
    assert final.is_file()
    assert not (tmp_path / "iter18_mg_s0.ckpt.pt").exists()
    loaded = json.loads(final.read_text(encoding="utf-8"))
    for key in ("r2_wake_end", "r2_dream_end", "r2_copy", "learn_margin",
                "cyc_wake", "cyc_dream", "eff", "delta_end"):
        assert key in loaded
    assert rec["params_som"] > 0
