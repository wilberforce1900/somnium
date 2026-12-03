"""Tests for ITER16 closed-loop scheduled-sampling rollout training."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_loss_on_batch_default_backward_compatible():
    from src.core import WorldModel

    torch.manual_seed(0)
    m1 = WorldModel(d_obs=6, n_actions=4, d_h=16, hidden=8, norm_kind="ln_post")
    m2 = WorldModel(d_obs=6, n_actions=4, d_h=16, hidden=8, norm_kind="ln_post")
    m2.load_state_dict(m1.state_dict())

    obs = torch.randn(4, 5, 6)
    act = torch.randint(0, 4, (4, 5))
    obs_next = torch.randn(4, 5, 6)
    rew = torch.randn(4, 5)

    torch.manual_seed(123)
    l1, p1 = m1.loss_on_batch(obs, act, obs_next, rew)
    torch.manual_seed(123)
    l2, p2 = m2.loss_on_batch(
        obs, act, obs_next, rew, self_feed_prob=0.0, ground_init=False
    )
    assert torch.allclose(l1, l2)
    assert p1 == p2


def test_loss_on_batch_self_feed_finite_and_grads():
    from src.core import WorldModel

    torch.manual_seed(1)
    m = WorldModel(d_obs=6, n_actions=4, d_h=16, hidden=8, norm_kind="ln_post")
    obs = torch.randn(4, 5, 6)
    act = torch.randint(0, 4, (4, 5))
    obs_next = torch.randn(4, 5, 6)
    rew = torch.randn(4, 5)

    loss, parts = m.loss_on_batch(
        obs, act, obs_next, rew, self_feed_prob=1.0, ground_init=True
    )
    assert torch.isfinite(loss)
    assert parts["dec"] >= 0.0
    loss.backward()
    assert m.obs_head.weight.grad is not None
    assert m.obs_head.weight.grad.abs().sum().item() > 0.0


def test_run_iter16_tiny_end_to_end(tmp_path, monkeypatch):
    import experiments.openloop.run_iter16 as R

    monkeypatch.setattr(R, "OUT", tmp_path)
    rec = R.run_iter16(
        0,
        torch.device("cpu"),
        cycles=6,
        batch=8,
        t_win=4,
        hidden=8,
        ep_per_cycle=2,
        wake_batches=2,
    )
    final_path = tmp_path / "iter16_k4_s0.final.json"
    jsonl_path = tmp_path / "iter16_k4_s0.jsonl"
    assert final_path.is_file()
    assert jsonl_path.is_file()

    loaded = json.loads(final_path.read_text(encoding="utf-8"))
    for key in (
        "delta_r2_16_rollout_vs_base",
        "delta_r2_8_rollout_vs_base",
        "delta_r2_1_rollout_vs_base",
        "delta_r2_16_rollout_vs_ar",
        "delta_r2_16_base_vs_ar",
        "compound_base",
        "compound_rollout",
        "compound_ar",
    ):
        assert key in loaded
        assert isinstance(loaded[key], float)
    assert rec["params_som"] > 0


def test_run_iter16b_tiny_end_to_end(tmp_path, monkeypatch):
    import experiments.openloop.run_iter16b as R

    monkeypatch.setattr(R, "OUT", tmp_path)
    rec = R.run_iter16b(
        0,
        torch.device("cpu"),
        cycles=6,
        batch=8,
        t_win=4,
        hidden=8,
        ep_per_cycle=2,
        wake_batches=2,
    )
    final_path = tmp_path / "iter16b_k4_s0.final.json"
    jsonl_path = tmp_path / "iter16b_k4_s0.jsonl"
    assert final_path.is_file()
    assert jsonl_path.is_file()

    loaded = json.loads(final_path.read_text(encoding="utf-8"))
    for key in (
        "delta_r2_16_dual_vs_base",
        "delta_r2_8_dual_vs_base",
        "delta_r2_1_dual_vs_base",
        "delta_r2_16_dual_vs_ar",
        "delta_r2_16_base_vs_ar",
        "compound_base",
        "compound_dual",
        "compound_ar",
    ):
        assert key in loaded
        assert isinstance(loaded[key], float)
    assert rec["params_som"] > 0
