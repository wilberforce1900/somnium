"""Unit & smoke tests for ITER19 P4 Visual World Model."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dream import DreamConfig, DreamScheduler, EpisodeBuffer  # noqa: E402
from src.visual import (  # noqa: E402
    VisualARBaseline,
    VisualWorldModel,
    count_params,
    match_ar_width,
)


def test_visual_world_model_and_dream_compat():
    m = VisualWorldModel(n_actions=7, d_h=128, c_in=3, img_size=56)
    assert m.d_obs == 3 * 56 * 56
    obs = torch.rand(2, 4, m.d_obs)
    act = torch.randint(0, 7, (2, 4))
    obs_next = torch.rand(2, 4, m.d_obs)
    rew = torch.zeros(2, 4)
    loss, parts = m.loss_on_batch(obs, act, obs_next, rew)
    assert loss.isfinite()
    assert "dec" in parts

    buf = EpisodeBuffer(capacity=10)
    sched = DreamScheduler(
        m, buf, cfg=DreamConfig(imagination=True, consolidation=False,
                                reverse_learning=False, rehearsal=False,
                                batch=4, t_win=4)
    )
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    st = sched.dream_phase(opt, batches_per_component=1, clip=1.0)
    assert "imagination" in st


def test_visual_ar_param_matching():
    som = VisualWorldModel(n_actions=7, d_h=256, c_in=3, img_size=56)
    d_ar = match_ar_width(som, c_in=3, img_size=56, n_actions=7)
    ar = VisualARBaseline(n_actions=7, d_ar=d_ar, c_in=3, img_size=56)
    rel = abs(count_params(ar) - count_params(som)) / count_params(som)
    assert rel <= 0.03


def test_iter19_smoke_and_resume(tmp_path, monkeypatch):
    import experiments.visual.run_iter19 as r19

    monkeypatch.setattr(r19, "OUT", tmp_path)
    dev = torch.device("cpu")
    res1 = r19.run_iter19(
        seed=0,
        device=dev,
        cycles=2,
        episodes_per_cycle=2,
        horizon=12,
        wake_batches=1,
        batch=4,
        t_win=4,
        dream_pre=2,
        d_h=64,
        eval_every=1,
        save_every=1,
        eval_episodes=4,
        buf_capacity=10,
        tag_suffix="_smoke",
    )
    assert (tmp_path / "iter19_vis_s0_smoke.final.json").exists()
    assert res1["cycles"] == 2
    assert len(res1["curve"]) == 2
    assert abs(res1["params_ar"] - res1["params_som"]) / res1["params_som"] <= 0.05


def test_visual_gated_and_latent_imagine_preserves_encoder():
    som = VisualWorldModel(
        n_actions=7, d_h=128, c_in=3, img_size=56, lam_dec=20.0, cell_kind="gated"
    )
    d_ar = match_ar_width(som, c_in=3, img_size=56, n_actions=7)
    ar = VisualARBaseline(n_actions=7, d_ar=d_ar, c_in=3, img_size=56)
    rel = abs(count_params(ar) - count_params(som)) / count_params(som)
    assert rel <= 0.03

    buf = EpisodeBuffer(capacity=10)
    sched = DreamScheduler(
        som,
        buf,
        cfg=DreamConfig(
            imagination=True,
            consolidation=False,
            reverse_learning=False,
            rehearsal=False,
            batch=4,
            t_win=4,
            latent_imagine=True,
        ),
    )
    som.zero_grad()
    loss, _ = sched.imagine_loss()
    loss.backward()
    assert all(p.grad is None for p in som.encoder.parameters())
    assert any(p.grad is not None for p in som.substrate.parameters())


def test_visual_lam_ol_and_latent_eval():
    import experiments.visual.run_iter19 as r19

    som = VisualWorldModel(
        n_actions=7, d_h=64, c_in=3, img_size=56, lam_dec=20.0, lam_ol=0.3, cell_kind="gated"
    )
    obs = torch.rand(2, 4, som.d_obs)
    act = torch.randint(0, 7, (2, 4))
    obs_next = torch.rand(2, 4, som.d_obs)
    rew = torch.zeros(2, 4)
    loss, parts = som.loss_on_batch(obs, act, obs_next, rew)
    assert loss.isfinite()
    assert "ol" in parts and parts["ol"] >= 0.0

    buf = EpisodeBuffer(capacity=8)
    for _ in range(4):
        buf.add_episode(
            torch.rand(6, som.d_obs),
            torch.randint(0, 7, (5,)),
            torch.zeros(5),
            torch.zeros(5, dtype=torch.bool),
        )
    ev = r19.eval_k1_and_k8(som, buf, torch.device("cpu"), k_open=4, batch=2)
    assert "r2_k8_lat" in ev and torch.isfinite(torch.tensor(ev["r2_k8_lat"]))
