#!/usr/bin/env python
"""ITER19 · P4 Visual World Model (MiniGrid-DoorKey-6x6-v0 RGB 56x56x3).

Pre-registered in ITER19-PLAN.md (2026-12-07).

Compares 3 lockstep arms per seed on bit-identical episodes & wake batches:
  - som_wake: VisualWorldModel (d_h=256, ConvEncoder+ConvDecoder), wake only
  - som_dream: VisualWorldModel + 200 endogenous DreamScheduler batches, then wake
  - ar_cnn: VisualARBaseline (ConvEncoder + GRUCell + ConvDecoder), +/-3% param-matched

Evaluates teacher-forced 1-step (k=1) and open-loop rollout (k=8) R^2 and
compound ratio (mse_k8 / mse_k1). Spot-safe checkpoint/resume every save_every cycles.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.dream import DreamConfig, DreamScheduler, EpisodeBuffer  # noqa: E402
from src.visual import (  # noqa: E402
    VisualARBaseline,
    VisualWorldModel,
    count_params,
    match_ar_width,
)

HERE = Path(__file__).resolve().parent
OUT = HERE

ENV_ID = "MiniGrid-DoorKey-6x6-v0"
TILE_SIZE = 8
IMG_SIZE = 56
C_IN = 3
D_OBS = C_IN * IMG_SIZE * IMG_SIZE
N_ACTIONS = 7


def _rgb_obs_vec(obs_dict: dict) -> torch.Tensor:
    img = np.asarray(obs_dict["image"], dtype=np.float32) / 255.0
    chw = np.transpose(img, (2, 0, 1)).copy()
    return torch.from_numpy(chw.reshape(-1))


def make_rgb_env():
    import gymnasium as gym
    import minigrid  # noqa: F401
    from minigrid.wrappers import RGBImgPartialObsWrapper

    return RGBImgPartialObsWrapper(gym.make(ENV_ID), tile_size=TILE_SIZE)


def collect_rgb_episode(env, horizon: int, rng: random.Random):
    obs_dict, _ = env.reset(seed=rng.randint(0, 10**9))
    obs_l = [_rgb_obs_vec(obs_dict)]
    act_l, rew_l, rare_l = [], [], []
    for _ in range(horizon):
        a = rng.randrange(N_ACTIONS)
        nxt_dict, r, term, trunc, _ = env.step(a)
        obs_l.append(_rgb_obs_vec(nxt_dict))
        act_l.append(a)
        rew_l.append(float(r))
        rare_l.append(bool(r != 0.0))
        if term or trunc:
            break
    while len(act_l) < 2:
        obs_l.append(obs_l[-1])
        act_l.append(0)
        rew_l.append(0.0)
        rare_l.append(False)
    return (
        torch.stack(obs_l),
        torch.tensor(act_l, dtype=torch.long),
        torch.tensor(rew_l, dtype=torch.float32),
        torch.tensor(rare_l, dtype=torch.bool),
    )


def build_eval_buffer(seed: int, n_ep: int = 20, horizon: int = 64) -> EpisodeBuffer:
    env = make_rgb_env()
    rng = random.Random(seed + 999)
    ebuf = EpisodeBuffer(capacity=n_ep + 10)
    for _ in range(n_ep):
        ebuf.add_episode(*collect_rgb_episode(env, horizon, rng))
    env.close()
    return ebuf


def _spawn_h(model, batch_size: int, device: torch.device) -> torch.Tensor:
    if hasattr(model, "substrate"):
        return model.substrate.spawn(batch_size).h
    return model.spawn_h(batch_size, device)


@torch.no_grad()
def eval_k1_and_k8(
    model,
    ebuf: EpisodeBuffer,
    device: torch.device,
    k_open: int = 8,
    batch: int = 32,
    seed: int = 4242,
) -> dict:
    state = torch.get_rng_state()
    torch.manual_seed(seed)
    b = ebuf.sample_windows(batch, k_open, rng=random.Random(seed))
    obs = b["obs"].to(device)
    act = b["act"].to(device)
    obs_next = b["obs_next"].to(device)
    ovar_k1 = float(obs_next.reshape(-1, obs_next.shape[-1]).var(dim=0).mean())
    ovar_k8 = float(obs_next[:, :k_open].reshape(-1, obs_next.shape[-1]).var(dim=0).mean())

    model.eval()
    # Teacher-forced 1-step (k=1)
    h_tf = _spawn_h(model, obs.shape[0], device)
    mse_k1_sum = 0.0
    for t in range(obs.shape[1]):
        h_tf, _ = model.rollout_step(h_tf, obs[:, t], act[:, t])
        pred = model.decode_obs(h_tf)
        mse_k1_sum += float(F.mse_loss(pred, obs_next[:, t]))
    mse_k1 = mse_k1_sum / obs.shape[1]
    r2_k1 = 1.0 - mse_k1 / max(ovar_k1, 1e-8)

    # Open-loop rollout (k=k_open)
    h_ol = _spawn_h(model, obs.shape[0], device)
    mse_k8_sum = 0.0
    cur_obs = obs[:, 0]
    for t in range(k_open):
        h_ol, _ = model.rollout_step(h_ol, cur_obs, act[:, t])
        pred = model.decode_obs(h_ol)
        mse_k8_sum += float(F.mse_loss(pred, obs_next[:, t]))
        cur_obs = pred.clamp(0.0, 1.0)
    mse_k8 = mse_k8_sum / k_open
    r2_k8 = 1.0 - mse_k8 / max(ovar_k8, 1e-8)

    # Native latent-space open-loop rollout (k=k_open)
    if hasattr(model, "rollout_step_latent"):
        h_lat = _spawn_h(model, obs.shape[0], device)
        h_lat, _ = model.rollout_step(h_lat, obs[:, 0], act[:, 0])
        mse_k8_lat_sum = float(F.mse_loss(model.decode_obs(h_lat), obs_next[:, 0]))
        for t in range(1, k_open):
            h_lat, _ = model.rollout_step_latent(h_lat, h_lat, act[:, t])
            mse_k8_lat_sum += float(F.mse_loss(model.decode_obs(h_lat), obs_next[:, t]))
        mse_k8_lat = mse_k8_lat_sum / k_open
        r2_k8_lat = 1.0 - mse_k8_lat / max(ovar_k8, 1e-8)
        comp_lat = mse_k8_lat / max(mse_k1, 1e-8)
    else:
        r2_k8_lat = r2_k8
        comp_lat = mse_k8 / max(mse_k1, 1e-8)

    # Frame-copy baselines
    mse_copy_k1 = float(F.mse_loss(obs, obs_next))
    r2_copy_k1 = 1.0 - mse_copy_k1 / max(ovar_k1, 1e-8)
    obs_copy_k8 = obs[:, :1].expand(-1, k_open, -1)
    mse_copy_k8 = float(F.mse_loss(obs_copy_k8, obs_next[:, :k_open]))
    r2_copy_k8 = 1.0 - mse_copy_k8 / max(ovar_k8, 1e-8)

    torch.set_rng_state(state)
    return {
        "r2_k1": r2_k1,
        "mse_k1": mse_k1,
        "r2_k8": r2_k8,
        "mse_k8": mse_k8,
        "comp": mse_k8 / max(mse_k1, 1e-8),
        "r2_k8_lat": r2_k8_lat,
        "comp_lat": comp_lat,
        "r2_copy_k1": r2_copy_k1,
        "r2_copy_k8": r2_copy_k8,
    }


def _wake_step(model, opt, b: dict, clip: float) -> None:
    model.train()
    opt.zero_grad()
    loss, _ = model.loss_on_batch(b["obs"], b["act"], b["obs_next"], b["rew"])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()


def _cycles_to_tau(curve: list[dict], key: str, tau: float, fallback: int) -> int:
    for row in curve:
        if row[key] >= tau:
            return int(row["cyc"])
    return fallback


def run_iter19(
    seed: int,
    device: torch.device,
    cycles: int = 800,
    episodes_per_cycle: int = 4,
    horizon: int = 64,
    wake_batches: int = 8,
    batch: int = 32,
    t_win: int = 8,
    dream_pre: int = 200,
    d_h: int = 256,
    lr: float = 1e-3,
    clip: float = 1.0,
    eval_every: int = 40,
    save_every: int = 200,
    eval_episodes: int = 20,
    buf_capacity: int = 200,
    lam_dec: float = 0.5,
    lam_ol: float = 0.0,
    cell_kind: str = "linear",
    latent_imagine: bool = False,
    early_eval_every: int = 0,
    tag_suffix: str = "",
) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"iter19_vis_s{seed}{tag_suffix}"
    final_p = OUT / f"{tag}.final.json"
    ckpt_p = OUT / f"{tag}.ckpt.pt"

    torch.manual_seed(seed)
    np.random.seed(seed)
    som_wake = VisualWorldModel(
        n_actions=N_ACTIONS, d_h=d_h, c_in=C_IN, img_size=IMG_SIZE,
        lam_rew=1.0, lam_dec=lam_dec, lam_ol=lam_ol, cell_kind=cell_kind, norm_kind="ln_post",
    ).to(device)
    som_dream = VisualWorldModel(
        n_actions=N_ACTIONS, d_h=d_h, c_in=C_IN, img_size=IMG_SIZE,
        lam_rew=1.0, lam_dec=lam_dec, lam_ol=lam_ol, cell_kind=cell_kind, norm_kind="ln_post",
    ).to(device)
    som_dream.load_state_dict(copy.deepcopy(som_wake.state_dict()))

    d_ar = match_ar_width(som_wake, c_in=C_IN, img_size=IMG_SIZE, n_actions=N_ACTIONS)
    ar_cnn = VisualARBaseline(
        n_actions=N_ACTIONS, d_ar=d_ar, c_in=C_IN, img_size=IMG_SIZE, lam_rew=1.0,
    ).to(device)

    opt_wake = torch.optim.Adam(som_wake.parameters(), lr=lr)
    opt_dream = torch.optim.Adam(som_dream.parameters(), lr=lr)
    opt_ar = torch.optim.Adam(ar_cnn.parameters(), lr=lr)

    buf = EpisodeBuffer(capacity=buf_capacity)
    eval_buf = build_eval_buffer(seed, n_ep=eval_episodes, horizon=horizon)
    ep_rng = random.Random(seed)
    win_rng = random.Random(seed + 100)
    dream_rng = random.Random(seed + 200)
    dcfg = DreamConfig(
        imagination=True,
        consolidation=False,
        reverse_learning=False,
        rehearsal=False,
        batch=batch,
        t_win=t_win,
        latent_imagine=latent_imagine,
    )
    sched = DreamScheduler(som_dream, buf, cfg=dcfg, rng=dream_rng)

    start_cyc = 1
    curve: list[dict] = []
    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        som_wake.load_state_dict(ck["som_wake"])
        som_dream.load_state_dict(ck["som_dream"])
        ar_cnn.load_state_dict(ck["ar_cnn"])
        opt_wake.load_state_dict(ck["opt_wake"])
        opt_dream.load_state_dict(ck["opt_dream"])
        opt_ar.load_state_dict(ck["opt_ar"])
        buf = ck["buf"]
        ep_rng.setstate(ck["ep_rng"])
        win_rng.setstate(ck["win_rng"])
        dream_rng.setstate(ck["dream_rng"])
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["np_rng"])
        curve = ck["curve"]
        start_cyc = ck["cyc"] + 1
        print(f"[{tag}] resumed from cyc={ck['cyc']}")
    else:
        som_dream.train()
        sched.dream_phase(opt_dream, batches_per_component=dream_pre, clip=clip)

    env = make_rgb_env()
    try:
        for cyc in range(start_cyc, cycles + 1):
            for _ in range(episodes_per_cycle):
                buf.add_episode(*collect_rgb_episode(env, horizon, ep_rng))

            for _ in range(wake_batches):
                b = buf.sample_windows(batch, t_win, rng=win_rng)
                _wake_step(som_wake, opt_wake, b, clip)
                _wake_step(som_dream, opt_dream, b, clip)
                _wake_step(ar_cnn, opt_ar, b, clip)

            do_eval = (
                (early_eval_every > 0 and cyc <= 120 and cyc % early_eval_every == 0)
                or (cyc % eval_every == 0)
                or (cyc == cycles)
            )
            if do_eval:
                ew = eval_k1_and_k8(som_wake, eval_buf, device, k_open=t_win, batch=batch)
                ed = eval_k1_and_k8(som_dream, eval_buf, device, k_open=t_win, batch=batch)
                ea = eval_k1_and_k8(ar_cnn, eval_buf, device, k_open=t_win, batch=batch)
                row = {
                    "cyc": cyc,
                    "r2_k1_wake": round(ew["r2_k1"], 4),
                    "r2_k1_dream": round(ed["r2_k1"], 4),
                    "r2_k1_ar": round(ea["r2_k1"], 4),
                    "r2_k8_wake": round(ew["r2_k8"], 4),
                    "r2_k8_dream": round(ed["r2_k8"], 4),
                    "r2_k8_ar": round(ea["r2_k8"], 4),
                    "r2_k8_lat_wake": round(ew["r2_k8_lat"], 4),
                    "r2_k8_lat_dream": round(ed["r2_k8_lat"], 4),
                    "comp_wake": round(ew["comp"], 3),
                    "comp_dream": round(ed["comp"], 3),
                    "comp_ar": round(ea["comp"], 3),
                    "comp_lat_wake": round(ew["comp_lat"], 3),
                    "comp_lat_dream": round(ed["comp_lat"], 3),
                    "r2_copy_k1": round(ew["r2_copy_k1"], 4),
                    "r2_copy_k8": round(ew["r2_copy_k8"], 4),
                }
                curve.append(row)
                print(
                    f"[iter19 s{seed}] c{cyc}/{cycles} "
                    f"k1(w={row['r2_k1_wake']:.4f} d={row['r2_k1_dream']:.4f} ar={row['r2_k1_ar']:.4f} copy={row['r2_copy_k1']:.4f}) "
                    f"k8(d={row['r2_k8_dream']:.4f} lat={row['r2_k8_lat_dream']:.4f} ar={row['r2_k8_ar']:.4f}) "
                    f"comp(d={row['comp_dream']:.2f} lat={row['comp_lat_dream']:.2f} ar={row['comp_ar']:.2f})",
                    flush=True,
                )

            if cyc % save_every == 0 and cyc < cycles:
                torch.save(
                    {
                        "cyc": cyc,
                        "som_wake": som_wake.state_dict(),
                        "som_dream": som_dream.state_dict(),
                        "ar_cnn": ar_cnn.state_dict(),
                        "opt_wake": opt_wake.state_dict(),
                        "opt_dream": opt_dream.state_dict(),
                        "opt_ar": opt_ar.state_dict(),
                        "buf": buf,
                        "ep_rng": ep_rng.getstate(),
                        "win_rng": win_rng.getstate(),
                        "dream_rng": dream_rng.getstate(),
                        "torch_rng": torch.get_rng_state(),
                        "np_rng": np.random.get_state(),
                        "curve": curve,
                    },
                    ckpt_p,
                )
    finally:
        env.close()

    last = curve[-1]
    tau_80 = 0.80 * last["r2_k1_wake"]
    cyc_wake = _cycles_to_tau(curve, "r2_k1_wake", tau_80, cycles)
    cyc_dream = _cycles_to_tau(curve, "r2_k1_dream", tau_80, cycles)
    eff = round(cyc_wake / max(cyc_dream, 1), 4)
    delta_end = round(last["r2_k1_dream"] - last["r2_k1_wake"], 4)

    res = {
        "seed": seed,
        "env_id": ENV_ID,
        "img_size": IMG_SIZE,
        "d_obs": D_OBS,
        "n_actions": N_ACTIONS,
        "d_h": d_h,
        "d_ar": d_ar,
        "cycles": cycles,
        "dream_pre": dream_pre,
        "lam_dec": lam_dec,
        "lam_ol": lam_ol,
        "cell_kind": cell_kind,
        "latent_imagine": latent_imagine,
        "params_som": count_params(som_wake),
        "params_ar": count_params(ar_cnn),
        "r2_copy_k1": last["r2_copy_k1"],
        "r2_copy_k8": last["r2_copy_k8"],
        "r2_k1_som_wake": last["r2_k1_wake"],
        "r2_k1_som_dream": last["r2_k1_dream"],
        "r2_k1_ar": last["r2_k1_ar"],
        "r2_k8_som_wake": last["r2_k8_wake"],
        "r2_k8_som_dream": last["r2_k8_dream"],
        "r2_k8_ar": last["r2_k8_ar"],
        "r2_k8_lat_som_wake": last["r2_k8_lat_wake"],
        "r2_k8_lat_som_dream": last["r2_k8_lat_dream"],
        "comp_som_wake": last["comp_wake"],
        "comp_som_dream": last["comp_dream"],
        "comp_ar": last["comp_ar"],
        "comp_lat_som_wake": last["comp_lat_wake"],
        "comp_lat_som_dream": last["comp_lat_dream"],
        "tau_80pct": round(tau_80, 4),
        "cyc_wake": cyc_wake,
        "cyc_dream": cyc_dream,
        "eff": eff,
        "delta_end": delta_end,
        "curve": curve,
    }
    final_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if ckpt_p.exists():
        ckpt_p.unlink()
    print(f"ITER19 s{seed}: " + json.dumps({k: v for k, v in res.items() if k != "curve"}))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cycles", type=int, default=800)
    ap.add_argument("--d-h", type=int, default=256)
    ap.add_argument("--dream-pre", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--lam-dec", type=float, default=0.5)
    ap.add_argument("--lam-ol", type=float, default=0.0)
    ap.add_argument("--cell-kind", default="linear")
    ap.add_argument("--latent-imagine", action="store_true")
    ap.add_argument("--early-eval-every", type=int, default=0)
    ap.add_argument("--tag-suffix", default="")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = (
        torch.device(a.device)
        if a.device != "auto"
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    run_iter19(
        a.seed,
        dev,
        cycles=a.cycles,
        d_h=a.d_h,
        dream_pre=a.dream_pre,
        eval_every=a.eval_every,
        save_every=a.save_every,
        lam_dec=a.lam_dec,
        lam_ol=a.lam_ol,
        cell_kind=a.cell_kind,
        latent_imagine=a.latent_imagine,
        early_eval_every=a.early_eval_every,
        tag_suffix=a.tag_suffix,
    )


if __name__ == "__main__":
    main()
