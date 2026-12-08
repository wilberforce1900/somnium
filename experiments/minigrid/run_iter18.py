#!/usr/bin/env python
"""ITER18 · P3 Out-of-Grid Symbolic World (MiniGrid-DoorKey-6x6-v0).

Pre-registered in ITER18-PLAN.md (2026-12-06).

Stage 1 (L1): 3-seed learnability gate (dec_r2 >= 0.50 and >= r2_copy + 0.10).
Stage 2 (G1/G2): dream_first (200 endogenous DreamScheduler batches) vs wake_only
  on lockstep bit-identical MiniGrid episodes and batches.

Includes Spot-safe mid-run checkpoint/resume every `save_every` cycles.

Usage:
  python experiments/minigrid/run_iter18.py --seed 0 --device cuda
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.core import WorldModel  # noqa: E402
from src.dream import DreamConfig, DreamScheduler, EpisodeBuffer  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE

ENV_ID = "MiniGrid-DoorKey-6x6-v0"
D_OBS = 147  # 7 * 7 * 3 symbolic egocentric view
N_ACTIONS = 7


def _obs_vec(obs_dict: dict) -> torch.Tensor:
    arr = np.asarray(obs_dict["image"], dtype=np.float32).reshape(-1) / 10.0
    return torch.from_numpy(arr)


def collect_minigrid_episode(env, horizon: int, rng: random.Random):
    obs_dict, _ = env.reset(seed=rng.randint(0, 10**9))
    obs_l = [_obs_vec(obs_dict)]
    act_l, rew_l, rare_l = [], [], []
    for _ in range(horizon):
        a = rng.randrange(N_ACTIONS)
        nxt_dict, r, term, trunc, _ = env.step(a)
        obs_l.append(_obs_vec(nxt_dict))
        act_l.append(a)
        rew_l.append(float(r))
        rare_l.append(bool(r != 0.0))
        if term or trunc:
            break
    while len(act_l) < 2:
        # Ensure minimum length >= 2 (obs length T+1 >= 3) for window sampling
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


def build_eval_buffer(seed: int, n_ep: int = 20, horizon: int = 128,
                      env_id: str = ENV_ID) -> EpisodeBuffer:
    import gymnasium as gym
    import minigrid  # noqa: F401

    env = gym.make(env_id)
    rng = random.Random(seed + 999)
    ebuf = EpisodeBuffer(capacity=n_ep + 10)
    for _ in range(n_ep):
        ebuf.add_episode(*collect_minigrid_episode(env, horizon, rng))
    env.close()
    return ebuf


@torch.no_grad()
def eval_decode_r2(model: WorldModel, ebuf: EpisodeBuffer, device: torch.device,
                   batch: int = 64, t_win: int = 8, seed: int = 4242) -> tuple[float, float]:
    state = torch.get_rng_state()
    torch.manual_seed(seed)
    b = ebuf.sample_windows(batch, t_win, rng=random.Random(seed))
    obs = b["obs"].to(device)
    act = b["act"].to(device)
    obs_next = b["obs_next"].to(device)
    ovar = float(obs_next.reshape(-1, obs_next.shape[-1]).var(dim=0).mean())

    model.eval()
    h = model.substrate.spawn(obs.shape[0]).h
    mse_sum = 0.0
    for t in range(obs.shape[1]):
        h, _ = model.rollout_step(h, obs[:, t], act[:, t])
        pred = model.decode_obs(h)
        mse_sum += float(F.mse_loss(pred, obs_next[:, t]))
    model.train()
    torch.set_rng_state(state)

    mse = mse_sum / obs.shape[1]
    mse_copy = float(F.mse_loss(obs, obs_next))
    r2 = round(1.0 - mse / max(ovar, 1e-12), 4)
    r2_copy = round(1.0 - mse_copy / max(ovar, 1e-12), 4)
    return r2, r2_copy


def _train_step(model: WorldModel, opt: torch.optim.Optimizer,
                b: dict, clip: float) -> None:
    loss, _ = model.loss_on_batch(b["obs"], b["act"], b["obs_next"], b["rew"])
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()


def run_iter18(
    seed: int,
    device: torch.device,
    cycles: int = 600,
    episodes_per_cycle: int = 4,
    horizon: int = 128,
    wake_batches: int = 10,
    batch: int = 32,
    t_win: int = 8,
    dream_pre: int = 200,
    d_h: int = 64,
    hidden: int = 64,
    lr: float = 1e-3,
    clip: float = 1.0,
    eval_every: int = 20,
    save_every: int = 100,
    eval_episodes: int = 20,
    tag_suffix: str = "",
    env_id: str = ENV_ID,
) -> dict:
    import gymnasium as gym
    import minigrid  # noqa: F401

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    env = gym.make(env_id)
    col_rng = random.Random(seed)
    ebuf = build_eval_buffer(seed, n_ep=eval_episodes, horizon=horizon, env_id=env_id)

    wake_model = WorldModel(
        d_obs=D_OBS, n_actions=N_ACTIONS, d_h=d_h, hidden=hidden, norm_kind="ln_post"
    ).to(device)
    dream_model = WorldModel(
        d_obs=D_OBS, n_actions=N_ACTIONS, d_h=d_h, hidden=hidden, norm_kind="ln_post"
    ).to(device)
    dream_model.load_state_dict(wake_model.state_dict())

    wake_opt = torch.optim.Adam(wake_model.parameters(), lr=lr)
    dream_opt = torch.optim.Adam(dream_model.parameters(), lr=lr)

    buffer = EpisodeBuffer(capacity=1000)
    name = f"iter18_mg_s{seed}{tag_suffix}"
    ckpt_path = OUT / f"{name}.ckpt.pt"
    start_cycle = 1
    log_rows: list[dict] = []

    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        wake_model.load_state_dict(ckpt["wake_model"])
        dream_model.load_state_dict(ckpt["dream_model"])
        wake_opt.load_state_dict(ckpt["wake_opt"])
        dream_opt.load_state_dict(ckpt["dream_opt"])
        col_rng.setstate(ckpt["col_rng"])
        buffer = ckpt["buffer"]
        log_rows = ckpt["log_rows"]
        start_cycle = int(ckpt["cycle"]) + 1
        print(f"[iter18 s{seed}] resumed from cycle {ckpt['cycle']}/{cycles}", flush=True)
    elif dream_pre > 0:
        sched = DreamScheduler(
            dream_model,
            EpisodeBuffer(capacity=16),
            DreamConfig(batch=batch, t_win=t_win),
            rng=random.Random(seed),
        )
        sched.dream_phase(dream_opt, batches_per_component=dream_pre, clip=clip)

    for cycle in range(start_cycle, cycles + 1):
        for _ in range(episodes_per_cycle):
            buffer.add_episode(*collect_minigrid_episode(env, horizon, col_rng))

        for i in range(wake_batches):
            b = buffer.sample_windows_mixed(
                batch,
                t_win,
                rng=random.Random(seed * 10000 + cycle * 100 + i),
                only_last=episodes_per_cycle,
                recent_frac=0.5,
            )
            _train_step(wake_model, wake_opt, b, clip)
            _train_step(dream_model, dream_opt, b, clip)

        if cycle % eval_every == 0 or cycle == cycles:
            r2_w, r2_copy = eval_decode_r2(wake_model, ebuf, device, batch=min(64, batch * 2), t_win=t_win)
            r2_d, _ = eval_decode_r2(dream_model, ebuf, device, batch=min(64, batch * 2), t_win=t_win)
            row = {"cycle": cycle, "r2_wake": r2_w, "r2_dream": r2_d, "r2_copy": r2_copy}
            log_rows.append(row)
            print(f"[iter18 s{seed}] c{cycle}/{cycles} r2_wake={r2_w:.4f} r2_dream={r2_d:.4f} copy={r2_copy:.4f}",
                  flush=True)

        if save_every > 0 and cycle % save_every == 0 and cycle < cycles:
            tmp = OUT / f"{name}.ckpt.tmp"
            torch.save({
                "cycle": cycle,
                "wake_model": wake_model.state_dict(),
                "dream_model": dream_model.state_dict(),
                "wake_opt": wake_opt.state_dict(),
                "dream_opt": dream_opt.state_dict(),
                "col_rng": col_rng.getstate(),
                "buffer": buffer,
                "log_rows": log_rows,
            }, tmp)
            tmp.replace(ckpt_path)

    env.close()

    r2_wake_end = log_rows[-1]["r2_wake"]
    r2_dream_end = log_rows[-1]["r2_dream"]
    r2_copy = log_rows[-1]["r2_copy"]
    tau = 0.80 * r2_wake_end
    cyc_wake = next((r["cycle"] for r in log_rows if r["r2_wake"] >= tau), None)
    cyc_dream = next((r["cycle"] for r in log_rows if r["r2_dream"] >= tau), None)
    eff = (round(cyc_wake / cyc_dream, 4)
           if cyc_wake is not None and cyc_dream is not None and cyc_dream > 0
           else None)

    rec = {
        "seed": seed,
        "env_id": env_id,
        "d_obs": D_OBS,
        "n_actions": N_ACTIONS,
        "d_h": d_h,
        "hidden": hidden,
        "cycles": cycles,
        "dream_pre": dream_pre,
        "params_som": sum(p.numel() for p in wake_model.parameters()),
        "r2_wake_end": r2_wake_end,
        "r2_dream_end": r2_dream_end,
        "r2_copy": r2_copy,
        "learn_margin": round(r2_wake_end - r2_copy, 4),
        "tau_80pct": round(tau, 4),
        "cyc_wake": cyc_wake,
        "cyc_dream": cyc_dream,
        "eff": eff,
        "delta_end": round(r2_dream_end - r2_wake_end, 4),
    }

    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for row in log_rows:
            f.write(json.dumps(row) + "\n")
    with open(OUT / f"{name}.final.json", "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    if ckpt_path.is_file():
        ckpt_path.unlink()
    print(f"ITER18 s{seed}: {json.dumps(rec)}", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cycles", type=int, default=600)
    ap.add_argument("--d-h", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dream-pre", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--tag-suffix", default="")
    ap.add_argument("--env-id", default=ENV_ID)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = (torch.device(a.device) if a.device != "auto"
           else torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    run_iter18(
        a.seed, dev, cycles=a.cycles, d_h=a.d_h, hidden=a.hidden,
        dream_pre=a.dream_pre, eval_every=a.eval_every,
        save_every=a.save_every, tag_suffix=a.tag_suffix, env_id=a.env_id,
    )


if __name__ == "__main__":
    main()
