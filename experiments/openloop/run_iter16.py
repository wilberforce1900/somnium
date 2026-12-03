#!/usr/bin/env python
"""ITER16 · P1 Open-Loop Rollout Training (Closed-Loop Exposure-Bias Fix).

Pre-registered in ITER16-PLAN.md (2026-12-03).
Lockstep 3-arm comparison on k4 (d_h=64, ln_post, bit-identical batches):
  1. base      : teacher-forced WorldModel.loss_on_batch
  2. rollout_ss: closed-loop scheduled sampling (ground_init=True, p_self 0 -> 1
                 over first 50% of cycles), weight-matched init with base
  3. ar_ref    : parameter-matched ARTransformer (ctx=8)

Usage:
  python experiments/openloop/run_iter16.py --seed 0 --device cuda
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.openloop.pilot_openloop import AR_CTX, MAX_K, openloop_eval  # noqa: E402
from experiments.r4_baseline.run_r4 import (  # noqa: E402
    ARTransformer,
    build_eval_buffer,
    collect_episode,
    make_env,
)
from src.core import WorldModel  # noqa: E402
from src.dream import EpisodeBuffer  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE


def _train_step(model, opt, loss, clip):
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()


def run_iter16(
    seed: int,
    device: torch.device,
    cycles: int = 2400,
    batch: int = 32,
    t_win: int = 8,
    lr: float = 1e-3,
    hidden: int = 32,
    ep_per_cycle: int = 8,
    wake_batches: int = 10,
    clip: float = 1.0,
    tag_suffix: str = "",
) -> dict:
    torch.manual_seed(seed)
    random.seed(seed)
    env = make_env("k4", seed)

    som_base = WorldModel(
        d_obs=env.d_obs,
        n_actions=env.n_actions,
        d_h=64,
        hidden=hidden,
        norm_kind="ln_post",
    ).to(device)
    som_rollout = WorldModel(
        d_obs=env.d_obs,
        n_actions=env.n_actions,
        d_h=64,
        hidden=hidden,
        norm_kind="ln_post",
    ).to(device)
    som_rollout.load_state_dict(som_base.state_dict())

    ar = ARTransformer(d_obs=env.d_obs, n_actions=env.n_actions).to(device)

    base_opt = torch.optim.Adam(som_base.parameters(), lr=lr)
    rollout_opt = torch.optim.Adam(som_rollout.parameters(), lr=lr)
    ar_opt = torch.optim.Adam(ar.parameters(), lr=lr)

    buffer = EpisodeBuffer(capacity=2000)
    ebuf = build_eval_buffer("k4", seed)
    ramp_cycles = max(1.0, cycles * 0.5)

    for cycle in range(1, cycles + 1):
        for _ in range(ep_per_cycle):
            buffer.add_episode(*collect_episode(env, "k4"))
        p_self = min(1.0, cycle / ramp_cycles)

        for i in range(wake_batches):
            b = buffer.sample_windows_mixed(
                batch,
                t_win,
                rng=random.Random(seed * 1000 + cycle * 100 + i),
                only_last=ep_per_cycle,
                recent_frac=0.5,
            )
            loss_base, _ = som_base.loss_on_batch(
                b["obs"], b["act"], b["obs_next"], b["rew"]
            )
            _train_step(som_base, base_opt, loss_base, clip)

            loss_rollout, _ = som_rollout.loss_on_batch(
                b["obs"],
                b["act"],
                b["obs_next"],
                b["rew"],
                self_feed_prob=p_self,
                ground_init=True,
            )
            _train_step(som_rollout, rollout_opt, loss_rollout, clip)

            pred = ar(b["obs"].to(device), b["act"].to(device))
            loss_ar = F.mse_loss(pred, b["obs_next"].to(device))
            _train_step(ar, ar_opt, loss_ar, clip)

        if cycle % 200 == 0 or cycle == cycles:
            print(f"[iter16 s{seed}] c{cycle}/{cycles} p_self={p_self:.3f}", flush=True)

    eval_base = openloop_eval(som_base, ar, ebuf, device)
    eval_rollout = openloop_eval(som_rollout, ar, ebuf, device)

    r2_base = eval_base["r2_som"]
    r2_rollout = eval_rollout["r2_som"]
    r2_ar = eval_base["r2_ar"]

    rec = {
        "seed": seed,
        "world": "k4",
        "d_h": 64,
        "cycles": cycles,
        "max_k": MAX_K,
        "ar_ctx": AR_CTX,
        "params_som": sum(p.numel() for p in som_base.parameters()),
        "params_ar": sum(p.numel() for p in ar.parameters()),
        "ovar": eval_base["ovar"],
        "r2_base": r2_base,
        "r2_rollout": r2_rollout,
        "r2_ar": r2_ar,
        "r2_copy": eval_base["r2_copy"],
        "mse_base": eval_base["mse_som"],
        "mse_rollout": eval_rollout["mse_som"],
        "mse_ar": eval_base["mse_ar"],
        "mse_copy": eval_base["mse_copy"],
        "compound_base": eval_base["compound_som"],
        "compound_rollout": eval_rollout["compound_som"],
        "compound_ar": eval_base["compound_ar"],
        "delta_r2_16_rollout_vs_base": round(r2_rollout["16"] - r2_base["16"], 2),
        "delta_r2_8_rollout_vs_base": round(r2_rollout["8"] - r2_base["8"], 2),
        "delta_r2_1_rollout_vs_base": round(r2_rollout["1"] - r2_base["1"], 2),
        "delta_r2_16_rollout_vs_ar": round(r2_rollout["16"] - r2_ar["16"], 2),
        "delta_r2_16_base_vs_ar": round(r2_base["16"] - r2_ar["16"], 2),
    }

    name = f"iter16_k4_s{seed}{tag_suffix}"
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"cycle": cycles, **rec}) + "\n")
    with open(OUT / f"{name}.final.json", "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(f"ITER16 s{seed}: {json.dumps(rec)}", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cycles", type=int, default=2400)
    ap.add_argument("--tag-suffix", default="")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = (
        torch.device(a.device)
        if a.device != "auto"
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    run_iter16(a.seed, dev, cycles=a.cycles, tag_suffix=a.tag_suffix)


if __name__ == "__main__":
    main()
