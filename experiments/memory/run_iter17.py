#!/usr/bin/env python
"""ITER17 · P2 Memory Organ: slot memory vs parameter-matched baseline on grid delayed-cue recall.

Pre-registered in ITER17-PLAN.md (2026-12-03).

Task (GridDelayedCue, 4x4 grid = 16 cells, C = 8 landmark classes, M = 4 cues):
  - t = 0 .. M-1     : [one_hot(cell_i, 16), one_hot(class_i, 8), cue=1, query=0]
  - t = M .. M+D-1   : [one_hot(rand_cell, 16), one_hot(rand_cls, 8), cue=0, query=0]
  - t = M + D        : [one_hot(cell_q, 16), zeros(8), cue=0, query=1] -> predict class_q
  Chance = 1/8 = 0.125.

Arms (lockstep on bit-identical batches, matched parameter count):
  1. base : Somnium Substrate(ln_post) + Yang/Yin/Taiji, n_slots=0, d_h widened to match mem
  2. mem  : d_h=64 + SlotMemory(K=16, d_m=32)

Includes Spot-safe automatic mid-run checkpoint/resume every `save_every` steps.

Usage:
  python experiments/memory/run_iter17.py --seed 0 --device cuda
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.memory import SlotMemory  # noqa: E402
from src.substrate import LatentState, Substrate  # noqa: E402
from src.taiji import TaijiGate  # noqa: E402
from src.yang import YangMode  # noqa: E402
from src.yin import YinMode  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE

N_CELLS = 16
N_CLS = 8
N_CUES = 4
D_IN = N_CELLS + N_CLS + 2
TRAIN_DELAYS = (2, 4, 8, 16, 32, 48, 64)
EVAL_DELAYS = (2, 8, 16, 32, 64)


def make_batch(batch: int, delay: int, gen: torch.Generator,
               device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """GridDelayedCue batch: obs (B, N_CUES + delay + 1, D_IN), labels (B,)."""
    t_len = N_CUES + delay + 1
    obs = torch.zeros(batch, t_len, D_IN)

    # Sample N_CUES distinct grid cells per batch item via argsort of uniform noise
    scores = torch.rand(batch, N_CELLS, generator=gen)
    cue_cells = scores.argsort(dim=-1)[:, :N_CUES]                     # (B, M)
    cue_cls = torch.randint(0, N_CLS, (batch, N_CUES), generator=gen)  # (B, M)

    for m in range(N_CUES):
        obs[:, m, :N_CELLS].scatter_(1, cue_cells[:, m:m + 1], 1.0)
        obs[:, m, N_CELLS:N_CELLS + N_CLS].scatter_(1, cue_cls[:, m:m + 1], 1.0)
    obs[:, :N_CUES, N_CELLS + N_CLS] = 1.0  # cue_flag = 1

    if delay > 0:
        d_cells = torch.randint(0, N_CELLS, (batch, delay), generator=gen)
        d_cls = torch.randint(0, N_CLS, (batch, delay), generator=gen)
        obs[:, N_CUES:N_CUES + delay, :N_CELLS].scatter_(
            2, d_cells.unsqueeze(-1), 1.0
        )
        obs[:, N_CUES:N_CUES + delay, N_CELLS:N_CELLS + N_CLS].scatter_(
            2, d_cls.unsqueeze(-1), 1.0
        )

    q_idx = torch.randint(0, N_CUES, (batch,), generator=gen)          # (B,)
    b_idx = torch.arange(batch)
    q_cell = cue_cells[b_idx, q_idx]
    y = cue_cls[b_idx, q_idx]

    obs[b_idx, t_len - 1, q_cell] = 1.0
    obs[:, t_len - 1, N_CELLS + N_CLS + 1] = 1.0  # query_flag = 1
    return obs.to(device), y.to(device)


class CueModel(nn.Module):
    def __init__(self, d_h: int = 64, d_e: int = 32, n_slots: int = 0,
                 d_m: int = 32, norm_kind: str = "ln_post") -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(D_IN, d_e), nn.GELU(),
                                     nn.Linear(d_e, d_e))
        d_x = d_e + (d_m if n_slots > 0 else 0)
        self.substrate = Substrate(d_x=d_x, d_h=d_h, norm_kind=norm_kind)
        self.yang = YangMode(self.substrate)
        self.yin = YinMode(self.substrate)
        self.taiji = TaijiGate(self.substrate, self.yang, self.yin)
        self.memory = (SlotMemory(n_slots, d_ctrl=d_h + d_e, d_val=d_e, d_m=d_m)
                       if n_slots > 0 else None)
        self.head = nn.Linear(d_h, N_CLS)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, dict]:
        b, t_len, _ = obs.shape
        h = self.substrate.spawn(b).h
        mem = self.memory.init_state(b, h) if self.memory is not None else None
        gate_cue = gate_rest = 0.0
        n_rest = max(1, t_len - N_CUES)
        for t in range(t_len):
            e = self.encoder(obs[:, t])
            if mem is not None:
                ctrl = torch.cat([h, e], dim=-1)
                r = self.memory.read(mem, ctrl)
                x = torch.cat([e, r], dim=-1)
            else:
                x = e
            s, _ = self.taiji.mixed_step(LatentState(h), x)
            if mem is not None:
                mem, g = self.memory.write(mem, ctrl, e)
                gm = float(g.detach().mean())
                if t < N_CUES:
                    gate_cue += gm / N_CUES
                else:
                    gate_rest += gm / n_rest
            h = s.h
        return self.head(h), {"gate_cue": gate_cue, "gate_rest": gate_rest}


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def matched_base_dh(target: int, d_e: int, lo: int = 32, hi: int = 512) -> int:
    """Smallest-|Δparams| baseline d_h, scanning upward until params >= target."""
    prev = None
    for d_h in range(lo, hi + 1):
        p = n_params(CueModel(d_h=d_h, d_e=d_e, n_slots=0))
        if p >= target:
            if prev is not None and abs(prev[1] - target) < abs(p - target):
                return prev[0]
            return d_h
        prev = (d_h, p)
    return hi


@torch.no_grad()
def evaluate(model: CueModel, seed: int, device: torch.device,
             n_eval: int = 2048, chunk: int = 512) -> dict:
    model.eval()
    accs = {}
    n_chunks = max(1, n_eval // chunk)
    total = n_chunks * chunk
    for delay in EVAL_DELAYS:
        gen = torch.Generator().manual_seed(9000 + seed * 100 + delay)
        correct = 0
        for _ in range(n_chunks):
            obs, y = make_batch(chunk, delay, gen, device)
            logits, _ = model(obs)
            correct += int((logits.argmax(-1) == y).sum())
        accs[str(delay)] = round(correct / total, 4)
    model.train()
    return accs


def run_iter17(seed: int, device: torch.device, steps: int = 4000,
               batch: int = 64, lr: float = 1e-3, clip: float = 1.0,
               d_h_mem: int = 64, d_e: int = 32, n_slots: int = 16,
               d_m: int = 32, n_eval: int = 2048, save_every: int = 1000,
               tag_suffix: str = "") -> dict:
    torch.manual_seed(seed)
    random.seed(seed)

    mem_model = CueModel(d_h=d_h_mem, d_e=d_e, n_slots=n_slots, d_m=d_m).to(device)
    p_mem = n_params(mem_model)
    d_h_base = matched_base_dh(p_mem, d_e)
    torch.manual_seed(seed + 7)
    base_model = CueModel(d_h=d_h_base, d_e=d_e, n_slots=0).to(device)
    p_base = n_params(base_model)

    opt_mem = torch.optim.Adam(mem_model.parameters(), lr=lr)
    opt_base = torch.optim.Adam(base_model.parameters(), lr=lr)
    data_gen = torch.Generator().manual_seed(1000 + seed)
    delay_rng = random.Random(seed)

    name = f"iter17_cue_s{seed}{tag_suffix}"
    ckpt_path = OUT / f"{name}.ckpt.pt"
    start_step = 1
    log_rows = []

    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        mem_model.load_state_dict(ckpt["mem_model"])
        base_model.load_state_dict(ckpt["base_model"])
        opt_mem.load_state_dict(ckpt["opt_mem"])
        opt_base.load_state_dict(ckpt["opt_base"])
        data_gen.set_state(ckpt["data_gen"])
        delay_rng.setstate(ckpt["delay_rng"])
        log_rows = ckpt["log_rows"]
        start_step = int(ckpt["step"]) + 1
        print(f"[iter17 s{seed}] resumed from step {ckpt['step']}/{steps}", flush=True)

    for step in range(start_step, steps + 1):
        delay = delay_rng.choice(TRAIN_DELAYS)
        obs, y = make_batch(batch, delay, data_gen, device)
        for model, opt in ((base_model, opt_base), (mem_model, opt_mem)):
            logits, _ = model(obs)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
        if step % 500 == 0 or step == steps:
            acc_b = evaluate(base_model, seed, device, n_eval=512, chunk=512)
            acc_m = evaluate(mem_model, seed, device, n_eval=512, chunk=512)
            row = {"step": step, "acc_base": acc_b, "acc_mem": acc_m}
            log_rows.append(row)
            print(f"[iter17 s{seed}] step {step}/{steps} base={acc_b} mem={acc_m}",
                  flush=True)
        if save_every > 0 and step % save_every == 0 and step < steps:
            tmp = OUT / f"{name}.ckpt.tmp"
            torch.save({
                "step": step,
                "mem_model": mem_model.state_dict(),
                "base_model": base_model.state_dict(),
                "opt_mem": opt_mem.state_dict(),
                "opt_base": opt_base.state_dict(),
                "data_gen": data_gen.get_state(),
                "delay_rng": delay_rng.getstate(),
                "log_rows": log_rows,
            }, tmp)
            tmp.replace(ckpt_path)

    acc_base = evaluate(base_model, seed, device, n_eval=n_eval)
    acc_mem = evaluate(mem_model, seed, device, n_eval=n_eval)
    with torch.no_grad():
        gen = torch.Generator().manual_seed(4242 + seed)
        obs, _ = make_batch(256, 64, gen, device)
        mem_model.eval()
        _, gates = mem_model(obs)
        mem_model.train()

    def ratio(d: str) -> float:
        return round(acc_mem[d] / max(acc_base[d], 1e-6), 4)

    rec = {
        "seed": seed,
        "task": "grid_delayed_cue",
        "n_cells": N_CELLS,
        "n_cls": N_CLS,
        "n_cues": N_CUES,
        "chance": round(1.0 / N_CLS, 4),
        "steps": steps,
        "batch": batch,
        "train_delays": list(TRAIN_DELAYS),
        "n_slots": n_slots,
        "d_m": d_m,
        "d_h_mem": d_h_mem,
        "d_h_base": d_h_base,
        "params_mem": p_mem,
        "params_base": p_base,
        "params_rel_diff": round((p_base - p_mem) / p_mem, 4),
        "acc_base": acc_base,
        "acc_mem": acc_mem,
        "ratio_64": ratio("64"),
        "ratio_32": ratio("32"),
        "delta_acc_64": round(acc_mem["64"] - acc_base["64"], 4),
        "delta_acc_2": round(acc_mem["2"] - acc_base["2"], 4),
        "gate_cue_d64": round(gates["gate_cue"], 4),
        "gate_rest_d64": round(gates["gate_rest"], 4),
    }

    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for row in log_rows:
            f.write(json.dumps(row) + "\n")
    with open(OUT / f"{name}.final.json", "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    if ckpt_path.is_file():
        ckpt_path.unlink()
    print(f"ITER17 s{seed}: {json.dumps(rec)}", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--tag-suffix", default="")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = (torch.device(a.device) if a.device != "auto"
           else torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    run_iter17(a.seed, dev, steps=a.steps, save_every=a.save_every,
               tag_suffix=a.tag_suffix)


if __name__ == "__main__":
    main()
