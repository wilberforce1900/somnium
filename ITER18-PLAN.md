# ITER18 — P3 Out-of-Grid Symbolic World (`MiniGrid-DoorKey-6x6-v0`)

> **Status**: **LOCKED — Pre-registered 2026-12-06 (P3 world-family boundary test)**  
> **Context**: `ITER15c` closed P2 dream-consolidation, `ITER16`/`16b` closed P1 `d_h=64` open-loop training, and `ITER17` closed P2 `SlotMemory`. Per `FUTURE-WORK.md` §2 P3, this tests whether Somnium can learn a **non-grid symbolic world** (`MiniGrid-DoorKey-6x6-v0`, partial egocentric view, sparse goal, 7 actions) and whether `dream_first` birth-phase pre-training retains a `>= 1.2×` sample-efficiency gain outside our synthetic grid worlds.

---

## 假设 (Hypothesis)

- **Stage 1 (`L1` — Learnability)**: Somnium (`d_h=64`, `hidden=64`, `ln_post`) trained on `MiniGrid-DoorKey-6x6-v0` (`wake_only`, `600` cycles) learns next-observation decoding to `dec_r2 >= 0.50` and beats persistent frame-copy (`dec_r2_wake - r2_copy >= 0.10`) on **3/3 seeds**.
- **Stage 2 (`G1/G2` — Birth-Phase Dream Gain)**: Given `L1`, `dream_first` (`200` endogenous `DreamScheduler` imagination batches before any real MiniGrid step) reaches `80%` of `wake_only` final `dec_r2` in **`>= 1.20×`** fewer real cycles (`cyc_wake / cyc_dream >= 1.20`) on **>= 2/3 seeds**, without degrading final `dec_r2` by more than `0.02`.

---

## 操纵 (Manipulation)

- **Environment**: `MiniGrid-DoorKey-6x6-v0` (`gymnasium` + `minigrid`). Symbolic `7×7×3` egocentric partial observation normalized to `[0, 1]` (`obs["image"].astype(np.float32).reshape(-1) / 10.0` → `d_obs = 147`, `n_actions = 7`, `horizon = 128`).
- **自变量 (2 weight-matched Somnium arms, lockstep per seed on bit-identical episodes & batches)**:
  1. `wake_only`: `dream_pre_batches = 0`.
  2. `dream_first`: `dream_model.load_state_dict(wake_model.state_dict())`, then `DreamScheduler.dream_phase(dream_opt, batches_per_component=200, clip=1.0)` on an empty buffer (endogenous `imagination` only) prior to cycle 1; then identical lockstep wake training.
- **固定 (Fixed)**:
  - Model: `WorldModel(d_obs=147, n_actions=7, d_h=64, hidden=64, norm_kind="ln_post")`.
  - Training: `cycles = 600`, `episodes_per_cycle = 4`, `wake_batches = 10`, `batch = 32`, `t_win = 8`, `replay = mixed` (50% recent / 50% full buffer, capacity `1000`), `lr = 1e-3`, `clip = 1.0`.
  - Eval: Fixed independent `ebuf` (`seed + 999`, `20` episodes), evaluated every `20` cycles on `dec_r2 = 1 - MSE(decode_obs(h), o_{t+1}) / ovar` (plus `r2_copy`).
  - Runner & outputs: `experiments/minigrid/run_iter18.py` → `experiments/minigrid/iter18_mg_s{0,1,2}.final.json` (Spot-safe checkpoint every `100` cycles).
  - Seeds: **`{0, 1, 2}`** (`≥ 3` seeds).

---

## 门限 (Gates — Locked Before Execution)

- **Stage 1 (`L1` — Learnability)**: `dec_r2_wake_end >= 0.50` AND `dec_r2_wake_end - r2_copy >= 0.10` on **3/3 seeds**.
- **Stage 2 (`G1` — Sample Efficiency)**: Let `tau = 0.80 * dec_r2_wake_end`; let `cyc_wake`, `cyc_dream` be the first eval cycle (`20, 40, ..., 600`) reaching `>= tau`. `eff = cyc_wake / cyc_dream >= 1.20` on **≥ 2/3 seeds**.
- **Stage 2 (`G2` — Terminal Non-Degradation)**: `dec_r2_dream_end - dec_r2_wake_end >= -0.02` on **≥ 2/3 seeds**.

---

## Kill Criterion

- **Kill**: `L1` fails (< 3/3 seeds) OR `eff < 1.20` on ≥ 2/3 seeds (including `eff <= 1.0`) → **close P3 MiniGrid line**, record the world-family boundary in `results/registry.md`, and do not escalate to P4/P5.

---

## 算力与预算 (Compute & Budget)

- **GPU**: 1× NVIDIA L4 (`ai-somnium-trainer`, `us-west4-c` Spot).
- **预估**: 3 seeds × ~20–30 min ≈ **~1.5 GPU-hours** (~**\$0.60–\$1.00** Spot; well inside the \$35 P3 cap).

---

## 负结果登记 (Negative Result Registry)

- `results/registry.md` row: `2026-12-07 | ITER18 minigrid-doorkey` (`full·cuda/minigrid`).

---

## §-R 裁决 (2026-12-07, 3/3 runs on `ai-somnium-trainer` `us-west4-c` L4 Spot)

**Verdict: KILL / CLOSED (Stage 1 Learnability `L1` FAILED 0/3 → World-Family Boundary Recorded)**

| Seed | `r2_wake_end` | `r2_dream_end` | `r2_copy` | `learn_margin` (`wake - copy`) | `cyc_wake / cyc_dream` (`τ=80%`) | `eff` | `delta_end` (`dream - wake`) |
|---|---|---|---|---|---|---|---|
| **0** | 0.1132 | −0.0628 | 0.2079 | −0.0947 | 580 / None | None | −0.1760 |
| **1** | 0.0013 | 0.3511 | 0.3386 | −0.3373 | 580 / 200 | 2.9000× | +0.3498 |
| **2** | 0.0270 | 0.1067 | 0.2375 | −0.2105 | 520 / 300 | 1.7333× | +0.0797 |
| **Mean** | **0.0472** | **0.1317** | **0.2613** | **−0.2142** | — | — | **+0.0845** |

- **Stage 1 (`L1`: `r2_wake_end >= 0.50` ∧ `learn_margin >= 0.10` on 3/3 seeds)**: **FAILED 0/3**. At `d_h=64, hidden=64, 600 cycles`, `wake_only` remained below persistent frame-copy (`0.2613`) on all 3 seeds (`s0` climbed from `−1.15` to `+0.11`, still unconverged).
- **Stage 2 (`G1/G2`)**: Gated out by `L1` failure (descriptive note: `dream_first` reached positive `r2` on `s1`/`s2` faster than `wake_only` and finished `+0.0845` higher on average, though still well below `0.50`).
- **Conclusion**: Per the locked Kill Criterion (`FUTURE-WORK.md` §2 P3: *"3 seeds 学不会 → 记录'结论的 world-family 边界'，不硬推"*), **P3 MiniGrid line is closed at `d_h=64 / 600cyc`** and **do not escalate to P4/P5**.

