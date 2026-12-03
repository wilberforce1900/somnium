# ITER16b — P1 Dual-Loss Open-Loop Training (Preserving `k=1` + `k=16`)

> **Status**: **LOCKED — Pre-registered 2026-12-03 (user-approved follow-up to ITER16)**  
> **Motivation**: `ITER16` (`rollout_ss`, `p_self 0 -> 1`) passed Primary Gate 3/3 (`+42.14 / +41.17 / +28.68 pp`, mean `+37.33 pp`; compounding `1.42×` vs `5.05×` base and `6.78×` AR) but failed Secondary Gate 3/3 (`k=1` dropped `−21.50 / −24.67 / −24.11 pp`) because pure `p_self=1.0` in cycles `1201..2400` removed teacher-forced `k=1` anchoring.

---

## 假设 (Hypothesis)

**H1**: Training `WorldModel` (`d_h=64`, `ln_post`) with a **dual loss** `0.5 * L_tf(ground_init=True) + 0.5 * L_rollout(self_feed_prob=p_self, ground_init=True)` preserves `ITER16`'s `k=16` open-loop gain (`ΔR²_16 ≥ +5.0 pp`) while maintaining `k=1` accuracy within `2.0 pp` of teacher-forced `base`.

---

## 操纵 (Manipulation)

- **自变量 (3 arms, identical architecture & parameter count `18,279`)**:
  1. `base`: Existing teacher-forced `WorldModel.loss_on_batch`.
  2. `dual`: `0.5 * loss_on_batch(..., self_feed_prob=0.0, ground_init=True) + 0.5 * loss_on_batch(..., self_feed_prob=p_self, ground_init=True)` with `p_self = min(1.0, cycle / (cycles * 0.5))`. Weight-matched initialization with `base` (`som_dual.load_state_dict(som_base.state_dict())`) and lockstep bit-identical batches across all 3 arms.
  3. `ar_ref`: Locked parameter-matched `ARTransformer` (`17,431` params, `ctx=8`).
- **固定 (Fixed)**:
  - Runner & outputs: `experiments/openloop/run_iter16b.py` → `experiments/openloop/iter16b_k4_s{0,1,2}.final.json`.
  - World: `k4` (`make_env("k4", seed)`), `d_h=64`, `hidden=32`, `norm_kind="ln_post"`, `cycles=2400`, `batch=32`, `t_win=8`, `lr=1e-3`, `clip=1.0`.
  - Seeds: **`{0, 1, 2}`** (3 seeds, paired across arms).
  - Eval: `openloop_eval` (`max_k=16`, `batch=32`, `seed=4242`, identical `ebuf` per seed).
  - Environment: `ai-somnium-trainer` (`us-central1-a`, `g2-standard-4` Spot, 1× L4, `PyTorch 2.14.1+cu126`).

---

## 主判 (Primary Gate — Locked Before Execution)

- **指标**: Paired difference `delta_r2_16_dual_vs_base = R²_dual(k=16) - R²_base(k=16)`.
- **Primary Pass**: `delta_r2_16_dual_vs_base >= +5.0 pp` on **≥ 2/3 seeds**.

## 次判 (Secondary Gate — Locked Before Execution)

- **Secondary Pass**: `delta_r2_1_dual_vs_base >= -2.0 pp` on **≥ 2/3 seeds**.
- **Full Pass**: Primary Pass AND Secondary Pass on **≥ 2/3 seeds**.

---

## 算力与预算 (Compute & Budget)

- **GPU**: 1× NVIDIA L4 (`ai-somnium-trainer`, `g2-standard-4` Spot, `us-central1-a`).
- **预估**: ~2.5 GPU-hours (~**\$1** at Spot rates; within \$15 P1 cap).

---

## Kill Criterion

- **Kill**: `delta_r2_16_dual_vs_base < +2.0 pp` on ≥ 2/3 seeds OR Secondary Gate still fails on ≥ 2/3 seeds → close P1 `d_h=64` open-loop line (documenting the `k=1` vs `k=16` Pareto trade-off) and proceed to P2 (`ITER17` slot memory).

---

## 负结果登记 (Negative Result Registry)

- `results/registry.md` row: `2026-12-03 | ITER16b openloop-dual` (`full·cuda/openloop`).

---

## §-R 裁决 (2026-12-03, 3/3 runs on `ai-somnium-trainer` `us-central1-b` L4 Spot)

**Verdict: KILL / CLOSED (Primary Gate 2/3 PASS; Secondary Gate 3/3 FAIL → Kill Criterion Triggered)**

| Seed | `R²_1` (base / dual / Δ) | `R²_8` (base / dual / Δ) | `R²_16` (base / dual / AR / Δ vs base) | Compounding `MSE_16/MSE_1` (base / dual / AR) |
|---|---|---|---|---|
| **0** | 77.61 / 53.18 / **−24.43 pp** | 31.45 / 48.43 / **+16.98 pp** | 3.06 / 47.34 / 72.59 / **+44.28 pp** | 4.33× / **1.12×** / 4.61× |
| **1** | 83.24 / 51.53 / **−31.71 pp** | 20.65 / 13.07 / **−7.58 pp** | −15.63 / −18.96 / 86.20 / **−3.33 pp** | 6.90× / **2.45×** / 7.60× |
| **2** | 78.55 / 54.84 / **−23.71 pp** | 39.48 / 36.56 / **−2.92 pp** | 15.96 / 27.33 / 87.62 / **+11.37 pp** | 3.92× / **1.61×** / 8.11× |
| **Mean** | 79.80 / 53.18 / **−26.62 pp** | 30.53 / 32.69 / **+2.16 pp** | 1.13 / 18.57 / 82.14 / **+17.44 pp** | 5.05× / **1.73×** / 6.78× |

- **Primary Gate (`ΔR²_16 ≥ +5.0 pp` on ≥2/3 seeds)**: **2/3** (`+44.28 / −3.33 / +11.37 pp`, mean `+17.44 pp`); compounding `1.73×` (vs `5.05×` base, `6.78×` AR).
- **Secondary Gate (`k=1` drop `≤ 2.0 pp`)**: **FAILED 3/3** (`−24.43 / −31.71 / −23.71 pp`, mean `−26.62 pp`).
- **Conclusion**: Even with 50% `L_tf(ground_init=True)` anchoring, training `d_h=64` through `decode_obs -> embed` self-feedback trades ~25 pp of 1-step precision for rollout flatness (`k=1` vs `k=16` Pareto trade-off) and still trails AR (`82.14%`) at `k=16`. Per the locked Kill Criterion, **P1 `d_h=64` open-loop line is closed**; proceed to **P2 (`ITER17` slot/compressive memory organ)**.

