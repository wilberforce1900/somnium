# ITER16 — P1 Open-Loop Rollout Training (Closed-Loop Exposure-Bias Fix)

> **Status**: **LOCKED — Pre-registered 2026-12-03 (approved by user before GPU execution)**  
> **P0 Evidence**: `experiments/openloop/P0-R4B-DECOMP.md` (2026-12-03). On `k4` (`d_h=64`, seeds `{0, 1}`), **75.8%** (−51.02 pp of −66.64 pp) of Somnium's `k=16` R² gap vs parameter-matched AR occurs during closed-loop rollout `k=2..16`, with `MSE_3` already reaching **49.0%** of `MSE_16` because `WorldModel.loss_on_batch` never trains through the `decode_obs(h) -> embed(obs_in)` closed loop.

---

## 假设 (Hypothesis)

**H1**: Training `WorldModel` (`d_h=64`, `ln_post`) with **closed-loop rollout / scheduled sampling** (feeding `decode_obs(h)` back into `rollout_step` during training, rather than purely teacher-forced `obs_seq[:, t]`) directly fixes exposure bias across the `decode_obs -> embed` bottleneck and raises 16-step open-loop `R²_16` on `k4` by **≥ +5 pp** over teacher-forced Somnium without degrading `k=1` R² by more than 2 pp.

---

## 操纵 (Manipulation)

- **自变量 (3 arms, identical architecture & parameter count `18,279`)**:
  1. `base`: Existing teacher-forced `WorldModel.loss_on_batch` (`pilot_openloop.py` baseline).
  2. `rollout_ss`: Scheduled-sampling closed-loop rollout during training (`ground_init=True`, linear curriculum `p_self = min(1.0, cycle / (cycles * 0.5))` ramping `0 -> 1` over cycles `1..1200` and staying `1.0` for cycles `1201..2400`, feeding `decode_obs(h)` for `t >= 1` with gradients flowing through `decode_obs -> embed -> rollout_step`). Weight-matched initialization with `base` (`som_rollout.load_state_dict(som_base.state_dict())`) and lockstep bit-identical batches across all 3 arms.
  3. `ar_ref`: Locked parameter-matched `ARTransformer` (`17,431` params, `ctx=8`) trained on bit-identical batches for external reference.
- **固定 (Fixed)**:
  - Runner & outputs: `experiments/openloop/run_iter16.py` → `experiments/openloop/iter16_k4_s{0,1,2}.final.json`.
  - World: `k4` (`make_env("k4", seed)`), `d_h=64`, `hidden=32`, `norm_kind="ln_post"`, `cycles=2400`, `batch=32`, `t_win=8`, `lr=1e-3`, `clip=1.0`.
  - Seeds: **`{0, 1, 2}`** (`≥ 3` seeds, paired across arms).
  - Eval: `openloop_eval` (`max_k=16`, `batch=32`, `seed=4242`, identical `ebuf` per seed).
  - Environment: `ai-somnium-trainer` (`us-central1-a`, `g2-standard-4` Spot, 1× L4, `PyTorch 2.14.1+cu130`).

---

## 主判 (Primary Gate — Locked Before Execution)

- **指标**: Paired difference `ΔR²_16 = R²_som(rollout_ss, k=16) - R²_som(base, k=16)`.
- **Pass 阈值**: `ΔR²_16 ≥ +5.0 pp` on **≥ 2/3 seeds** (or compounding slope `MSE_16 / MSE_1` strictly lower than `ar_ref` while closing ≥ +5 pp of the `k=16` gap).
- **Seeds**: `{0, 1, 2}` (3 seeds).
- **统计**: Per-seed paired difference + 3-seed mean.

## 次判 (Secondary Gate)

- `k=1` R² drop: `R²_som(rollout_ss, k=1) - R²_som(base, k=1) ≥ -2.0 pp` on ≥ 2/3 seeds.
- Report `k=8` R² and compounding ratio `MSE_16 / MSE_1` for all arms.

---

## 算力与预算 (Compute & Budget)

- **GPU**: 1× NVIDIA L4 (`ai-somnium-trainer`, `g2-standard-4` Spot, `us-central1-a`).
- **预估**: 3 seeds × 3 arms (paired in 6 runs or 3 lockstep runs) × ~25–30 min/run ≈ **~3–5 GPU-hours** (≈ **\$1.50–\$3.00** at Spot rates).
- **上限**: **\$15** (includes optional `d_h=256` confirmation if `d_h=64` passes).

---

## Kill Criterion

- **Kill**: `ΔR²_16 < +2.0 pp` on ≥ 2/3 seeds, OR seed direction splits (e.g., 1 positive, 2 negative/flat) → **close P1 rollout sub-line**, log negative result in `results/registry.md`, and do not escalate to `d_h=256`.

---

## Remaining \$101.18 GCP Credit Allocation (2026-12-03 → 2026-12-15)

| Phase | Target | Est. GPU-hours (L4 Spot) | Budget Cap | Gate to Proceed |
|---|---|---:|---:|---|
| **P0** (Today) | R4b decomp + Spot runner + `ITER16-PLAN.md` | 0 h (local CPU) | \$0 | Draft reviewed & committed |
| **P1 (`ITER16`)** | Closed-loop rollout fix (`k4`, `d_h=64` → optional `256`) | 4–15 h | \$15 | `ΔR²_16 ≥ +5 pp` on ≥ 2/3 seeds |
| **P2 (`ITER17`)** | Slot / compressive memory organ (8–32 slots, delayed-cue) | 30–50 h | \$30 | Delayed-cue acc `≥ 2×` baseline |
| **P3 (`ITER18`)** | Out-of-grid symbolic world (MiniGrid) learnability + dream-first | 40–60 h | \$35 | 3-seed learnability gate |
| **Storage + Buffer** | 160 GB `pd-balanced` disk (~2 weeks) + safety margin | — | \$21.18 | Always **Stop** VM between runs |
| **Total** | — | **~75–125 h** | **\$101.18** | Hard stop on 2026-12-15 |

---

## 负结果登记 (Negative Result Registry)

- `results/registry.md` row: `2026-12-03 | ITER16 openloop-ss` (`full·cuda/openloop`).

---

## §-R 裁决 (2026-12-03, 3/3 runs on `ai-somnium-trainer` L4 Spot, ~1h55m)

**Verdict: PARTIAL PASS (Primary Gate 3/3 PASS; Secondary Gate 3/3 FAIL)**

| Seed | `R²_1` (base / rollout / Δ) | `R²_8` (base / rollout / Δ) | `R²_16` (base / rollout / AR / Δ vs base) | Compounding `MSE_16/MSE_1` (base / rollout / AR) |
|---|---|---|---|---|
| **0** | 77.61 / 56.11 / **−21.50 pp** | 31.45 / 53.13 / **+21.68 pp** | 3.06 / 45.20 / 72.59 / **+42.14 pp** | 4.33× / **1.25×** / 4.61× |
| **1** | 83.24 / 58.57 / **−24.67 pp** | 20.65 / 44.18 / **+23.53 pp** | −15.63 / 25.54 / 86.20 / **+41.17 pp** | 6.90× / **1.80×** / 7.60× |
| **2** | 78.55 / 54.44 / **−24.11 pp** | 39.48 / 50.45 / **+10.97 pp** | 15.96 / 44.64 / 87.62 / **+28.68 pp** | 3.92× / **1.22×** / 8.11× |
| **Mean** | 79.80 / 56.37 / **−23.43 pp** | 30.53 / 49.25 / **+18.73 pp** | 1.13 / 38.46 / 82.14 / **+37.33 pp** | 5.05× / **1.42×** / 6.78× |

- **Primary Gate (`ΔR²_16 ≥ +5.0 pp` on ≥2/3 seeds)**: **PASSED 3/3** (`+42.14 / +41.17 / +28.68 pp`, mean `+37.33 pp`). Error compounding dropped from `5.05×` (base) and `6.78×` (AR) down to **`1.42×`**.
- **Secondary Gate (`k=1` drop `≤ 2.0 pp` on ≥2/3 seeds)**: **FAILED 3/3** (`−21.50 / −24.67 / −24.11 pp`, mean `−23.43 pp`).
- **Diagnosis & Next Step**: Ramping `p_self` to `1.0` for cycles `1201..2400` completely removed teacher-forced `k=1` anchoring during the second half of training, trading `k=1` precision for `k=16` rollout stability. Before escalating to `d_h=256`, the clean follow-up is **`ITER16b`** (dual-loss `L_tf + L_rollout` or capped `p_self ≤ 0.5`) to preserve `k=1` while keeping the `+37 pp` `k=16` gain.

