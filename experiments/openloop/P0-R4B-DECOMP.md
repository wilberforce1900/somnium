# P0 Zero-GPU Analysis: R4b Open-Loop Error Decomposition (`k4`, `d_h=64`)

**Date**: 2026-12-03  
**Source Data**: `experiments/openloop/openloop_k4_s0.final.json`, `experiments/openloop/openloop_k4_s1.final.json`  
**Script**: `python experiments/openloop/analyze_r4b_decomp.py`  
**Code Inspected**: `src/core.py` (`WorldModel.loss_on_batch`, `ground`, `decode_obs`, `_x`), `experiments/openloop/pilot_openloop.py` (`openloop_eval`)

---

## 1. Key Quantitative Findings

### Mean Across Seeds (`s0`, `s1`)

| Metric | Somnium (`d_h=64`, 18,279 params) | AR (`ctx=8`, 17,431 params) | Gap (`Som - AR`) |
|---|---:|---:|---:|
| `k=1` R² | 80.16% | 95.78% | **−15.62 pp** (24.2% of `k=16` gap) |
| `k=8` R² | 32.93% | 88.05% | **−55.13 pp** |
| `k=16` R² | 7.93% | 74.57% | **−66.64 pp** |
| `k=2..16` Rollout Gap | — | — | **−51.02 pp** (75.8% of `k=16` gap) |
| `MSE_1 / MSE_16` | 21.6% | 15.9% | — |
| `MSE_3 / MSE_16` | **49.0%** | 29.5% | — |
| MSE Rise Share `k=1→3` | **35.3%** | 16.2% | — |
| MSE Rise Share `k=4→16` | **64.7%** | 83.8% | — |

### Per-Seed Breakdown

- **Seed 0** (`ovar = 0.171571`):
  - `k=1`: `MSE_som = 0.035795` (`R² = 79.14%`) vs `MSE_ar = 0.011713` (`R² = 93.17%`), `ΔR²_1 = −14.03 pp` (27.5% of `ΔR²_16 = −51.08 pp`).
  - Early closed-loop shock `k=1→3`: `MSE_som` jumps `+0.062819` (`1.547×` at `k=2`, `1.781×` at `k=3`), accounting for **52.2%** of Somnium's total 16-step MSE rise (vs **19.6%** for AR).
  - Late drift `k=4→16`: **47.8%** of Somnium's rise (`0.098614 → 0.156050`), saturating near `ovar`.
- **Seed 1** (`ovar = 0.166109`):
  - `k=1`: `MSE_som = 0.031278` (`R² = 81.17%`) vs `MSE_ar = 0.002678` (`R² = 98.39%`), `ΔR²_1 = −17.22 pp` (20.9% of `ΔR²_16 = −82.20 pp`).
  - Early closed-loop shock `k=1→3`: **18.3%** of total rise (`1.429×` at `k=2`, `1.206×` at `k=3`).
  - Late drift `k=4→16`: **81.7%** of total rise (`0.053879 → 0.154804`), compounding steadily before hitting `ovar` saturation around `k=10–16`.

---

## 2. Code-Level Diagnosis (`src/core.py` vs `pilot_openloop.py`)

Inspecting `WorldModel.loss_on_batch` (`src/core.py`) alongside `openloop_eval` (`experiments/openloop/pilot_openloop.py`) explains **why 75.8% of the `k=16` R² gap is added during `k=2..16`**:

1. **Teacher-forced training vs closed-loop decode-reencode inference**:
   - During training (`WorldModel.loss_on_batch`), every step `t` feeds **ground-truth** `obs_seq[:, t]` into `rollout_step(h, obs_in[:, t], act_seq[:, t])`.
   - During open-loop evaluation (`openloop_eval`), step `t=0` feeds `o[:, 0]`, and every subsequent step `t >= 1` feeds **its own decoded prediction** `preds[-1] = som.decode_obs(h)` back into `_x(obs_in, a[:, t])` → `embed(obs_in)`.
2. **Low-weight, single-step decoder with zero rollout gradient**:
   - `decode_obs(h)` is trained only with `lam_dec = 0.2` against `obs_next_seq[:, t]` at a single step, and never receives gradient through future `rollout_step` transitions.
   - Consequently, any reconstruction error in `decode_obs(h)` is immediately amplified when re-embedded at `t=1, 2, ...`, driving `MSE_3` to nearly half (`49.0%`) of `MSE_16` on average.
3. **Spawn vs ground initialization mismatch**:
   - `loss_on_batch` initializes `h = self.substrate.spawn(B).h`, whereas `openloop_eval` initializes `h = som.ground(o[:, 0])`.

---

## 3. Actionable Implication for P1 (`ITER16-PLAN.md`)

Because **75.8%** of the `k=16` R² gap comes from the `k=2..16` closed-loop rollout (not just the `-15.62 pp` `k=1` starting gap), the highest-leverage single intervention for P1 is **training-time closed-loop rollout / scheduled sampling** (feeding `decode_obs(h)` back into `rollout_step` during `loss_on_batch` over short unroll windows) rather than architectural changes. This directly targets exposure bias through the `decode_obs -> embed` loop while keeping parameter count and model architecture identical.
