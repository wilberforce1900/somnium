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

- `results/registry.md` row: *(to be filled after execution)*
