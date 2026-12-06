# ITER17 — P2 Slot Memory Organ on Grid Delayed-Cue Recall

> **Status**: **LOCKED — Pre-registered 2026-12-03 (P2 post-ITER15c remaining sub-line)**  
> **Context**: `ITER15c` (2026-11-02) closed the "dream as memory consolidation" sub-line of P2 (`Kill 3/3`), and `ITER16`/`16b` (2026-12-03) closed the P1 `d_h=64` open-loop training line. Per `FUTURE-WORK.md` §2 P2, the sole remaining legal $O(1)$-inference memory extension is an explicit **slot / compressive memory organ** (`8–32` read/write-gated slots) tested against a **parameter-matched** Somnium baseline on **long-delay cue recall**.

---

## 假设 (Hypothesis)

**H1**: Attaching a `K=16` read/write-gated `SlotMemory` ($O(K)$ per-step cost, independent of sequence length $T$) to Somnium (`d_h=64`, `ln_post`) achieves **$\ge 2.0\times$** the long-delay (`D=64`) cue-recall accuracy of a **parameter-matched** memoryless Somnium baseline (`d_h` widened to match total parameters) on a $4\times 4$ grid multi-cue delayed-recall task, without degrading short-delay (`D=2`) accuracy by more than `2.0 pp`.

---

## 操纵 (Manipulation)

- **Task (`GridDelayedCue`, $4\times 4$ grid = 16 cells, `C=8` landmark classes, chance = `12.5%`)**:
  - **Cue phase (`t = 0 .. M-1`, `M = 4` distinct cells)**: Each step presents `[one_hot(cell_i, 16), one_hot(class_i, 8), cue_flag=1, query_flag=0]` (`d_in = 26`).
  - **Delay / distractor phase (`t = M .. M + D - 1`)**: Agent traverses random grid cells observing random distractor classes on the **same** cell & class channels (`cue_flag=0, query_flag=0`). Training samples `D` uniformly from `{2, 4, 8, 16, 32, 48, 64}`; evaluation tests `D ∈ {2, 8, 16, 32, 64}` (`n_eval = 2048` per delay).
  - **Query step (`t = M + D`)**: Input presents `[one_hot(cell_q, 16), zeros(8), cue_flag=0, query_flag=1]` for a randomly chosen cue cell `cell_q` from the cue phase; target is `class_q ∈ {0..7}`.
- **自变量 (2 parameter-matched Somnium arms, lockstep on bit-identical batches)**:
  1. `mem`: `d_h = 64` `Substrate(ln_post)` + `Yang/Yin/Taiji` + `SlotMemory(n_slots=16, d_m=32)`.
  2. `base`: Identical `Substrate(ln_post)` + `Yang/Yin/Taiji` with `n_slots = 0` and `d_h` automatically widened (`matched_base_dh`) so `params_base` matches `params_mem` within `< 2%`.
- **固定 (Fixed)**:
  - Runner & outputs: `experiments/memory/run_iter17.py` → `experiments/memory/iter17_cue_s{0,1,2}.final.json` (with Spot-safe mid-run checkpointing every 1000 steps).
  - Steps: `4000`, `batch = 64`, `lr = 1e-3` (Adam), `clip = 1.0`, `d_e = 32`.
  - Seeds: **`{0, 1, 2}`** (`≥ 3` seeds).
  - Environment: `ai-somnium-trainer` (`us-central1-b`, `g2-standard-4` Spot, 1× L4, `PyTorch 2.14.1+cu126`).

---

## 门限 (Gates — Locked Before Execution)

- **Floor Gate (Instrument Validity — per `ITER15` lesson)**:
  - `acc_base["64"] <= 0.45` on **≥ 2/3 seeds** (confirms long-horizon decay exists on `base` so `2.0×` is mathematically reachable below `1.00`; otherwise log `inconclusive / ceiling`).
- **Primary Gate (`G1` — Long-Delay Recall)**:
  - `ratio_64 = acc_mem["64"] / acc_base["64"] >= 2.0` **AND** `acc_mem["64"] - acc_base["64"] >= +0.15` on **≥ 2/3 seeds**.
- **Secondary Gate (`G2` — Short-Delay Non-Degradation)**:
  - `delta_acc_2 = acc_mem["2"] - acc_base["2"] >= -0.02` (`≤ 2.0 pp` drop) on **≥ 2/3 seeds**.
- **Full Pass**: `Floor` ∧ `G1` ∧ `G2` on **≥ 2/3 seeds**.

---

## Kill Criterion

- **Kill**: Floor Gate holds, AND (`ratio_64 < 1.2` OR `acc_mem["64"] - acc_base["64"] < +0.05`) on **≥ 2/3 seeds**, OR seed directions split → **close P2 Memory Organ line** (`FUTURE-WORK.md` §2 P2) and log negative result in `results/registry.md`.

---

## 算力与预算 (Compute & Budget)

- **GPU**: 1× NVIDIA L4 (`ai-somnium-trainer`, `us-central1-b`, `g2-standard-4` Spot).
- **预估**: 3 seeds × ~25–35 min ≈ **~1.5 GPU-hours** (~**\$0.50–\$0.80** Spot; well inside the \$30 P2 cap).

---

## 负结果登记 (Negative Result Registry)

- `results/registry.md` row: `2026-12-06 | ITER17 grid-cue-slot` (`full·cuda/memory`).

---

## §-R 裁决 (2026-12-06, 3/3 runs on `ai-somnium-trainer` `us-west4-c` L4 Spot, ~51m)

**Verdict: KILL / CLOSED (Floor 3/3 PASS; G1 0/3 FAIL; G2 3/3 PASS → Kill Criterion Triggered 2/3)**

| Seed | `acc_base` (`D=2 / 32 / 64`) | `acc_mem` (`D=2 / 32 / 64`) | `ratio_64` | `Δacc_64` | `Δacc_2` | `gate_cue / rest` |
|---|---|---|---|---|---|---|
| **0** | 0.4170 / 0.3862 / 0.3623 | 0.4116 / 0.4058 / 0.4160 | **1.1482×** | +5.37 pp | −0.54 pp | 0.3970 / 0.1157 |
| **1** | 0.4067 / 0.3618 / 0.3340 | 0.4209 / 0.4004 / 0.4077 | **1.2207×** | +7.37 pp | +1.42 pp | 0.3933 / 0.1285 |
| **2** | 0.4072 / 0.3770 / 0.3496 | 0.4189 / 0.4102 / 0.3965 | **1.1342×** | +4.69 pp | +1.17 pp | 0.4357 / 0.1231 |
| **Mean** | 0.4103 / 0.3750 / 0.3486 | 0.4171 / 0.4055 / 0.4067 | **1.1677×** | **+5.81 pp** | **+0.68 pp** | 0.4087 / 0.1224 |

- **Param Match**: `params_mem = 23,052` (`d_h=64, K=16, d_m=32`) vs `params_base = 23,122` (`d_h=92`), `Δ = +0.30%`.
- **Floor Gate (`acc_base["64"] <= 0.45`)**: **PASSED 3/3** (`0.3623 / 0.3340 / 0.3496`).
- **Primary Gate (`G1`: `ratio_64 >= 2.0` ∧ `Δacc_64 >= +0.15`)**: **FAILED 0/3** (`1.15–1.22×`, `+4.69` to `+7.37 pp`).
- **Secondary Gate (`G2`: `Δacc_2 >= -0.02`)**: **PASSED 3/3**.
- **Kill Criterion (`Floor` ∧ `(ratio_64 < 1.2 ∨ Δacc_64 < +0.05)` on ≥2/3 seeds)**: **TRIGGERED 2/3** (`s0`: `ratio_64=1.1482`; `s2`: `ratio_64=1.1342, Δacc_64=+0.0469`).
- **Conclusion**: While `SlotMemory` learned `~3.3×` cue-vs-distractor write-gate selectivity (`0.41` vs `0.12`) and consistently added `+4.7–7.4 pp` at `D=64`, soft location-addressed slots hit a `~0.42` multi-cue binding ceiling even at `D=2` and fall far short of the `2.0×` gate. Per the locked Kill Criterion, **P2 Memory Organ line is closed** (`FUTURE-WORK.md` §2 P2); proceed to **P3 (`ITER18` — Out-of-Grid Symbolic World / MiniGrid)**.

