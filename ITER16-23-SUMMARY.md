# Somnium Post-v1.5 Campaign Synthesis (`P0` + `ITER16–ITER23`)

> **Scope**: All experiments conducted after Paper v1.5 (`ITER15c`) on NVIDIA L4 GPU Spot instances, pre-registered in `ITERxx-PLAN.md`, logged in `results/registry.md`, and backed by committed `.final.json` artifacts.

## 1. Executive Summary Across Research Axes

| Axis | Iterations | Outcome | Key Quantitative Finding (3-Seed Means) |
|---|---|---|---|
| **P0** Open-Loop Decomposition | `P0` | **Complete** | `75.8%` of `k=16` R² gap occurs during `k=2..16` rollout (`P0-R4B-DECOMP.md`). |
| **P1** Open-Loop Rollout Training | `ITER16`, `ITER16b` | **Kill / Closed** | Scheduled sampling lifts `k=16` (`+37.33 pp` / `+17.44 pp`) and lowers compounding (`1.42×` / `1.73×`), but sacrifices `k=1` (`-23.43 pp` / `-26.62 pp`, 3/3 Kill). |
| **P2** Compressive Memory Organ | `ITER17` | **Kill / Closed** | `SlotMemory(K=16, d_m=32)` learns cue-selective writes (`gate_cue=0.41` vs `0.12`), but `D=64` recall ratio is `1.17×` (`+5.81 pp`) vs `2.0×` gate (`0/3`). |
| **P3** Out-of-Grid Symbolic Worlds | `ITER18`, `ITER18b`, `ITER22`, `ITER23` | **Pass (with boundary)** | `d_h=64, 600cyc` fails `L1` (`0/3`); scaling to `d_h=256, 1800cyc` passes `DoorKey-6x6`, `DoorKey-8x8`, and `UnlockPickup` (`L1 3/3`). Dream speedup (`~1.34×`) appears specifically when cold-start/difficulty bottleneck is active. |
| **P4** Visual World Model (`56×56×3` RGB) | `ITER19`, `ITER20`, `ITER21` | **Closed at boundary** | `lam_dec=20.0 + gated + latent_imagine` fixes dream negative transfer (`delta_end: -8.33 pp → +0.67 pp`) and closes `k=1` to `0.96` (`-1.9 pp` vs `ar_cnn`), but `k=8` (`0.84`) remains below `ar_cnn` (`0.93`, `0/3`). |

---

## 2. Detailed Results by Axis

### 2.1 P1 — Open-Loop Exposure Bias (`ITER16`, `ITER16b`, `d_h=64`, `k=4`, 3 seeds)
- **`ITER16` (`rollout_ss`, `p_self: 0→1`)**: `k=16` ΔR² = `+42.14 / +41.17 / +28.68 pp` (mean `+37.33 pp`, 3/3 PASS), compounding ratio `1.25 / 1.80 / 1.22×` (mean `1.42×` vs base `5.05×`, AR `6.77×`), **but** `k=1` ΔR² = `-21.50 / -24.67 / -24.11 pp` (3/3 Kill `< -2 pp`).
- **`ITER16b` (`0.5*L_tf + 0.5*L_rollout`)**: `k=16` ΔR² = `+44.28 / -3.33 / +11.37 pp` (mean `+17.44 pp`, 2/3 PASS), compounding `1.12 / 2.45 / 1.61×` (mean `1.73×`), **but** `k=1` ΔR² = `-24.43 / -31.71 / -23.71 pp` (3/3 Kill).
- **Paper takeaway**: Demonstrates a strict `k=1` vs `k=16` Pareto trade-off at `d_h=64` under open-loop pixel/latent feedback.

### 2.2 P2 — Compressive Slot Memory (`ITER17`, 4×4 Delayed Cue, `D ∈ {2..64}`, 3 seeds)
- Parameter-matched (`SlotMemory(K=16, d_m=32)` vs `d_h=92` baseline, `+0.3%` params).
- Baseline `D=64` floor met `3/3` (`0.362 / 0.334 / 0.350 <= 0.45`).
- `SlotMemory` `D=64` recall ratio = `1.15 / 1.22 / 1.13×` (mean `1.17×`, gate `>= 2.0×`: `0/3`), Δacc_64 = `+5.37 / +7.37 / +4.69 pp` (mean `+5.81 pp`). `G2` (`D=2`) passed `3/3` (`-0.54 / +1.42 / +1.17 pp`).
- **Paper takeaway**: Soft positional slot addressing learns selective cue gating (`0.41` vs `0.12`) without harming short-term recall, but hits a binding ceiling (`~0.42`) insufficient for 2× long-delay recall.

### 2.3 P3 & P5 — Out-of-Grid Symbolic MiniGrid & Width Scaling (`ITER18`, `ITER18b`, `ITER22`, `ITER23`)

| Iter | Env | `d_h / hidden` | Params | `r2_copy` (mean) | `r2_wake_end` (mean) | `r2_dream_end` (mean) | `eff` (`wake/dream`) | `delta_end` (mean) | `L1 / G1 / G2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ITER18` | `DoorKey-6x6-v0` | `64 / 64` | `36,510` | `0.2613` | `0.0472` | `0.1317` | `—` | `+8.45 pp` | `0/3 / — / —` (**Kill**) |
| `ITER18b` | `DoorKey-6x6-v0` | `256 / 128` | `290,462` | `0.2613` | `0.5918` | `0.6352` | `1.3367×` | `+4.34 pp` | `3/3 / 3/3 / 3/3` (**PASS**) |
| `ITER22-A` | `DoorKey-8x8-v0` | `256 / 128` | `290,462` | `0.2801` | `0.5894` | `0.5950` | `1.1370×` | `+0.56 pp` | `3/3 / 1/3 / 3/3` (**P3b PASS**) |
| `ITER22-B` | `DoorKey-8x8-v0` | `512 / 256` | `1,039,518` | `0.2801` | `0.5740` | `0.5799` | `1.3333×` | `+0.58 pp` | `3/3 / 3/3 / 3/3` (**PASS**) |
| `ITER23-A` | `UnlockPickup-v0` | `256 / 128` | `290,462` | `0.2502` | `0.7548` | `0.7314` | `0.9970×` | `-2.34 pp` | `3/3 / 0/3 / 2/3` (**P3c PASS**) |
| `ITER23-B` | `UnlockPickup-v0` | `512 / 256` | `1,039,518` | `0.2502` | `0.7094` | `0.7463` | `0.9907×` | `+3.69 pp` | `3/3 / 0/3 / 3/3` (**P3c PASS**) |

- **Paper takeaways (P3/P5)**:
  1. **Out-of-grid generality**: Somnium transfers to partially-observable egocentric symbolic worlds (`MiniGrid-DoorKey-6x6/8x8`, `UnlockPickup`) once minimum capacity (`d_h=256`) and horizon (`1800` cycles) are met (`L1 3/3` across all three environments).
  2. **Width saturation**: Increasing `d_h` from `256` (`290k` params) to `512` (`1.04M` params) does not raise asymptotic `R²` (`-1.54 pp` on `DoorKey-8x8`, `-4.54 pp` wake on `UnlockPickup`).
  3. **Conditional dream acceleration law**: `dream_first` (`200` endogenous batches) delivers `~1.33–1.34×` sample efficiency **when and only when** the task-width pair exhibits slow wake start (`DoorKey-6x6` `d_h=256`: `1.34×`; `DoorKey-8x8` `d_h=512`: `1.33×` where `wake_only` lags from `660` to `800` cycles), whereas on easier-to-optimize `UnlockPickup` (`R² ~0.75`) `eff` is `~1.00×` while `dream_first` still stabilizes late-training variance (`+3.69 pp` at `d_h=512`).

### 2.4 P4 — Visual World Model (`MiniGrid-DoorKey-6x6-v0` RGB `56×56×3`, `d_obs=9408`, 3 seeds)

| Iter | Configuration | Params (`som` / `ar`) | `r2_k1` (`wake` / `dream` / `ar`) | `r2_k8` (`wake` / `dream` / `ar`) | `eff` | `delta_end` | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| `ITER19` | `lam_dec=0.5, linear, obs_imagine` | `1.057M / 1.063M` | `0.880 / 0.796 / 0.983` | `0.396 / 0.238 / 0.942` | `0.73×` | `-8.33 pp` | `P4-L1` PASS, `G1/G2` FAIL |
| `ITER20` | `lam_dec=20.0, gated, latent_imagine` | `1.323M / 1.332M` | `0.964 / 0.969 / 0.983` | `0.845 / 0.826 / 0.939` | `1.00×` | `+0.52 pp` | `k=1` & `delta_end` 3/3 PASS |
| `ITER21` | `ITER20 + lam_ol=0.3, early_eval=10` | `1.323M / 1.332M` | `0.955 / 0.961 / 0.983` | `0.850 / 0.841 / 0.930` | `1.04×` | `+0.67 pp` | `P4c-G1` 2/3, `G2` 0/3 (**Closed**) |

- **Paper takeaways (P4)**:
  1. **Encoder-safe dreaming (`latent_imagine`)**: Feeding unbounded `N(0,1)` pseudo-observations through a `ConvEncoder` corrupts visual representations (`-8.33 pp`, `0.73×`); moving endogenous imagination directly into latent space (`rollout_step_latent`) eliminates negative transfer (`+0.52 pp` / `+0.67 pp`, `3/3` PASS).
  2. **Visual boundary**: With `lam_dec=20.0` and `gated` cells, Somnium matches a parameter-matched `ConvEncoder+GRUCell+ConvDecoder` baseline within `~2 pp` at `k=1` (`0.961` vs `0.983`) and reaches `0.841` at `k=8`, but trails the `GRUCell` baseline (`0.930`) on 8-step open-loop visual rollout.
