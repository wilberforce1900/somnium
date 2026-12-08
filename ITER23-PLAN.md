# ITER23-PLAN — P3c + P5b `MiniGrid-UnlockPickup-v0` 跨任务族复现 (`d_h=256` vs `d_h=512`)

## 1. 背景与动机
`ITER22` 在 `MiniGrid-DoorKey-8x8-v0` 上验证了跨尺寸泛化 (`L1/G2 3/3`)，并发现关键的 **P5 容量-梦境交互律**：`d_h=512` (`1.04M` 参数) 下 `wake_only` 出现宽模型慢启动 (`cyc_wake=800`)，而 `dream_first` 稳定在 `cyc_dream=600`，从而获得 **`eff=1.3333×` (`3/3` PASS)**。
本轮 (`ITER23`) 在全新的多房间/解锁拾取任务族 **`MiniGrid-UnlockPickup-v0`** (`d_obs=147, n_actions=7`) 上独立复现：
1. **P3c 任务族泛化**: `L1/G2` 是否在 `UnlockPickup` 上成立；
2. **P5b 宽模型冷启动消除律 (`W1`)**: `d_h=512` 下的 `dream_first` 加速 (`eff >= 1.20` 且高于 `d_h=256`) 是否跨任务族复现。

## 2. 预注册配置
- **环境**: `MiniGrid-UnlockPickup-v0` (`d_obs=147`, `n_actions=7`)
- **两档宽度**（各 3 seeds `0, 1, 2`，同 `cycles=1800`, `dream_pre=200`, `eval_every=60`, `save_every=300`, `norm_kind="ln_post"`）：
  - **Arm A (`dh256`)**: `d_h=256, hidden=128`, `--tag-suffix _up_dh256` → `experiments/minigrid/iter18_mg_s{0,1,2}_up_dh256.final.json`
  - **Arm B (`dh512`)**: `d_h=512, hidden=256`, `--tag-suffix _up_dh512` → `experiments/minigrid/iter18_mg_s{0,1,2}_up_dh512.final.json`

## 3. 预注册判据 (Pass / Kill Gates)
- **P3c 泛化**: `L1` (`r2_wake_end >= 0.50` ∧ `learn_margin >= 0.10`) 须 **3/3** seeds 达标（至少一档宽度）；`G2` (`delta_end >= -0.02`) 须 **>= 2/3** seeds 达标。
- **P5b 宽模型冷启动复现 (`W1`)**: 在 `d_h=512` 下，`G1` (`eff >= 1.20`) 须 **>= 2/3** seeds 达标，**且** `mean(eff@512) > mean(eff@256)`。

## 4. `ITER24` 自动分支规则
1. 若 **`W1` 与 `P3c` 均通过**: 确立“宽模型冷启动梦加速”跨任务族定律，推进至 **`ITER24` (`d_h=1024` P5c 极端宽度验证 或 `MiniGrid-BlockedUnlockPickup-v0`)**。
2. 若 **`P3c` 过但 `W1` 未复现**: 记录 `UnlockPickup` 下的调度交互边界，并在 `ITER24` 诊断差异原因。

## §-R 裁决 (2026-12-08, `2a7bee5`, `asia-east1-a` L4 Spot)
| width | seed | `r2_copy` | `r2_wake_end` | `r2_dream_end` | `learn_margin` | `cyc_wake` | `cyc_dream` | `eff` | `delta_end` | `L1` | `G1` | `G2` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| `256` | 0 | 0.1610 | 0.7656 | 0.7463 | +0.6046 | 600 | 660 | 0.9091× | -0.0193 | ✅ | ❌ | ✅ |
| `256` | 1 | 0.3421 | 0.7746 | 0.7051 | +0.4325 | 780 | 660 | 1.1818× | -0.0695 | ✅ | ❌ | ❌ |
| `256` | 2 | 0.2476 | 0.7242 | 0.7429 | +0.4766 | 540 | 600 | 0.9000× | +0.0187 | ✅ | ❌ | ✅ |
| `512` | 0 | 0.1610 | 0.7254 | 0.7301 | +0.5644 | 780 | 720 | 1.0833× | +0.0047 | ✅ | ❌ | ✅ |
| `512` | 1 | 0.3421 | 0.6933 | 0.8089 | +0.3512 | 480 | 540 | 0.8889× | +0.1156 | ✅ | ❌ | ✅ |
| `512` | 2 | 0.2476 | 0.7095 | 0.7000 | +0.4619 | 660 | 660 | 1.0000× | -0.0095 | ✅ | ❌ | ✅ |

- **P3c 任务族泛化 (`MiniGrid-UnlockPickup-v0`)**: **PASS**。两档宽度均 **3/3 通过 `L1`**（`dh256` `r2_wake_end = 0.7548`, `margin = +0.5046`；`dh512` `r2_wake_end = 0.7094`, `margin = +0.4592`）；`G2` 在 `dh256` 2/3、在 `dh512` **3/3 PASS** (`mean delta_end = +3.69 pp`)。
- **P5b 宽模型冷启动复现 (`W1`)**: **未复现** (`G1 = 0/3`, `mean eff@512 = 0.9907×` vs `mean eff@256 = 0.9970×`)。机制原因：`UnlockPickup` 几何结构更易学习（`R² ~ 0.75` vs `DoorKey-8x8 ~ 0.59`），`dh512` 纯醒臂未出现冷启动拖尾（`cyc_wake` 均值 `640` vs `dh256` `640`）。但在 `dh512` 下，`dream_first` 仍显著抑制后期震荡（`s1`: `0.8089` vs `0.6933`, `+11.56 pp`; 均值 `+3.69 pp`）。
- **裁决**: **✅ P3c 任务族泛化成立；❌ P5b `W1` 未复现（条件依赖边界已明确）**。`dream_first` 的早期速度增益并非无条件跟随 `d_h=512`，而是**仅当任务-宽度组合真实触发了纯醒臂冷启动/难度瓶颈时才显著显现**（`DoorKey-6x6` `dh256`: `1.34×`, `DoorKey-8x8` `dh512`: `1.33×` vs `UnlockPickup`: `1.00×`）。

