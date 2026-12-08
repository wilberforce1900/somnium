# ITER21-PLAN — P4c 视觉多步潜空间 JEPA 展开 + 细粒度梦效率 (`lam_ol=0.3 + early_eval_every=10`)

## 1. 背景与动机
`ITER20` (`lam_dec=20.0, cell_kind="gated", latent_imagine=True`) 在 `MiniGrid-DoorKey-6x6-v0` `56×56×3` RGB 上把 `k=1` 拉进 `ar_cnn` `-1.4 pp` 内 (`3/3` 过门)，把 `delta_end` 从 `-8.33 pp` 修复至 `+0.52 pp` (`3/3` 过门)，并把 `k=8` 从 `0.24` 抬至 `0.83` (`1/3` 过门 vs `ar_cnn` `0.94`)；同时因 `eval_every=40` 太粗，两臂均在 `c80` 跨过 `tau_80pct`，导致 `eff=1.00×` 无法分辨早期速度差。

本轮 (`ITER21`) 在 `ITER20` 基础上：
1. 在 `VisualWorldModel.loss_on_batch` 加入多步潜空间展开损失 `lam_ol=0.3`（`t=0` 接地后，在潜空间自回归展开 `t=1..T-1`，同时约束潜态 JEPA 预测与像素解码），直接优化长视野闭环一致性；
2. 评估同时报告像素回投 `r2_k8` 与原生潜空间展开 `r2_k8_lat`；
3. 开启 `early_eval_every=10`（`cyc <= 120` 每 10 周期评估一次），精确测量 `eff = cyc_wake / cyc_dream`。

## 2. 预注册配置
- **环境**: `MiniGrid-DoorKey-6x6-v0` + `RGBImgPartialObsWrapper(tile_size=8)` (`56×56×3`, `d_obs=9408`, `n_actions=7`)
- **三臂锁步对照**：
  1. `som_wake`: `VisualWorldModel(d_h=256, lam_rew=1.0, lam_dec=20.0, lam_ol=0.3, cell_kind="gated", norm_kind="ln_post")`
  2. `som_dream`: 同构同初值 `VisualWorldModel`，醒前 `dream_pre=200` 批内生 `DreamScheduler(imagination=True, latent_imagine=True)`
  3. `ar_cnn`: `VisualARBaseline` (`d_ar=268`, `+0.69% <= 3%`)
- **训练**: `cycles=800`, `episodes_per_cycle=4`, `horizon=64`, `wake_batches=8`, `batch=32`, `t_win=8`, `lr=1e-3`, `clip=1.0`, `early_eval_every=10`, `eval_every=40`, `save_every=200`, `eval_episodes=20`, `buf_capacity=200`
- **Seeds**: `0, 1, 2` (`--tag-suffix _v3`)
- **产物**: `experiments/visual/iter19_vis_s{0,1,2}_v3.final.json`

## 3. 预注册判据 (Pass / Kill Gates)
- **`P4c-G1` (`k=1` vs `ar_cnn`)**: `r2_k1_som_dream - r2_k1_ar >= -0.02`，须 **>= 2/3** seeds 达标。
- **`P4c-G2` (`k=8` 开环 vs `ar_cnn`)**: `max(r2_k8_lat_som_dream, r2_k8_som_dream) >= r2_k8_ar - 0.02` **且** `> 0.0`，须 **>= 2/3** seeds 达标。
- **`P4c-G3` (细粒度梦境效率与无退化)**: `eff >= 1.20` 须 **>= 2/3** seeds 达标，**且** `delta_end >= -0.02` 须 **>= 2/3** seeds 达标。

## 4. `ITER22` 自动分支规则
1. 若 **`P4c-G1` 与 `P4c-G2` 通过**: 视觉 O(1) 状态在 `k=1` 与 `k=8` 上全面站住，推进至 **P5 视觉缩放律** 或更复杂视觉世界 (`ITER22`)。
2. 若 **`P4c-G2` 失败**: 诚实关闭 P4 视觉多步展开线，记录视觉 `k=8` 边界，并分支至 **P3/P5 符号泛化线** (`MiniGrid-DoorKey-8x8-v0` / `UnlockPickup`)。

## §-R 裁决 (2026-12-08, `f40ca76`, `asia-east1-a` L4 Spot)
- **参数匹配**: `params_som = 1,322,926` (`d_h=256, cell_kind="gated", lam_ol=0.3`), `params_ar = 1,332,088` (`d_ar=268`, `+0.69% <= 3%`)。

| seed | `r2_k1_wake` | `r2_k1_dream` | `r2_k1_ar` | `r2_k8_dream` | `r2_k8_lat_dream` | `r2_k8_ar` | `comp_dream/lat/ar` | `eff` | `delta_end` | `P4c-G1` | `P4c-G2` | `P4c-G3` |
|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|:---:|:---:|
| 0 | 0.9476 | 0.9569 | 0.9759 | 0.9103 | 0.8487 | 0.9442 | 2.08 / 3.51 / 2.32 | 1.1111× | +0.0093 | ✅ | ❌ | ◐ |
| 1 | 0.9626 | 0.9702 | 0.9898 | 0.8841 | 0.8172 | 0.9247 | 3.90 / 6.14 / 7.40 | 1.0000× | +0.0076 | ✅ | ❌ | ◐ |
| 2 | 0.9540 | 0.9572 | 0.9824 | 0.7280 | 0.7110 | 0.9203 | 6.36 / 6.76 / 4.52 | 1.0000× | +0.0032 | ❌ | ❌ | ◐ |

- **`P4c-G1` (`k=1` vs `ar_cnn`)**: **2/3 PASS** (`-0.0190 / -0.0196 / -0.0252`，`s0/s1 >= -0.02`)。
- **`P4c-G2` (`k=8` 开环 vs `ar_cnn`)**: **0/3 FAIL** (`max(r2_k8_lat, r2_k8) = 0.9103 / 0.8841 / 0.7280`，均 `0.8408` vs `ar_cnn = 0.9297`，差 `-3.39 / -4.06 / -19.23 pp`；`s0/s1` 复合比 `2.08 / 3.90` 低于 `ar_cnn` `2.32 / 7.40`，但绝对 `k=8` 仍差 `3.4–19.2 pp`)。
- **`P4c-G3` (细粒度梦效率与无退化)**: `delta_end` **3/3 PASS** (`+0.0093 / +0.0076 / +0.0032`，均 `+0.67 pp`，3/3 `som_dream > som_wake`)；`eff` **0/3 FAIL** (`1.1111 / 1.0000 / 1.0000×`，高容量档 `d_h=256` 样本效率近 `1.0×`，复现 `ITER10` 容量-调度交互律)。
- **裁决**: **❌ `P4c-G2` 未过（诚实关闭 P4 视觉多步展开线）**。经过 `ITER19→20→21` 三轮系统消融，P4 视觉边界已清晰测出：Somnium 可学会 `56×56` RGB 视觉预测（`k=1` 达 `0.96`，`k=8` 达 `0.84`），但同参数量 `ar_cnn` (`GRUCell`) 在 `k=8` 仍稳健高出 `~9 pp` (`0.93`)。依 §4 分支规则 2，**关闭 P4 视觉线，分支至 `ITER22` P3/P5 符号泛化线（`MiniGrid-DoorKey-8x8-v0` / `UnlockPickup`）**。

