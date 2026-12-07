# ITER19-PLAN — P4 视觉世界模型 (`MiniGrid-DoorKey-6x6-v0` RGB `56×56×3`)

## 1. 背景与动机
`ITER18b` 在 `MiniGrid-DoorKey-6x6-v0` 符号观测 (`d_obs=147`) 上以 `d_h=256, hidden=128, 1800cyc` 全面通过 `L1/G1/G2` (`3/3`)，依 [FUTURE-WORK.md](FUTURE-WORK.md) §2 解锁 **P4 视觉世界模型**。
本轮 (`ITER19`) 将输入从符号向量切换为 `RGBImgPartialObsWrapper(tile_size=8)` 渲染的 **`56×56×3` RGB 图像** (`d_obs=9408`)，为 Somnium 接入轻量 `ConvEncoder + ConvDecoder`，并与 `±3%` 参数匹配的 `VisualARBaseline` (`ConvEncoder + GRUCell + ConvDecoder`) 在单步 (`k=1`) 与开环 (`k=8`) 上进行锁步对照。

## 2. 预注册配置
- **环境**: `MiniGrid-DoorKey-6x6-v0` + `RGBImgPartialObsWrapper(tile_size=8)` (`56×56×3`, `d_obs=9408`, `n_actions=7`)
- **三臂锁步对照**（同 seed 同 episode 流、同醒期窗抽样）：
  1. `som_wake`: `VisualWorldModel(d_h=256, lam_rew=1.0, lam_dec=0.5, norm_kind="ln_post")`
  2. `som_dream`: 同构同初值 `VisualWorldModel`，醒前先跑 `dream_pre=200` 批内生 `DreamScheduler` (`imagination=True`)
  3. `ar_cnn`: `VisualARBaseline` (`d_ar` 自动匹配 `som_wake` 参数量，偏差 `<= 3%`)
- **训练**: `cycles=800`, `episodes_per_cycle=4`, `horizon=64`, `wake_batches=8`, `batch=32`, `t_win=8`, `lr=1e-3`, `clip=1.0`, `eval_every=40`, `save_every=200`, `eval_episodes=20`, `buf_capacity=200`
- **Seeds**: `0, 1, 2`
- **产物**: `experiments/visual/iter19_vis_s{0,1,2}.final.json`

## 3. 预注册判据 (Pass / Kill Gates)
- **`P4-L1`（视觉可学性）**: `r2_k1_som_wake >= 0.60` **且** `r2_k1_som_wake - r2_copy_k1 >= 0.10`，须 **3/3** seeds 达标。
- **`P4-G1`（相对匹配 AR/CNN 基线）**: `r2_k1_som_dream - r2_k1_ar >= -0.02` 须 **>= 2/3** seeds 达标，**且** (`r2_k8_som_dream > 0.0` 且 (`r2_k8_som_dream >= r2_k8_ar` 或 `comp_som_dream < comp_ar`)) 须 **>= 2/3** seeds 达标。
- **`P4-G2`（梦境出生期加速与无退化）**: `eff >= 1.20` 须 **>= 2/3** seeds 达标，**且** `delta_end >= -0.02` 须 **>= 2/3** seeds 达标。

## 4. `ITER20` 自动分支规则
1. 若 **`P4-L1` 与 `P4-G1` 通过**: 视觉 O(1) 状态在 `k=1` 与 `k=8` 开环上站住，推进至 **P5 缩放律** 或 **P4 更复杂视觉世界 / 长开环** (`ITER20`)。
2. 若 **`P4-L1` 通过但 `P4-G1` 在 `k=8` 漂移失败**: 诊断视觉潜态开环复合误差，立项 `ITER20` 视觉闭环/多步 JEPA (`L_rollout` / `lam_dec` 消融)。
3. 若 **`P4-L1` 失败**: 按 [FUTURE-WORK.md](FUTURE-WORK.md) §2 暂停视觉线并记录视觉边界。

## §-R 裁决 (2026-12-07, `75f0703`, `us-west4-c` → `us-west4-a` L4 Spot)
- **参数匹配**: `params_som = 1,056,686` (`d_h=256`), `params_ar = 1,062,852` (`d_ar=224`, `+0.58% <= 3%`)。

| seed | `r2_copy_k1` | `r2_k1_wake` | `r2_k1_dream` | `r2_k1_ar` | `r2_k8_wake` | `r2_k8_dream` | `r2_k8_ar` | `comp_wake/dream/ar` | `eff` | `delta_end` | `P4-L1` | `P4-G1` | `P4-G2` |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|:---:|:---:|
| 0 | 0.2187 | 0.9197 | 0.9083 | 0.9768 | 0.4053 | 0.5068 | 0.9549 | 7.41 / 5.38 / 1.94 | 0.6923× | -0.0114 | ✅ | ❌ | ❌ |
| 1 | 0.1527 | 0.8323 | 0.6506 | 0.9897 | 0.3475 | -0.0887 | 0.9458 | 3.89 / 3.12 / 5.25 | 0.6500× | -0.1817 | ✅ | ❌ | ❌ |
| 2 | 0.3483 | 0.8865 | 0.8296 | 0.9815 | 0.4353 | 0.2971 | 0.9238 | 4.98 / 4.12 / 4.12 | 0.8571× | -0.0569 | ✅ | ❌ | ❌ |

- **`P4-L1`（视觉可学性）**: **3/3 PASS** (`r2_k1_som_wake = 0.9197 / 0.8323 / 0.8865 >= 0.60`，相对 `r2_copy_k1` 增益 `+0.7010 / +0.6796 / +0.5382 >= 0.10`)。
- **`P4-G1`（相对匹配 `ar_cnn` 基线）**: **0/3 FAIL**。`k=1` 差值 `-0.0685 / -0.3391 / -0.1519`（`som_wake` 亦低于 `ar_cnn` `-0.0571 / -0.1574 / -0.0950`）；`k=8` 开环 `r2_k8_som_dream = 0.5068 / -0.0887 / 0.2971`（`som_wake = 0.4053 / 0.3475 / 0.4353`）显著落后于 `ar_cnn` (`0.9549 / 0.9458 / 0.9238`)。
- **`P4-G2`（梦境出生期加速与无退化）**: **0/3 FAIL** (`eff = 0.6923 / 0.6500 / 0.8571× < 1.20`，`delta_end = -0.0114 / -0.1817 / -0.0569`，均值 `-8.33 pp`)。
- **机制诊断**: `DreamScheduler.imagine_loss` 在醒前用无界高斯噪声 (`N(0,1)*pseudo_scale`) 喂入 `ConvEncoder`，导致 `som_dream` 编码器/基底在醒期前陷入 `[0,1]` 图像分布外，拖慢收敛与终态；同时 `som_wake` 本身在 `k=8` 开环 (`0.35–0.44`) 远弱于同参数量 `ar_cnn` (`0.92–0.95`)。
- **裁决**: **◐→❌ `P4-L1` 通过但 `P4-G1/P4-G2` 未过**。依 §4 分支规则 2，**`ITER20` 诊断并消融视觉闭环/多步目标及 `in-range` 视觉梦伪观测（`[0,1]` 裁剪或潜在空间想象）**，检验能否把视觉 `k=8` 与 `som_dream` 拉回匹配 `ar_cnn` 水平。

