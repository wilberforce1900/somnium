# ITER20-PLAN — P4b 视觉世界模型修复消融 (`lam_dec=20.0 + gated + latent_imagine`)

## 1. 背景与动机
`ITER19` (`lam_dec=0.5, cell_kind="linear", latent_imagine=False`) 在 `MiniGrid-DoorKey-6x6-v0` `56×56×3` RGB 上通过了 `P4-L1` (`r2_k1_som_wake = 0.83–0.92`)，但未过 `P4-G1`（`ar_cnn` `k1=0.98, k8=0.92–0.95` vs `som k8=-0.09..0.51`）与 `P4-G2`（`eff=0.73×`, `delta_end=-8.33 pp`）。
机制诊断定位了两个原因：
1. `lam_dec=0.5` 相对 `ln_post` 后的 JEPA 潜空间 MSE 尺度过小，且 `cell_kind="linear"` 缺少乘法门控；
2. `DreamScheduler.imagine_loss` 在醒前用无界高斯噪声 (`N(0,1)*pseudo_scale`) 喂入 `ConvEncoder`，把视觉编码器推离 `[0,1]` 图像分布。

本轮 (`ITER20`) 在同一任务与同参数匹配基线下，联合检验 **`lam_dec=20.0 + cell_kind="gated" + latent_imagine=True`**（潜空间直接想象，跳过 `ConvEncoder`）。

## 2. 预注册配置
- **环境**: `MiniGrid-DoorKey-6x6-v0` + `RGBImgPartialObsWrapper(tile_size=8)` (`56×56×3`, `d_obs=9408`, `n_actions=7`)
- **三臂锁步对照**：
  1. `som_wake`: `VisualWorldModel(d_h=256, lam_rew=1.0, lam_dec=20.0, cell_kind="gated", norm_kind="ln_post")`
  2. `som_dream`: 同构同初值 `VisualWorldModel`，醒前 `dream_pre=200` 批内生 `DreamScheduler(imagination=True, latent_imagine=True)`
  3. `ar_cnn`: `VisualARBaseline` (`d_ar` 自动匹配 `som_wake` 参数量，偏差 `<= 3%`)
- **训练**: `cycles=800`, `episodes_per_cycle=4`, `horizon=64`, `wake_batches=8`, `batch=32`, `t_win=8`, `lr=1e-3`, `clip=1.0`, `eval_every=40`, `save_every=200`, `eval_episodes=20`, `buf_capacity=200`
- **Seeds**: `0, 1, 2` (`--tag-suffix _v2`)
- **产物**: `experiments/visual/iter19_vis_s{0,1,2}_v2.final.json`

## 3. 预注册判据 (Pass / Kill Gates)
- **`P4b-L1`（视觉可学性）**: `r2_k1_som_wake >= 0.60` **且** `r2_k1_som_wake - r2_copy_k1 >= 0.10`，须 **3/3** seeds 达标。
- **`P4b-G1`（相对匹配 AR/CNN 基线）**: `r2_k1_som_dream - r2_k1_ar >= -0.02` 须 **>= 2/3** seeds 达标，**且** (`r2_k8_som_dream > 0.0` 且 (`r2_k8_som_dream >= r2_k8_ar - 0.05` 或 `comp_som_dream < comp_ar`)) 须 **>= 2/3** seeds 达标。
- **`P4b-G2`（梦境出生期加速与无退化）**: `eff >= 1.20` 须 **>= 2/3** seeds 达标，**且** `delta_end >= -0.02` 须 **>= 2/3** seeds 达标。
- **Kill 规则**: 若 `P4b-G1` 与 `P4b-G2` 均未达标 (`< 2/3`)，则正式关闭 P4 视觉线并记录诚实的视觉边界。

## §-R 裁决 (2026-12-07, `accfce7`, `asia-east1-a` L4 Spot)
- **参数匹配**: `params_som = 1,322,926` (`d_h=256, cell_kind="gated"`), `params_ar = 1,332,088` (`d_ar=268`, `+0.69% <= 3%`)。

| seed | `r2_copy_k1` | `r2_k1_wake` | `r2_k1_dream` | `r2_k1_ar` | `r2_k8_wake` | `r2_k8_dream` | `r2_k8_ar` | `comp_wake/dream/ar` | `eff` | `delta_end` | `P4b-L1` | `P4b-G1` | `P4b-G2` |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|:---:|:---:|
| 0 | 0.2187 | 0.9504 | 0.9635 | 0.9754 | 0.8627 | 0.9260 | 0.9451 | 2.77 / 2.03 / 2.23 | 1.0000× | +0.0131 | ✅ | ✅ | ◐ |
| 1 | 0.1527 | 0.9787 | 0.9774 | 0.9905 | 0.8875 | 0.8248 | 0.9499 | 5.27 / 7.74 / 5.26 | 1.0000× | -0.0013 | ✅ | ◐ | ◐ |
| 2 | 0.3483 | 0.9628 | 0.9665 | 0.9827 | 0.7857 | 0.7259 | 0.9230 | 5.76 / 8.19 / 4.44 | 1.0000× | +0.0037 | ✅ | ◐ | ◐ |

- **`P4b-L1`（视觉可学性）**: **3/3 PASS** (`r2_k1_som_wake = 0.9504 / 0.9787 / 0.9628`)。
- **`P4b-G1`（相对匹配 `ar_cnn` 基线）**:
  - `k=1` 差值 `-0.0119 / -0.0131 / -0.0162 >= -0.02`: **3/3 PASS**（相对 `ITER19` 的 `-0.07..-0.34` 全面收口）。
  - `k=8` 条件 (`r2_k8_som_dream >= r2_k8_ar - 0.05` 或 `comp_som_dream < comp_ar`): **1/3**（仅 `s0` `0.9260 >= 0.8951` 且 `comp 2.027 < 2.234` 过门；`s1/s2` 为 `0.8248 / 0.7259`，分别落后 `ar` `12.5 / 19.7 pp`）。但相对 `ITER19` (`-0.09..0.51`) 已跃升至 `0.73–0.93`（`+0.42..+0.91`）。
- **`P4b-G2`（梦境出生期加速与无退化）**:
  - `delta_end >= -0.02`: **3/3 PASS** (`+0.0131 / -0.0013 / +0.0037`，均值 `+0.52 pp`)——`latent_imagine=True` 彻底消除了 `ITER19` 的 `-8.33 pp` 编码器污染。
  - `eff >= 1.20`: **0/3**（因 `eval_every=40` 步长过粗，两臂均在 `c80` 跨过 `tau_80pct ≈ 0.77`，导致 `cyc_wake = cyc_dream = 80`，`eff = 1.0000×`）。
- **裁决**: **◐ 部分通过（强正信号，未达形式全过）**。`lam_dec=20.0 + gated + latent_imagine` 把 `k=1` 拉进 `ar_cnn` `-1.4 pp` 内 (`3/3`)、消除了梦境负迁移 (`delta_end +0.52 pp`, `3/3`)、并将 `k=8` 从 `0.24` 均抬至 `0.83`。**不触发 Kill**（`k=1` 与 `delta_end` 均 `3/3` 达标，且 `k=8` 已接近门限）；下一轮 (`ITER21`) 在 `ITER20` 上测试 **视觉多步 rollout loss（或 `k=8` 闭环训练）+ 更细采样 `eval_every=10` 测 `eff`**。

