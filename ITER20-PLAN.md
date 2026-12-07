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
