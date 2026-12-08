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
