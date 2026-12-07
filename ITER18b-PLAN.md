# ITER18b-PLAN — P3 MiniGrid-DoorKey-6x6-v0 (`d_h=256, hidden=128, 1800 cycles`)

## 1. 背景与动机
`ITER18` (`d_h=64, hidden=64, 600 cycles`) 在 `MiniGrid-DoorKey-6x6-v0` 上 Stage 1 `L1` 0/3 失败：`r2_wake_end` 仅 `0.1132 / 0.0013 / 0.0270`，低于 `r2_copy = 0.2079 / 0.3386 / 0.2375`；`dream_first` 平均高 `+0.0845`。
由于 `d_obs=147` 远大于 `d_h=64`，MLP 编码器存在明显容量与训练周期不足。本轮 (`ITER18b`) 仅放大模型容量与训练轮次 (`d_h=256, hidden=128, cycles=1800`)，检验纯容量/时长扩容能否跨越 Stage 1 `L1` 门限。

## 2. 预注册配置
- **环境**: `MiniGrid-DoorKey-6x6-v0` (`d_obs=147`, `n_act=7`)
- **模型**: `WorldModel` with `d_h=256`, `hidden=128`
- **训练**: `cycles=1800`, `episodes_per_cycle=4`, `horizon=128`, `wake_batches=10`, `batch=32`, `t_win=8`, `dream_pre=200`, `lr=1e-3`, `clip=1.0`, `eval_every=60`, `save_every=300`, `eval_episodes=20`
- **Seeds**: `0, 1, 2` (`--tag-suffix _dh256`)
- **产物**: `experiments/minigrid/iter18_mg_s{0,1,2}_dh256.final.json`

## 3. 预注册判据 (Pass / Kill Gates)
- **Stage 1 (`L1` 基础可学性)**: `r2_wake_end >= 0.50` **且** `learn_margin = r2_wake_end - r2_copy >= 0.10`，须 **3/3** seeds 达标。
- **Stage 2 (`G1` 梦境效率)**: `eff >= 1.20`，须 **>= 2/3** seeds 达标。
- **Stage 2 (`G2` 终态无退化)**: `delta_end >= -0.02`，须 **>= 2/3** seeds 达标。

## 4. `ITER19` 自动分支规则
1. 若 **Stage 1 `L1` 失败** (`< 3/3`): 确认 MLP 扁平编码器在 MiniGrid 空间观测上存在结构性瓶颈，**`ITER19` 分支至 Conv2D 空间编码器** (`7x7x3` MiniGrid 网格卷积编码 + 解码)。
2. 若 **`L1` 通过且 `G1`/`G2` 通过**: 宣布 P3 MiniGrid 过关，推进至 P3/P4 下一目标世界。
3. 若 **`L1` 通过但 `G1` 失败**: 诊断 MiniGrid 上的 dream 效率瓶颈并设计 `ITER19` 针对性消融。
