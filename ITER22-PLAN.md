# ITER22-PLAN — P3b + P5a `MiniGrid-DoorKey-8x8-v0` 泛化与宽度缩放 (`d_h=256` vs `d_h=512`)

## 1. 背景与动机
`ITER21` 诚实关闭了 P4 视觉多步展开线并指向 **P3/P5 符号泛化与缩放线**。`ITER18b` 已在 `MiniGrid-DoorKey-6x6-v0` (`d_h=256, hidden=128, 1800cyc`) 全面过关 (`L1/G1/G2 3/3`)。本轮 (`ITER22`) 在更复杂、更长视野的 **`MiniGrid-DoorKey-8x8-v0`** (`d_obs=147, n_actions=7`) 上同时检验：
1. **P3b 跨世界尺寸泛化 (`d_h=256`)**：`L1/G1/G2` 是否在 `8x8` 上继续成立；
2. **P5a 宽度缩放 (`d_h=256` vs `d_h=512`)**：宽度翻倍 (`256 → 512`, `hidden: 128 → 256`) 是否带来明显终态增益，以及 `dream_first` 效率优势是否随容量放大而衰减（检验 `ITER10` 容量-调度交互律）。

## 2. 预注册配置
- **环境**: `MiniGrid-DoorKey-8x8-v0` (`d_obs=147`, `n_actions=7`)
- **两档宽度**（各 3 seeds `0, 1, 2`，同 `cycles=1800`, `dream_pre=200`, `eval_every=60`, `save_every=300`, `norm_kind="ln_post"`）：
  - **Arm A (`dh256`)**: `d_h=256, hidden=128`, `--tag-suffix _8x8_dh256` → `experiments/minigrid/iter18_mg_s{0,1,2}_8x8_dh256.final.json`
  - **Arm B (`dh512`)**: `d_h=512, hidden=256`, `--tag-suffix _8x8_dh512` → `experiments/minigrid/iter18_mg_s{0,1,2}_8x8_dh512.final.json`

## 3. 预注册判据 (Pass / Kill Gates)
- **P3b 泛化 (`dh256`)**:
  - `L1`: `r2_wake_end >= 0.50` **且** `learn_margin >= 0.10`，须 **3/3** seeds 达标。
  - `G1`: `eff >= 1.20`，须 **>= 2/3** seeds 达标。
  - `G2`: `delta_end >= -0.02`，须 **>= 2/3** seeds 达标。
- **P5a 宽度缩放 (`S1`)**: `mean(r2_wake_end@512) - mean(r2_wake_end@256) >= +0.03`（至少 `+3 pp` 缩放增益）。
- **P5a 容量-梦境交互 (`S2`)**: 记录 `eff@512` vs `eff@256` 与 `delta_end@512` vs `delta_end@256`，检验 `dream_first` 优势在高容量档是保持还是衰减。

## 4. `ITER23` 自动分支规则
1. 若 `S1` 通过 (`>= +3 pp`) 且 `8x8` 过门：推进至 **P5b (`d_h=1024` 或 `MiniGrid-UnlockPickup-v0` / `DoorKey-16x16`)**。
2. 若 `8x8` 在 `dh256` 与 `dh512` 上均通过 `L1` 但 `S1 < +3 pp`：记录 `8x8` 宽度饱和阈值 `d_h=256`，推进至更难任务（如 `MiniGrid-UnlockPickup-v0`）。
3. 若 `dh256` 未过 `L1` 而 `dh512` 过 `L1`：确认“复杂度↑要求最小宽度↑”的缩放门槛规律。
