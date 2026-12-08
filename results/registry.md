# Run 登记表

一行一 run，负结果照记（ROADMAP §0）。

公平性注记：梦日程（dream_first/alternate）含额外离线梯度步；E0 比较基准=真实环境交互步数（PRINCIPLES §11 A3）。
辅助指标列：E0=MPC 回报；E1=精度(acc)+门控 α+α-难度相关（maze 墙位准确率 / grid 容差命中率）。
E1 预注册偏离（2026-10-08）：A2 判定任务集 ENV-B+ENV-C → ENV-A+ENV-C（ENV-B 外网不可达）。

**2026-10-08 预注册修订（全量正式跑前锁定，细则 ROADMAP §1.7）**：E0/E2 训练混入 30% 引导局；eval 前锁 torch seed 4242；E0=3日程×3seed(9)，E1=learned/fixed_yang×grid/maze×2seed(8)，E2=6配置×2seed(12)；E0 判定=steps_to_target ≤ 0.6×wake_only 总步数；E2 图搜索=plan_shaped（v1 graph 与 v2 shaped 均未过 p0check，A1 预记实现效力警告）。

| 日期 | 实验 | 日程/配置 | seed | 真实交互步数 | eval 潜态预测 MSE | 辅助指标 | 结论 | 备注 |
|---|---|---|---|---|---|---|---|---|
| 2026-10-08 | E0 | wake_only | 0 | 254 | 0.947154 | 0.1467 | 流水线验证 | smoke/smoke |
| 2026-10-08 | E0 | dream_first | 0 | 254 | 0.899283 | 0.19 | 流水线验证 | smoke/smoke |
| 2026-10-08 | E0 | alternate | 0 | 254 | 0.871319 | 0.19 | 流水线验证 | smoke/smoke |
| 2026-10-08 | E1 | grid/learned+r0 | 0 | 254 | 0.93762 | acc=0.019531 α=0.398375 corr=0.197228 | 流水线验证 | smoke/smoke |
| 2026-10-08 | E1 | grid/fixed_yang+r0 | 0 | 254 | 0.988658 | acc=0.03125 α=1.0 corr=0.0 | 流水线验证 | smoke/smoke |
| 2026-10-08 | E1 | grid/fixed_yin+r0 | 0 | 254 | 0.98642 | acc=0.011719 α=0.0 corr=0.0 | 流水线验证 | smoke/smoke |
| 2026-10-08 | E1 | maze/learned+r0 | 0 | 1432 | 0.714555 | acc=0.506836 α=0.405535 corr=-0.320916 | 流水线验证 | smoke/smoke |
| 2026-10-08 | E1 | maze/fixed_yang+r0 | 0 | 1432 | 0.579881 | acc=0.485352 α=1.0 corr=0.0 | 流水线验证 | smoke/smoke |
| 2026-10-08 | E1 | maze/learned+r2 | 0 | 1432 | 0.67479 | acc=0.503906 α=0.405769 corr=-0.312844 | 流水线验证 | smoke/smoke |
| 2026-10-08 | E2 | grid_long/k0/free | 0 | 1972 | 0.783966 | succ=0.0 ret=-0.6 rand=0.00 | 作废：env 误含 hazard，重跑见 smoke2 |
| 2026-10-08 | E2 | grid_long/k64/graph | 0 | 1972 | 0.971853 | succ=0.0 ret=-0.6 rand=0.00 | 作废：env 误含 hazard，重跑见 smoke2 |
| 2026-10-08 | E2 | grid_long/k64/free | 0 | 1972 | 0.917984 | succ=0.0 ret=-0.76 rand=0.00 | 作废：env 误含 hazard，重跑见 smoke2 |
| 2026-10-08 | E2 | grid_long/k64/free_match | 0 | 1972 | 0.929482 | succ=0.0 ret=-0.685 rand=0.00 | 作废：env 误含 hazard，重跑见 smoke2 |
| 2026-10-08 | E2 | grid_long/k32/graph | 0 | 1972 | 0.915057 | succ=0.0 ret=-0.6 rand=0.00 | 作废：env 误含 hazard，重跑见 smoke2 |
| 2026-10-08 | E2 | grid_long/k128/graph | 0 | 1972 | 0.818912 | succ=0.0 ret=-0.6 rand=0.00 | 作废：env 误含 hazard，重跑见 smoke2 |
| 2026-10-08 | E2 | grid_long/k0/free | 0 | 2400 | 0.772165 | succ=0.0 ret=-0.6 rand=0.00 | 流水线验证 | smoke/smoke2 |
| 2026-10-08 | E2 | grid_long/k64/graph | 0 | 2400 | 0.837141 | succ=0.0 ret=-0.6 rand=0.00 | 流水线验证 | smoke/smoke2 |
| 2026-10-08 | E2 | grid_long/k64/free | 0 | 2400 | 0.887296 | succ=0.1667 ret=-0.4317 rand=0.00 | 流水线验证 | smoke/smoke2 |
| 2026-10-08 | E2 | grid_long/k64/free_match | 0 | 2400 | 0.942391 | succ=0.0 ret=-0.6 rand=0.00 | 流水线验证 | smoke/smoke2 |
| 2026-10-08 | E2 | grid_long/k32/graph | 0 | 2400 | 0.938542 | succ=0.0 ret=-0.6 rand=0.00 | 流水线验证 | smoke/smoke2 |
| 2026-10-08 | E2 | grid_long/k128/graph | 0 | 2400 | 0.857418 | succ=0.0 ret=-0.6 rand=0.00 | 流水线验证 | smoke/smoke2 |
| 2026-10-08 | E0 | wake_only+g0.3 | 0 | 5225 | 0.932016 | -0.202 | 基线（target 来源） | full/formal |
| 2026-10-08 | E0 | dream_first+g0.3 | 0 | 5225 | 0.24583 | -0.5 | ✅ A3 正信号：steps_to_target 0.39/0.39/0.42 ≤ 0.6 | full/formal |
| 2026-10-08 | E0 | alternate+g0.3 | 0 | 5225 | 0.838689 | -0.202 | 方向一致未达阈：0.77/0.79/0.76 | full/formal |
| 2026-10-08 | E0 | wake_only+g0.3 | 1 | 5381 | 0.883469 | -0.5 | 基线（target 来源） | full/formal |
| 2026-10-08 | E0 | dream_first+g0.3 | 1 | 5381 | 0.241631 | -0.26 | ✅ A3 正信号：steps_to_target 0.39/0.39/0.42 ≤ 0.6 | full/formal |
| 2026-10-08 | E0 | alternate+g0.3 | 1 | 5381 | 0.720234 | -0.5 | 方向一致未达阈：0.77/0.79/0.76 | full/formal |
| 2026-10-08 | E0 | wake_only+g0.3 | 2 | 5363 | 0.898631 | -0.61 | 基线（target 来源） | full/formal |
| 2026-10-08 | E0 | dream_first+g0.3 | 2 | 5363 | 0.218092 | -0.708 | ✅ A3 正信号：steps_to_target 0.39/0.39/0.42 ≤ 0.6 | full/formal |
| 2026-10-08 | E0 | alternate+g0.3 | 2 | 5363 | 0.778517 | -0.63 | 方向一致未达阈：0.77/0.79/0.76 | full/formal |
| 2026-10-08 | E1 | grid/learned+r0 | 0 | 6891 | 0.989094 | acc=0.021484 α=0.245359 corr=0.242035 | ❌ A2 未达 +2pp（+0.9pp） | full/formal |
| 2026-10-08 | E1 | grid/fixed_yang+r0 | 0 | 6891 | 1.035356 | acc=0.015625 α=1.0 corr=0.0 | 基线 | full/formal |
| 2026-10-08 | E1 | maze/learned+r0 | 0 | 32000 | 0.811128 | acc=0.507812 α=0.347634 corr=0.027939 | ❌ A2 未达 +2pp（-0.8pp） | full/formal |
| 2026-10-08 | E1 | maze/fixed_yang+r0 | 0 | 32000 | 0.651703 | acc=0.520508 α=1.0 corr=0.0 | 基线 | full/formal |
| 2026-10-08 | E1 | grid/learned+r0 | 1 | 6887 | 0.970816 | acc=0.021484 α=0.286672 corr=-0.025302 | ❌ A2 未达 +2pp（+0.9pp） | full/formal |
| 2026-10-08 | E1 | grid/fixed_yang+r0 | 1 | 6887 | 0.902099 | acc=0.009766 α=1.0 corr=0.0 | 基线 | full/formal |
| 2026-10-08 | E1 | maze/learned+r0 | 1 | 31915 | 0.827122 | acc=0.490723 α=0.322559 corr=-0.27135 | ❌ A2 未达 +2pp（-0.8pp） | full/formal |
| 2026-10-08 | E1 | maze/fixed_yang+r0 | 1 | 31915 | 0.648073 | acc=0.494629 α=1.0 corr=0.0 | 基线 | full/formal |
| 2026-10-08 | E2 | grid_long/k0/free+g0.3 | 0 | 11159 | 0.889495 | succ=0.8125 ret=0.4706 rand=0.00 | 基线 succ=0.406 | full/formal |
| 2026-10-08 | E2 | grid_long/k64/shaped+g0.3 | 0 | 11159 | 0.958394 | succ=0.0 ret=-0.6 rand=0.00 | ❌ A1 负结果：码本在训练中伤及连续模型 → 易层降级 | full/formal |
| 2026-10-08 | E2 | grid_long/k64/free+g0.3 | 0 | 11159 | 0.958394 | succ=0.0 ret=-0.6 rand=0.00 | ❌ A1 负结果：码本在训练中伤及连续模型 → 易层降级 | full/formal |
| 2026-10-08 | E2 | grid_long/k64/free_match+g0.3 | 0 | 11159 | 0.8315 | succ=0.0 ret=-0.6 rand=0.00 | ❌ A1 负结果：码本在训练中伤及连续模型 → 易层降级 | full/formal |
| 2026-10-08 | E2 | grid_long/k32/shaped+g0.3 | 0 | 11159 | 0.896969 | succ=0.0625 ret=-0.5169 rand=0.00 | ❌ A1 负结果：码本在训练中伤及连续模型 → 易层降级 | full/formal |
| 2026-10-08 | E2 | grid_long/k128/shaped+g0.3 | 0 | 11159 | 0.900995 | succ=0.1875 ret=-0.3519 rand=0.00 | ❌ A1 负结果：码本在训练中伤及连续模型 → 易层降级 | full/formal |
| 2026-10-08 | E2 | grid_long/k0/free+g0.3 | 1 | 11270 | 0.781501 | succ=0.0 ret=-0.6 rand=0.06 | 基线 succ=0.406 | full/formal |
| 2026-10-08 | E2 | grid_long/k64/shaped+g0.3 | 1 | 11270 | 0.922392 | succ=0.0 ret=-0.6 rand=0.06 | ❌ A1 负结果：码本在训练中伤及连续模型 → 易层降级 | full/formal |
| 2026-10-08 | E2 | grid_long/k64/free+g0.3 | 1 | 11270 | 0.903094 | succ=0.0 ret=-0.6 rand=0.06 | ❌ A1 负结果：码本在训练中伤及连续模型 → 易层降级 | full/formal |
| 2026-10-08 | E2 | grid_long/k64/free_match+g0.3 | 1 | 11270 | 0.847496 | succ=0.0 ret=-0.6 rand=0.06 | ❌ A1 负结果：码本在训练中伤及连续模型 → 易层降级 | full/formal |
| 2026-10-08 | E2 | grid_long/k32/shaped+g0.3 | 1 | 11270 | 0.87705 | succ=0.0 ret=-0.6 rand=0.06 | ❌ A1 负结果：码本在训练中伤及连续模型 → 易层降级 | full/formal |
| 2026-10-08 | E2 | grid_long/k128/shaped+g0.3 | 1 | 11270 | 0.894089 | succ=0.0 ret=-0.6 rand=0.06 | ❌ A1 负结果：码本在训练中伤及连续模型 → 易层降级 | full/formal |
| 2026-10-08 | E3 | dream_full | 0 | 850 | 0.7600 | ret12=1.2166 rob=0.98 | 待判定 | smoke/smoke |
| 2026-10-08 | E3 | dream_full | 0 | 1844 | 0.2896 | ret12=1.5829 rob=1.00 | ✅ A4 基准：保持率 +1.57（vs none +1.34，差 23.1pp ≥10pp） | full/formal |
| 2026-10-08 | E3 | dream_none | 0 | 1844 | 0.5569 | ret12=1.3598 rob=0.97 | 无梦基线（正迁移存在，梦在其上加 23pp） | full/formal |
| 2026-10-08 | E3 | dream_no_imagination | 0 | 1844 | 0.3158 | ret12=1.5637 rob=0.92 | 想象对保持率无独立贡献（其增益在 E0 样本效率） | full/formal |
| 2026-10-08 | E3 | dream_no_consolidation | 0 | 1844 | 0.3512 | ret12=1.5298 rob=0.97 | ✅ consolidation 有独立贡献（关掉降 ≥5pp） | full/formal |
| 2026-10-08 | E3 | dream_no_reverse_learning | 0 | 1844 | 0.3465 | ret12=1.5395 rob=0.97 | ✅ reverse_learning 有独立贡献（关掉降 ≥5pp） | full/formal |
| 2026-10-08 | E3 | dream_no_rehearsal | 0 | 1844 | 0.3468 | ret12=1.5351 rob=0.97 | ✅ rehearsal 有独立贡献（关掉降 ≥5pp） | full/formal |
| 2026-10-08 | E3 | dream_full | 1 | 1827 | 0.3353 | ret12=1.556 rob=1.01 | ✅ A4 基准：保持率 +1.57（vs none +1.34，差 23.1pp ≥10pp） | full/formal |
| 2026-10-08 | E3 | dream_none | 1 | 1827 | 0.6140 | ret12=1.3172 rob=1.00 | 无梦基线（正迁移存在，梦在其上加 23pp） | full/formal |
| 2026-10-08 | E3 | dream_no_imagination | 1 | 1827 | 0.3576 | ret12=1.5404 rob=0.98 | 想象对保持率无独立贡献（其增益在 E0 样本效率） | full/formal |
| 2026-10-08 | E3 | dream_no_consolidation | 1 | 1827 | 0.4065 | ret12=1.4869 rob=0.97 | ✅ consolidation 有独立贡献（关掉降 ≥5pp） | full/formal |
| 2026-10-08 | E3 | dream_no_reverse_learning | 1 | 1827 | 0.4170 | ret12=1.4788 rob=0.97 | ✅ reverse_learning 有独立贡献（关掉降 ≥5pp） | full/formal |
| 2026-10-08 | E3 | dream_no_rehearsal | 1 | 1827 | 0.3998 | ret12=1.4974 rob=0.97 | ✅ rehearsal 有独立贡献（关掉降 ≥5pp） | full/formal |
| 2026-10-08 | E3b | read_dream_read | 0 | - | 0.040328 | cal=0.034466 sel=0.00166 | v1 空转：imagine 目标内容不敏感，伪观测盲区偏置无效果 | full/smoke |
| 2026-10-08 | E3b | read_dream_read | 0 | - | 0.040328 | cal=0.034466 sel=0.00166 | v1 空转：imagine 目标内容不敏感，伪观测盲区偏置无效果 | full/formal |
| 2026-10-08 | E3b | read_dream_read | 1 | - | 0.015386 | cal=0.048058 sel=0.004539 | v1 空转：imagine 目标内容不敏感，伪观测盲区偏置无效果 | full/formal |
| 2026-10-08 | E3b | read_dream_random | 0 | - | 0.040327 | cal=0.034466 sel=0.001661 | v1 空转：imagine 目标内容不敏感，伪观测盲区偏置无效果 | full/formal |
| 2026-10-08 | E3b | read_dream_random | 1 | - | 0.015387 | cal=0.048058 sel=0.00454 | v1 空转：imagine 目标内容不敏感，伪观测盲区偏置无效果 | full/formal |
| 2026-10-08 | E3b | read_dream_none | 0 | - | 0.074125 | cal=0.037767 sel=0.010347 | v1 空转：imagine 目标内容不敏感，伪观测盲区偏置无效果 | full/formal |
| 2026-10-08 | E3b | read_dream_none | 1 | - | 0.031219 | cal=0.048058 sel=0.005107 | v1 空转：imagine 目标内容不敏感，伪观测盲区偏置无效果 | full/formal |
| 2026-10-08 | E3b | read_dream_read | 0 | - | 0.040857 | cal=0.034466 sel=0.002798 | ❌ A5 未达阈：v2 机制生效但 cal_err 相对 random 降幅 0%（<20%） | full/formal2 |
| 2026-10-08 | E3b | read_dream_read | 1 | - | 0.015319 | cal=0.048058 sel=0.006267 | ❌ A5 未达阈：v2 机制生效但 cal_err 相对 random 降幅 0%（<20%） | full/formal2 |
| 2026-10-08 | E3b | read_dream_random | 0 | - | 0.040327 | cal=0.034466 sel=0.001661 | 对照（均匀回放） | full/formal2 |
| 2026-10-08 | E3b | read_dream_random | 1 | - | 0.015387 | cal=0.048058 sel=0.00454 | 对照（均匀回放） | full/formal2 |
| 2026-10-08 | E3b | read_dream_none | 0 | - | 0.074125 | cal=0.037767 sel=0.010347 | 无梦参考：var_head 校准即达 95–97%（无余量可补） | full/formal2 |
| 2026-10-08 | E3b | read_dream_none | 1 | - | 0.031219 | cal=0.048058 sel=0.005107 | 无梦参考：var_head 校准即达 95–97%（无余量可补） | full/formal2 |
| 2026-10-08 | E0 | dream_first+g0.3 | 7 | 280 | 0.882604 | -1.0333 | 流水线验证 | smoke/infratest |
| 2026-10-08 | E0 | dream_first+g0.3 | 7 | 280 | -1 | -1 | 流水线验证 | smoke/infratest |
| 2026-10-08 | E0 | wake_only+g0.3 | 0 | 5225 | 0.939097 | -0.638 | 流水线验证 | full/bench |
| 2026-10-08 | E0 | wake_only+g0.3 | 0 | 5225 | 0.9995 | -0.338 | 流水线验证 | full/bench |
| 2026-10-09 | E0 | wake_only+g0.3 | 0 | 5225 | 0.923355 | -0.236 | R1 ❌ 比值 0.84/0.79 | full·cuda/r1-dh64 |
| 2026-10-09 | E0 | wake_only+g0.3 | 1 | 5381 | 0.892143 | 0.358 | R1 ❌ 比值 0.84/0.79 | full·cuda/r1-dh64 |
| 2026-10-09 | E0 | dream_first+g0.3 | 0 | 5225 | 0.290452 | -0.5 | R1 ❌ 比值 0.84/0.79 | full·cuda/r1-dh64 |
| 2026-10-09 | E0 | dream_first+g0.3 | 1 | 5381 | 0.311721 | -0.27 | R1 ❌ 比值 0.84/0.79 | full·cuda/r1-dh64 |
| 2026-10-09 | E0 | alternate+g0.3 | 0 | 5225 | 0.849588 | -0.688 | R1 ❌ 比值 0.84/0.79 | full·cuda/r1-dh64 |
| 2026-10-09 | E0 | alternate+g0.3 | 1 | 5381 | 0.779755 | -0.308 | R1 ❌ 比值 0.84/0.79 | full·cuda/r1-dh64 |
| 2026-10-09 | E0 | wake_only+g0.3 | 0 | 5225 | 0.981218 | -0.5 | R1 ❌ 比值 0.84/0.68 | full·cuda/r1-dh256 |
| 2026-10-09 | E0 | wake_only+g0.3 | 1 | 5381 | 0.987766 | -0.346 | R1 ❌ 比值 0.84/0.68 | full·cuda/r1-dh256 |
| 2026-10-09 | E0 | dream_first+g0.3 | 0 | 5225 | 0.965057 | -0.21 | R1 ❌ 比值 0.84/0.68 | full·cuda/r1-dh256 |
| 2026-10-09 | E0 | dream_first+g0.3 | 1 | 5381 | 0.973607 | 0.076 | R1 ❌ 比值 0.84/0.68 | full·cuda/r1-dh256 |
| 2026-10-09 | E0 | alternate+g0.3 | 0 | 5225 | 0.954778 | -0.5 | R1 ❌ 比值 0.84/0.68 | full·cuda/r1-dh256 |
| 2026-10-09 | E0 | alternate+g0.3 | 1 | 5381 | 0.96086 | 0.234 | R1 ❌ 比值 0.84/0.68 | full·cuda/r1-dh256 |
| 2026-10-09 | E0 | wake_only+g0.3 | 0 | 5225 | 1.001823 | -0.5 | R1 ❌ 比值 0.84/0.53 | full·cuda/r1-dh1024 |
| 2026-10-09 | E0 | wake_only+g0.3 | 1 | 5381 | 1.015225 | -0.228 | R1 ❌ 比值 0.84/0.53 | full·cuda/r1-dh1024 |
| 2026-10-09 | E0 | dream_first+g0.3 | 0 | 5225 | 0.993221 | -0.212 | R1 ❌ 比值 0.84/0.53 | full·cuda/r1-dh1024 |
| 2026-10-09 | E0 | dream_first+g0.3 | 1 | 5381 | 0.996155 | -0.368 | R1 ❌ 比值 0.84/0.53 | full·cuda/r1-dh1024 |
| 2026-10-09 | E0 | alternate+g0.3 | 0 | 5225 | 0.98764 | -0.216 | R1 ❌ 比值 0.84/0.53 | full·cuda/r1-dh1024 |
| 2026-10-09 | E0 | alternate+g0.3 | 1 | 5381 | 0.998236 | -0.88 | R1 ❌ 比值 0.84/0.53 | full·cuda/r1-dh1024 |
| 2026-10-09 | E0 | dream_first+g0.3 | 0 | 5225 | 0.290452 | -0.5 | R1b ✅ 0.41/0.39 复现（同剂量确定性验证） | full/r1b-dh64 |
| 2026-10-09 | E0 | dream_first+g0.3 | 1 | 5381 | 0.311721 | -0.27 | R1b ✅ 0.41/0.39 复现（同剂量确定性验证） | full/r1b-dh64 |
| 2026-10-09 | E0 | dream_first+g0.3 | 0 | 5225 | 0.959861 | -0.44 | R1b ❌ 0.88/0.79 剂量×4 无改善 | full/r1b-dh256 |
| 2026-10-09 | E0 | dream_first+g0.3 | 1 | 5381 | 0.968525 | -0.088 | R1b ❌ 0.88/0.79 剂量×4 无改善 | full/r1b-dh256 |
| 2026-10-09 | E0 | dream_first+g0.3 | 0 | 5225 | 1.00992 | -0.62 | R1b ❌ 剂量×16 全程未达标（更差） | full/r1b-dh1024 |
| 2026-10-09 | E0 | dream_first+g0.3 | 1 | 5381 | 1.029312 | 0.174 | R1b ❌ 剂量×16 全程未达标（更差） | full/r1b-dh1024 |

登记说明（2026-10-11 起）：本表登记新增实验；(a)/(b) 之前的 R5-cal 全链（v1 30cyc 15 份、
v2.2 阶梯、排除链五大假设）以 ITER7-WORLD-FIRST.md §2.1–2.4 表格 + experiments/r5_world_calibration/
全量 json（40 份）为准，不逐行补登。日期=run 的 UTC 日。

| 2026-10-11 | R5-cal(a) | k0/dh1024/linear 60cyc | 0 | ~2.5K | 1.02962 | 三 cell 对照参照 | ❌ (a) 线：cell 变体全灭（最佳改善 1.2%） | full·cuda/celltest s0 |
| 2026-10-11 | R5-cal(a) | k0/dh1024/gated 60cyc | 0 | ~2.9K | 1.08062 | — | ❌ (a) 对照（更差 +5%） | full·cuda/celltest s0 |
| 2026-10-11 | R5-cal(a) | k0/dh1024/twolayer 60cyc | 0 | ~1.9K | 1.01732 | — | ❌ (a) 对照（+1.2% 远未治愈） | full·cuda/celltest s0 |
| 2026-10-11 | R5-cal(b) | k0/dh1024/none 120cyc | 0 | ~2.5K | 1.02962 | α→0.016 门坍缩；hN→1.00 冻结 | ❌ (b) 参照（与 (a) 逐位一致，确定性 ✓） | full·cuda/b-line s0 |
| 2026-10-11 | R5-cal(b) | k0/dh1024/ln_post 120cyc | 0 | 14.8K | 0.16566 | α 谷→0.999；hN 1.00→0.65 | ✅ 治愈（≤0.30；间隙闭合 96%） | full·cuda/b-line s0 |
| 2026-10-11 | R5-cal(b) | k0/dh1024/rms_post 120cyc | 0 | 14.8K | 0.19745 | α≈0.2–0.8；阴步幅 0.008→0.56 | ✅ 治愈（≤0.30） | full·cuda/b-line s0 |
| 2026-10-11 | R5-cal(b) | k0/dh1024/ln_pre 120cyc | 0 | ~2.0K | 1.03551 | α→0.016（同 none 坍缩） | ❌ 无效→病根在写侧非 cell 输入 | full·cuda/b-line s0 |
| 2026-10-11 | R5-cal(b) | k0/dh256/ln_post 120cyc | 0 | 14.8K | 0.11465 | — | ✅ ladder 悬崖压平（none 0.957→0.115） | full·cuda/b-ladder s0 |
| 2026-10-11 | R5-cal(b) | k0/dh64/ln_post 120cyc | 0 | 14.8K | 0.17508 | — | ◐ 健康档轻损（none 0.134→0.175 同量级） | full·cuda/b-ladder s0 |
| 2026-10-11 | R5-cal(b) | k0/dh256/rms_post 120cyc | 0 | 14.8K | 0.13315 | — | ✅ 交叉验证 ≈64 档 | full·cuda/b-ladder s0 |
| 2026-10-11 | R5-cal(b) | k0/dh1024/ln_post seed1 | 1 | 15.0K | 0.17040 | — | ✅ 复现稳健（s0 0.16566，轨迹逐段重合） | full·cuda/b-rep |
| 2026-10-11 | R5-cal(b) | k0/dh1024/rms_post seed1 | 1 | 15.0K | 0.37153 | s1 掉回坍缩陷阱（α 谷 0.004 ~70cyc）晚期自救 | ◐ 种子敏感（s0 0.19745）——主解=ln_post | full·cuda/b-rep |

登记说明（2026-10-12 夜三/P2/P4/P3）：长训 run 的逐 cycle 记录以
experiments/night3_long/*.jsonl 为权威（每行含 mse/α/hN/阴阳步幅/sat），
下表只登终值与判定。**量纲警告：长训收敛后编码器目标尺度跨 run 差 11×，
原始 MSE 跨配置不可直比；判定以解码 R²（obs 空间）为主标尺。**

| 2026-10-12 | E-长训 | k4/dh1024/ln_post 9000cyc | 0 | 12.18M | 0.01680 | α→1.0 hN 0.17 sat 0.86 | 富世界海量余量：120cyc"平台"0.138 的 8× 下方 | full·cuda/night3-E |
| 2026-10-12 | P2 | k0/dh64 9000cyc | 0 | 12.2M | 0.07642 | dec R² 84.1%（拷贝参照 89.6%） | 简单世界：64 弱于 256 | full·cuda/p2 |
| 2026-10-12 | P2 | k0/dh256 9000cyc | 0 | 12.2M | 0.02457 | dec R² 89.0% | 简单世界 256 稳 | full·cuda/p2 |
| 2026-10-12 | P2 | k0/dh1024 9000cyc | 0 | 1.11M | 0.41502 | c500 曾 0.118；hN 0.30→0.64 | ❌ 系统性近期化漂移（s1 复现 0.373 同带）→ only_last=8 协议 | full·cuda/p2 |
| 2026-10-12 | P2 | k2/dh256 9000cyc | 0 | 7.5M | 0.00947 | — | 全矩阵最低 MSE | full·cuda/p2 |
| 2026-10-12 | P2 | k2/dh1024 9000cyc | 0 | 12.2M | 0.01605 | — | 与 256 同水平 | full·cuda/p2 |
| 2026-10-12 | P2 | k4/dh64 9000cyc | 0 | 12.2M | 0.02084 | — | 富世界 64 亦可用 | full·cuda/p2 |
| 2026-10-12 | P2 | k4/dh256 9000cyc | 0 | 12.18M | 0.01196 | **dec R² 92.6%**（拷贝 29.8%） | 主档；s1 复现 1.01× | full·cuda/p2 |
| 2026-10-12 | P2 | k4/dh1024 9000cyc | 0 | 12.18M | 0.01680 | dec R² 93.2% | 与 256 同水平（s1 0.73×） | full·cuda/night3-E |
| 2026-10-12 | P2 | k4/dh2048 9000cyc | 0 | 12.18M | 0.02187 | dec R² 90.2%；c100 0.40→c500 0.0094 | 2048=慢启动非陷阱；略逊 256/1024 | full·cuda/p2 |
| 2026-10-12 | P4 | 桥 k4/256 c120/c1000/c4000 | 0 | 0.15M/1.25M/5.0M | 0.087/0.019/0.011 | R² −48/64/57%；dec R² 51/87/92.7% | 解码保真 1000cyc 冲 87%、4000 饱和 93% | full·cuda/p4 |
| 2026-10-12 | P4 | 桥 k4/1024 c120 | 0 | 0.15M | 0.04990 | R² −104%；dec 60% | 120cyc=未站上目标流形 | full·cuda/p4 |
| 2026-10-12 | P4 | 桥 k0/256 c120 | 0 | 0.15M | 0.08032 | R² −140%；dec 44% | 同上（k0 拷贝参照即 89.6%，k0 桥意义有限） | full·cuda/p4 |
| 2026-10-12 | P3 | k4/dh256 s1 9000cyc | 1 | 12.18M | 0.01208 | — | ✅ 1.01× 复现 | full·cuda/p3 |
| 2026-10-12 | P3 | k4/dh1024 s1 9000cyc | 1 | 12.18M | 0.01222 | — | ✅ 0.73×（s0 尾段轻漂） | full·cuda/p3 |
| 2026-10-12 | P3 | k0/dh1024 s1 9000cyc | 1 | 1.11M | 0.37343 | 两种子同落 0.37–0.42 | 漂移系统性确认（协议问题非噪声） | full·cuda/p3 |
| 2026-10-12 | P3 | k2/dh256 s1 9000cyc | 1 | 7.48M | 0.02561 | — | ◐ 2.70× 种子敏感 | full·cuda/p3 |

登记说明（2026-10-13 P0）：iter8 仪器修复轮。A3 重做判定表见 ITER8-PLAN §6；
下表只登 wake 终值与梦比（门 ≤0.6）。

| 2026-10-13 | P0-A | k0/dh1024/mixed 9000cyc | 0 | 1.11M | 0.01055 | hN 0.136 无漂 | ✅ 混合回放治愈近期化漂移（门 ≤0.20 的 19× 下方；recent 协议 0.415） | full·cuda/p0a |
| 2026-10-13 | P0-B | dh64 wake/dream/alt ×2seed | 0,1 | 316K | 0.051/0.043 | 梦 0.58✅/0.69❌ alt 0.56✅/0.62❌ | ◐ 边界 regime（种子分裂，按 E0 惯例不判定） | full·cuda/a3redo |
| 2026-10-13 | P0-B | dh256 wake/dream/alt ×2seed | 0,1 | 316K | 0.018/0.019 | 梦 未达标/0.74❌ | ❌ 梦增益未恢复 | full·cuda/a3redo |
| 2026-10-13 | P0-B | dh1024 wake/dream/alt ×2seed | 0,1 | 316K | 0.018/0.016 | 梦 0.77❌/0.98❌ alt 均未达标 | ❌ 梦增益未恢复——**容量受限衰减在健康模型+收敛协议下重新成立** | full·cuda/a3redo |
| 2026-10-13 | P0-C | ENV-E/P0 pilot s0/s1 | 0,1 | 6.3M | τ50=120/312 | m1@switch≈收敛；ρ0 保持 −0.006/−0.012 | slip-only 预测层太温和→原 48-run 矩阵否决；ENV-E v2=hazard 布局+策略层 | full·cuda/env-e-p0 |
| 2026-10-13 | P0-D | pilot v1 MPC 回报 s0/s1 | 0,1 | - | m0@flip 0.07/0.11 | 翻转后 m0/m1 躺平 −0.5 | ❌ 仪器无效：MPC 从未形成稳健奔目标行为（行为层读数不适用 v0） | full·cuda/env-e-p0d |
| 2026-10-13 | P0-D | pilot v2 全转移 MAE s0/s1 | 0,1 | - | e1@flip 0.037/0.043 | e1_end 0.037/0.043（纹丝不动） | ❌ 仪器无效：终局 ±1 仅占 0.8%，信号被步进背景稀释（Δ0.008<噪声） | full·cuda/env-e-p0d |
| 2026-10-13 | P0-D | pilot v3 终局条件化 s0/s1 | 0,1 | - | acc1@flip 0.29/0.52 | 训练 regime 终局符号准确率仅 0.55–0.59 | ◐ 仪器成功但暴露上游瓶颈：±1 太稀疏，A/B 语义学不扎实——ENV-E 矩阵后延至垫高基础现象 | full·cuda/env-e-p0d |
| 2026-10-13 | K56 | k5 dh64/256/1024 9000cyc mixed | 0 | 13.6M×3 | dec R² 79.1/94.6/95.2% | rank90=9@1024 | ❌ 门未过（256→1024 +0.6pp）但 64→256 梯度 +15pp（深结构压小身体） | full·cuda/k56 |
| 2026-10-13 | K56 | k6 dh64/256/1024 9000cyc mixed | 0 | 13.6M×3 | dec R² 71.8/86.7/**90.1%** | 梯度单调放大 | ❌ 门未过（+3.4pp=三档最大残差）——对抗深度持续购买宽度价值，k7 候选；身体冻结维持 | full·cuda/k56 |
| 2026-10-14 | K7 | k7 dh64/256/1024 9000cyc mixed | 0 | 10.1M×3 | dec R² 45.7/84.3/87.4% | dh64 rank90=2 崩 | ❌ 门未过（+3.1pp）——四世界趋势饱和，ENV-D 宽度天花板判定；转 ENV-E | full·cuda/k7 |
| 2026-10-14 | P0-D4 | 垫高双引导 s0/s1（fracA 0.3/fracB 0.15） | 0,1 | - | acc0@flip 0.542/0.506 | 平衡曝露无效（vs 失衡 0.554） | ❌ 不可建分支生效——ENV-E 线降级存档；器官触发门阻断 | full·cuda/p0d4 |
| 2026-10-14 | ITER9 term-scale | 容量阶梯+λ_rew 五臂×2seed×2400cyc（+T64 升级臂 4800） | 0,1 | - | acc_end T64 .860/.849→升级 .925；W64 .957/.886；T256 .865/.892；W256 .866/.849；T1024 .877/.924 | 过门周期≈2123→1113(W64)/1008(T256)/1155(W256)/390(T1024)；锚点双 seed 逐位复刻 D4；H3 无偏置 | ✅ 预算假说确认——P0-D4"不可建"=600cyc/16K 读数天花板（同协议 d_h1024 @600 过门）；容量 5.4×/加权 2×@16K 两旋钮不叠加 | full·cuda/term_scale |
| 2026-10-15 | ITER10 dream-sem | dream-first×{64,256,1024}×s0/s1（+64 档 s2 扩展对） | 0,1,2 | - | 过门周期 dream/wake：64=1385-1540/1850-2395；256=860-955/930-1085；1024=380-515/365-415 | r(64)=0.71◐（三seed方向一致）；r(256)=0.91、r(1024)=1.16；梦稳压（64 跨155 vs 545） | ◐ H-A 部分成立——容量受限档加速方向成立（~1.4×、未达 E0 0.60 阈）、高容量档零效应；调度×容量交互存在、幅度弱；staging 门=候选排①后 | full·cuda/dream-sem |
| 2026-10-15 | ITER11 recovery | 单翻转恢复 {wake,dream}×s0/s1（PRE 2400 建立→翻转→POST 2400） | 0,1 | - | acc1_end 0.954/0.961/0.960/0.944；τ50 25/70/25/55；τ90 190/110/90/215 | 翻转点 acc1≈0.05-0.16（反号如预期）；PRE 段 481/481×4 与归档逐位锚定；保持面全 0.04-0.06 | ◐→实质无差异：**恢复快一个数量级（τ50 25-70 vs 建立 1400-2400）且对调度不敏感——梦=出生优惠非再读优惠**；r_τ50=0.89；Stage 2 λ 阶梯解锁（dwell{750,150,50}） | full·cuda/env-e-v3 |
| 2026-10-16 | ITER12a | λ 阶梯首矩阵（dwell 步制——单位错误版，12 run） | 0,1 | - | 全臂 acc_sw 0.49-0.59（chance）、无梯度 | 开关计数 585/2850/8451 → 校准 176-183 步/周期；PRE 锚定 12/12 满分 | ❌ 协议实现错误（dwell 单位=步 vs τ 单位=周期，差 ~180×）——矩阵作废留档；副产品=平凡域下限对照（dwell≪τ → chance 且 15× 范围平坦） | full·cuda/env-e-v3 |
| 2026-10-16 | ITER12-fix | λ 阶梯修正矩阵 {wake,dream}×dwell{750,150,50}周期×s0/s1（λ={7.41e-6,3.70e-5,1.11e-4}） | 0,1 | - | acc_sw_end：wake .924/.944/.947/.715/.657/.701；dream .950/.958/.938/.551/.736/.662 | 退化曲线 d50−d750=−0.267/−0.244（双seed一致）；Δ_sw=+0.020/−0.087◐/0.020；PRE 锚 12/12 逐位；开关计数 {4,4}/{13,18}/{43,52} | ✅ 退化曲线实存（维护度随切换单调退化=以τ为时间常数的遗忘器）；❌ 切换维护无稳定调度效应——梦的适用域=出生期；**ENV-E 线收束（已测量、梦无关）** | full·cuda/env-e-v3 |
| 2026-10-16 | ITER13 R4 | 潜态 vs 同参数量 AR 基线（锁步双训；k4 主判 ×2seed + rho0 一致性行） | 0,1 | - | decR² som 73.8/68.8/73.5 vs ar 98.2/97.9/98.7 | 拷贝参照 k4 29.7/16.4（som 高 2-4×=真预测）；rho0 拷贝 91.1（som 低于拷贝=如实） | ❌ 诚实负结果：一步解码 AR 优势 ~25pp（Δ≤−5pp 双 seed）；注=读数天然偏向 AR（其直接目标）而 som 的 obs_head 为低权辅助；后续=多步开环 rollout 另立预登记 | full·cuda/r4 |
| 2026-10-17 | ITER13 R2 | 校准余量重审 k5+σ_n{0,0.2}（d64×2seed×2档+d256×1，2400cyc） | 0,1 | - | cov95：σ0 .90/.38（seed分裂）；σ0.2 .61/.19（双seed<90%）；d256 σ0.2 .85 | 终局步覆盖 d64 全 0.0/d256 0.2=终局覆盖洞；σ̂ 低分箱欠覆盖（.007-.25）高分箱近校准 | ✅ 校准余量实存（噪声档双seed 过门）——A5"无余量"前提推翻；容量部分救校准；**读梦 v2 三臂复测解锁（另立预登记）** | full·cuda/cal |
| 2026-10-17 | ITER13 R3 | 遗忘构造镜像冲突：Stage A wake×2seed + Stage B dream/replay_old×2seed | 0,1 | - | retention_decode：wake 1.42/1.66；dream 1.71/1.80；replay_old 0.91/1.07 | acc_old 全臂↑（遗忘=表示层非语义层）；Stage A 门过（双seed>1.05） | ✅ 遗忘可构造（推翻迭代#6 于该设置）；**梦不护旧（负）vs 回放护旧（正）**——护旧=回放载荷，"梦的适用域=出生期"第三次互证 | full·cuda/forget |
| 2026-10-19 | ITER14 R4b | 多步开环 rollout（k4 锁步双训，k∈{1..16}） | 0,1 | - | Δ_r2 k16=−51.1/−82.2pp；R²ar k16=60.1/89.0 vs som 9.1/6.8 | 复合比 som 4.4-4.9× vs ar 5.8-6.8×（som 复合更慢=残迹）；双模型均胜帧拷贝 | ❌ 诚实双负：一步+开环 AR 全胜——外基线问题本尺度全面关闭；残迹=O(1) 状态复合率更低（描述性） | full·cuda/openloop |
| 2026-10-19 | ITER14 读梦v2 | 三臂 A/B/C ×2seed（k5+σ0.2） | 0,1 | - | cov95 B=0.941/0.170；G1(B−A)=+0.33/−0.02 seed 分裂 | **B≡C 位级相同**（episode_weight 不受 blind 门控=仪器缺陷，G2 虚设）；终局覆盖洞全臂 0.0 维持 | ◐→❌ 不可判按负登记：仪器缺陷+seed 分裂；探索性残迹=回放量本身可修校准（s0 +0.33）；**读梦线关闭，A5=噪声下有余量、读梦不修** | full·cuda/readdream |
| 2026-11-02 | ITER15 海马体 | 持续流三臂 W/WR/WS ×3seed（ρ0/ρ1 块交替，块间清缓冲；WS=当日全开关梦巩固后清缓冲；WR=全历史真实回放） | 0,1,2 | - | 保持分数 R=(MSE_W_end−MSE_arm_end)/MSE_W_end：R_WR=+.007/−.063/+.084；R_WS=+.016/−.022/+.062 | **Floor 前置门触发：W 臂 C4 末 MSE 全 seed 低于其 C1 末（.056<.102 等）=纯醒臂无遗忘**（slip 交替对观测动力学非分布偏移）；R 全在 ±.08 噪声带 | ◐ 不可判按仪器无效登记（G1/G2 判决不启用）；修正=ITER15b 镜像冲突交替（R3 已证机制）预登记于收割前；成本 <$0.5/9runs | full·cuda/hippocampus |
| 2026-11-02 | ITER15b 海马体v2 | 镜像冲突流三臂 W/WR/WS ×3seed s0-2（正常/镜像块交替，WS=当日梦巩固后清缓冲） | 0,1,2 | - | MSE floor 门触发（W 末< C1 末 3/3）→ 形式不可判；探索性 R²：W 崩塌 0.85→0.32 等，WR ΔR²=+.45/+.82/+.52，WS ΔR²=+.08/−.00/−.24 | 镜像冲突真实诱导遗忘（R² 崩塌实证）；MSE 对坍缩型失稳不敏感（跌不升反降）=主判指标与现象错配 | ◐ 形式不可判（floor 门）+探索信号→驱动 15c 确证 run（预登记先于启动）；仪器教训=指标须与现象同类 | full·cuda/hippocampus |
| 2026-11-02 | ITER15c 海马体v3 | 确证 run：同 15b 配方，新 seeds 3/4/5，R² 主判（门限跑前锁定） | 3,4,5 | - | **Floor 3/3**（W R² C3→C4 跌 0.87/0.83/0.71）；**G1=0/3，G2=0/3，Kill=3/3**（ΔR² WS=−.18/−.13/+.02 vs WR=+.58/+.64/+.65） | 真实回放强保护复现 R3；梦巩固零保护贯穿三 seed | ❌ **确认负结果：海马体/教练主张关闭**——"梦不护旧"第四次独立收敛（R3/ITER12/读梦/本次流式）；P2 梦巩固子项关闭，纯想象变体未测留档 | full·cuda/hippocampus |
| 2026-12-03 | ITER16 openloop-ss | P1 闭环计划采样（k4/dh64，base vs rollout_ss `p_self 0→1` vs AR，2400cyc，L4 Spot） | 0,1,2 | - | **主判 k16 ΔR²=+42.14/+41.17/+28.68pp**（均 +37.33pp，3/3 过 +5pp 门）；复合比 **1.25/1.80/1.22×**（vs base 4.33/6.90/3.92×、AR 4.61/7.60/8.11×） | **次判 k1 ΔR²=−21.50/−24.67/−24.11pp**（3/3 越 −2pp 门）；`p_self=1.0` 后半程丢掉单步锚定 | ◐ **部分通过（主门 3/3 过、次门 3/3 失）**：闭环 rollout 训练显著压低复合率至 1.42× 并拉升 k16 +37pp，但牺牲 k1；指向 `ITER16b`（混合损失 `L_tf+L_rollout` 或 `p_self≤0.5`） | full·cuda/openloop |
| 2026-12-03 | ITER16b openloop-dual | P1 双损失对照（`0.5*L_tf+0.5*L_rollout` vs base vs AR，k4/dh64，2400cyc，us-central1-b L4 Spot） | 0,1,2 | - | **主判 k16 ΔR²=+44.28/−3.33/+11.37pp**（均 +17.44pp，2/3 过 +5pp 门）；复合比 **1.12/2.45/1.61×**（均 1.73×） | **次判 k1 ΔR²=−24.43/−31.71/−23.71pp**（3/3 越 −2pp 门）；50% `L_tf` 仍未保住 k1 精度 | ❌ **Kill 触发（次门 3/3 失 → P1 `d_h=64` 开环线关闭）**：`k=1` vs `k=16` Pareto 权衡实证，且仍低于 AR（82.14%）；转向 **P2（`ITER17` slot/压缩记忆器官）** | full·cuda/openloop |
| 2026-12-06 | ITER17 grid-cue-slot | P2 `SlotMemory(K=16,d_m=32)` vs 参数匹配基线（`d_h=92`，`Δ=+0.3%`），4×4 网格多线索延迟召回（D∈{2..64}，us-west4-c L4 Spot） | 0,1,2 | - | **Floor 3/3**（base D=64 准确率 0.362/0.334/0.350 ≤0.45）；**G1=0/3**（`ratio_64=1.15/1.22/1.13×`，`Δacc_64=+5.37/+7.37/+4.69pp`）；**G2=3/3**（`Δacc_2=−0.54/+1.42/+1.17pp`） | 写门学会了线索选择性（`gate_cue` 0.41 vs `gate_rest` 0.12），但 D=2 即受限于 ~0.42 绑定天花板；**Kill 触发 2/3**（s0 `ratio<1.2`，s2 `ratio<1.2 ∧ Δ<+5pp`） | ❌ **Kill 触发（P2 记忆器官线关闭）**：位置软寻址槽位在同参数量下未达 2× 长延迟召回增益；转向 **P3（`ITER18` 网格外符号世界）** | full·cuda/memory |
| 2026-12-07 | ITER18 minigrid-doorkey | P3 网格外符号世界 `MiniGrid-DoorKey-6x6-v0`（`d_obs=147`, `d_h=64`, `hidden=64`, `600cyc`, `wake_only` vs `dream_first` 200 批，us-west4-c L4 Spot） | 0,1,2 | - | **Stage 1 (`L1`) 0/3**：`r2_wake_end=0.113/0.001/0.027`（均 `<0.50` 且低于 `r2_copy=0.208/0.339/0.238`）；`learn_margin=−0.095/−0.337/−0.211` | `dream_first` 终值均 `+0.085`（`s1` 0.351、`s2` 0.107 vs `s0` −0.063），但全军未过 `L1` 可学性门 | ❌ **Kill 触发（Stage 1 `L1` 0/3 → P3 MiniGrid 线关闭）**：`d_h=64/600cyc` 在部分可观测自我中心符号世界学不会（低于帧拷贝），记录 world-family 边界，不升 P4/P5 | full·cuda/minigrid |
| 2026-12-07 | ITER18b minigrid-doorkey-dh256 | P3 网格外符号世界 `MiniGrid-DoorKey-6x6-v0` 容量扩容（`d_h=256`, `hidden=128`, `1800cyc`, `eval_every=60`, `wake_only` vs `dream_first` 200 批，us-west4-c L4 Spot） | 0,1,2 | - | **L1=3/3**：`r2_wake_end=0.6016/0.6635/0.5104`（vs `copy=0.2079/0.3386/0.2375`），`learn_margin=+0.3937/+0.3249/+0.2729`；**G1=3/3**：`eff=1.3333/1.4545/1.2222×`（`cyc_wake=720/960/660` vs `cyc_dream=540/660/540`） | **G2=3/3**：`r2_dream_end=0.6162/0.6954/0.5941`，`delta_end=+0.0146/+0.0319/+0.0837`（均 `+4.34 pp`） | ✅ **全面过关（L1 3/3, G1 3/3, G2 3/3）**：P3 MiniGrid-DoorKey-6x6-v0 正式通过；`dream_first` 样本效率 1.34× 且终态更高；推进 `ITER19` | full·cuda/minigrid |
| 2026-12-07 | ITER19 visual-minigrid | P4 视觉世界 `MiniGrid-DoorKey-6x6-v0` RGB `56×56×3`（`d_obs=9408`, `d_h=256` `som_wake`/`som_dream` 1,056,686 参数 vs `d_ar=224` `ar_cnn` 1,062,852 参数 `+0.58%`, `800cyc`, us-west4-c/a L4 Spot） | 0,1,2 | - | **P4-L1=3/3**：`r2_k1_som_wake=0.9197/0.8323/0.8865`（vs `copy_k1=0.2187/0.1527/0.3483`）；**P4-G1=0/3**：`r2_k1_ar=0.9768/0.9897/0.9815`，`r2_k8_wake=0.4053/0.3475/0.4353`、`dream=0.5068/-0.0887/0.2971` vs `ar=0.9549/0.9458/0.9238` | **P4-G2=0/3**：`r2_k1_som_dream=0.9083/0.6506/0.8296`，`eff=0.6923/0.6500/0.8571×`，`delta_end=-0.0114/-0.1817/-0.0569` | ◐→❌ **`P4-L1` 过、`P4-G1/G2` 失**：Somnium 可学会 56×56 RGB（`k1` 0.88），但 `k=8` 漂移远弱于 `ar_cnn`（0.94）且无界高斯梦伪观测伤害 `som_dream`；分支 `ITER20` 视觉闭环/多步 JEPA 诊断 | full·cuda/visual |
| 2026-12-07 | ITER20 visual-minigrid-v2 | P4b 视觉修复消融（`lam_dec=20.0`, `cell_kind="gated"`, `latent_imagine=True`, `d_h=256` 1,322,926 参数 vs `d_ar=268` `ar_cnn` 1,332,088 参数 `+0.69%`, `800cyc`, asia-east1-a L4 Spot） | 0,1,2 | - | **P4b-L1=3/3**；**P4b-G1**：`k1` **3/3** 过门（`som_dream=0.9635/0.9774/0.9665` vs `ar=0.9754/0.9905/0.9827`，差 `-1.2/-1.3/-1.6 pp`），`k8` **1/3**（`0.9260/0.8248/0.7259` vs `ar=0.9451/0.9499/0.9230`） | **P4b-G2**：`delta_end` **3/3** 过门（`+0.0131/-0.0013/+0.0037`）；`eff=1.00/1.00/1.00×`（`eval_every=40` 粒度太粗，均在 `c80` 达标） | ◐ **强正信号（不触发 Kill）**：`latent_imagine` 彻底治愈梦负迁移，`k1` 追平 `ar_cnn` 至 `-1.4 pp`，`k8` 从 `0.24` 跃升至 `0.83`；推进 `ITER21` 视觉 `k8` 闭环+细粒度 `eff` 验证 | full·cuda/visual |
| 2026-12-08 | ITER21 visual-minigrid-v3 | P4c 视觉多步潜空间 JEPA 展开（`lam_dec=20.0`, `lam_ol=0.3`, `cell_kind="gated"`, `latent_imagine=True`, `early_eval_every=10`, `800cyc`, asia-east1-a L4 Spot） | 0,1,2 | - | **P4c-G1=2/3**（`k1 som_dream=0.9569/0.9702/0.9572` vs `ar=0.9759/0.9898/0.9824`）；**P4c-G2=0/3**（`k8 som_dream=0.9103/0.8841/0.7280`, `lat=0.8487/0.8172/0.7110` vs `ar=0.9442/0.9247/0.9203`） | **P4c-G3**：`delta_end` **3/3**（`+0.0093/+0.0076/+0.0032`）；`eff=1.1111/1.0000/1.0000×`（0/3 ≥1.20×，高容量档零速度加速） | ❌ **P4 视觉线关闭（`P4c-G2` 0/3）**：视觉 `k=1` 0.96、`k=8` 0.84 仍落后 `ar_cnn` 0.93；记录视觉边界，分支 **`ITER22` P3/P5 符号泛化线** | full·cuda/visual |
| 2026-12-08 | ITER22 minigrid-8x8-scale | P3b+P5a `MiniGrid-DoorKey-8x8-v0` 跨尺度泛化与宽度缩放（`d_h=256/hidden=128` 290,462 参数 vs `d_h=512/hidden=256` 1,039,518 参数, `1800cyc`, asia-east1-a L4 Spot） | 0,1,2 | - | **`dh256`**：**L1=3/3**（`r2_wake=0.5776/0.6172/0.5735`, `margin=+0.38/+0.21/+0.33`）, **G1=1/3**（`eff=1.10/1.11/1.20×`）, **G2=3/3**；**`dh512`**：**L1=3/3**（`0.5698/0.6157/0.5366`）, **G1=3/3**（`1.33/1.44/1.22×`）, **G2=3/3** | **`S1`（512 vs 256）**：`−1.54 pp`（`0.5740` vs `0.5894`，`<+3pp`）；**`S2`**：`dh512` 醒臂慢启动（`cyc_wake 800` vs `660`），`dream_first` 稳在 `600` 获 `1.33×`（3/3） | ✅ **P3b 过门、`S1` 饱和于 `d_h=256`**：`DoorKey-8x8` 无需更大宽度即饱和在 `~0.59`，且梦消除 `d_h=512` 宽模型冷启动延迟；分支 **`ITER23` `MiniGrid-UnlockPickup-v0`** | full·cuda/minigrid |
| 2026-12-08 | ITER23 minigrid-unlockpickup | P3c+P5b `MiniGrid-UnlockPickup-v0` 跨任务族复现（`d_h=256` 290,462 参数 vs `d_h=512` 1,039,518 参数, `1800cyc`, asia-east1-a L4 Spot） | 0,1,2 | - | **`dh256`**：**L1=3/3**（`r2_wake=0.7656/0.7746/0.7242`, `margin=+0.60/+0.43/+0.48`）, **G1=0/3**（`eff=0.91/1.18/0.90×`）, **G2=2/3**（`−0.019/−0.070/+0.019`）；**`dh512`**：**L1=3/3**（`0.7254/0.6933/0.7095`）, **G1=0/3**（`1.08/0.89/1.00×`）, **G2=3/3**（`+0.005/+0.116/−0.010`） | **`W1` 未复现**：`mean eff@512=0.9907×` vs `eff@256=0.9970×`；`UnlockPickup` 无宽模型冷启动延迟（`cyc_wake 640` vs `640`），但 `dh512` 梦稳态均值 `+3.69 pp` | ✅ **P3c 任务族泛化过门、❌ `W1` 未复现**：`UnlockPickup` 易学（`R² ~0.75`）未触发冷启动，确认“梦的早期加速仅在存在冷启动/难度瓶颈时显现”的条件边界 | full·cuda/minigrid |
