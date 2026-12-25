# 最新全量数据重训（2026-12-21 晚，v15）

## 1. 数据

- 快照：`training/recordings/seq/all_20261221b/`，由 `records/` + `records_bot1/` 全量转换
  （`--mode all --include-env`，2026-12-21 21:26–21:37 快照）。
  - 1,381 份可读录制 → **1,433 场 / 1,164,481 tick（全部 valid）**（v14 为 1,310 场 / 1,045,723 tick）。
  - 相比 v14 快照（all_20261221）：**+123 场 / +118,758 tick**（12-21 白天新录 123 份录制）。
  - 模式：盾斧 726 场、BUHC 625 场、剑 82 场。
  - 服务器：cntier 922、cnpvp 365、mcbi 118、singleplayer 19、gordonhim 9。
  - Bot1：19 场 / 15,169 tick（v14 为 15 场 / 9,407 tick；12-21 凌晨新增 4 场 Bot1）。
  - 6 份录制 `no usable segment`、2 份 `no ticks` 跳过；词表 151 项。
- 划分：`split_episodes(val_frac=0.15, seed=0)` 按模式分层 → **1,218 训练 / 215 验证**。
- 转换日志：`training/runs/convert_all_20261221b.log`。
- 转换脚本本轮改为两遍读入 + 预分配（`train_bc.load_npz`），峰值内存从 2 份数据降到 1 份；训练时只保留
  val 切片（`val_ids` 改为切片内下标），避免全量数据在内存里存两份（16 GB 机器上并发转换 + 训练曾 OOM）。

## 2. 模型与训练（v15）

- 与 v14 完全相同的配置（preset **M2**，10,847,859 参数，6 层，延迟条件 + aux 瞄准回归 + EMA 0.999，
  6000 步，lr 3e-4→3e-5 余弦，warmup 200，wd 0.1，dropout 0.15，bf16，class alpha 0.5，
  head weights `1×9 + inv_move 4`，inv_move oversample 0.35 + permute，`--delay-probs 0.7,0.2,0.07,0.03`）。
- 命令（`training/` 下）：

```powershell
py -3.13 -u -m seq.train_bc --data "recordings/seq/all_20261221b/*.npz" `
  --preset M2 --steps 6000 --batch 8 --chunk 64 --stride 4 --window 200 `
  --lr 3e-4 --min-lr 3e-5 --warmup 200 --weight-decay 0.1 --dropout 0.15 `
  --class-weight-alpha 0.5 --head-weights 1,1,1,1,1,1,1,1,1,4 `
  --inv-move-oversample 0.35 --inv-move-permute --ema-decay 0.999 --aux-weight 0.1 `
  --delay-probs 0.7,0.2,0.07,0.03 --eval-every 250 --eval-chunks 128 --amp --device cuda `
  --log-every 50 --out runs/seq_all_M2_v15.pt
```

- 结果：最优（也是最后）step **6000**，验证 loss **2.832**（128 个随机 chunk，EMA 权重），
  用时约 2,888 s（游戏同时运行、GPU 共享）。验证曲线 5.531(250) → 4.100(500) → 3.494(1000) →
  3.123(2000) → 2.981(3000) → 2.856(5000) → 2.843(5500) → 2.832(6000)，全程下降。
- 权重：`training/runs/seq_all_M2_v15.pt`、`.cw.json`，日志 `training/runs/seq_all_M2_v15.log`。
- `seq.test_seq` 15 项、`seq.test_recorder_dataset`、`seq.test_opponent_dataset` 3 项全过。

## 3. 与 v14 的对比（同一验证集，非重叠 chunk 256，无类权重）

`seq.eval_compare --data "recordings/seq/all_20261221b/*.npz" --ckpts runs/seq_all_M2_v14.pt,runs/seq_all_M2_v15.pt --exclude-summary recordings/seq/all_20261221/summary.json`

| 子集 | 场数 | 说明 | v14 | **v15** | 差值 |
|---|---:|---|---:|---:|---:|
| all | 215 | v15 验证集全部（多数被 v14 训练过，对 v14 有利） | 2.6679 | 2.7220 | +0.054 |
| unseen | 132 | 不在 all_20261218 训练/验证集的 val 场 | 2.6163 | 2.6319 | +0.016 |
| new | 100 | 12-19 快照后新录的 val 场 | 2.6297 | 2.6407 | +0.011 |
| fresh | 22 | 不在 v14 快照里的 val 场（双方都没训练过） | 2.3866 | **2.3465** | **−0.040** |

- 公平性：`all`/`unseen`/`new` 上 v14 占优是因为 v14 训练时见过 all_20261221 的 85%（覆盖了这些 val 场），属泄漏；
  真正双方都没见过的 `fresh` 22 场上 v15 低 0.040（新数据方向正确，与 v12/v14 的结论一致）。
- `fresh` 分头 macro-F1（v14 → v15）：move .815/.813、jump .882/.879、sprint .942/.945、attack .832/.833、
  sneak .980/.989、yaw .391/.410、pitch .510/.492、slot .382/.384、right .624/.641、inv_move .497/.503。

## 4. 使用与默认值

- `seq/play_bot.py` 默认 `--ckpt runs/seq_all_M2_v15.pt --class-weights runs/seq_all_M2_v15.cw.json`；
  `recorder/run_policy.ps1` 默认权重同步切到 v15。
- 策略服务已重启加载 v15：PID 56284，`127.0.0.1:25598`，`--device cpu`，日志
  `training/runs/neural_bot_live_v15.log`，obs `training/runs/neural_obs_v15.jsonl`。
- 评测文件：`training/runs/eval_compare_v15.json` / `.log`。旧权重 `seq_all_M2_v14.pt` 保留可回退。

## 5. 对手视角数据对照实验（v15o）

- 目的：验证 `docs/opponent-dataset.md` 的对手视角数据（独立文件夹 `recordings/seq/opponent_20261221/`，
  只有 sneak / yaw / pitch / right 4 个头可监督、408/532 状态维恒 0）能否带来收益。
- 配置：与 v15 完全相同的命令，加
  `--opponent-data "recordings/seq/opponent_20261221/*.npz" --opponent-every 2`（每 2 份取 1 份对手场次：
  705 场 / 585,862 tick，valid 562,148；训练 tick 1,218 人类场 + 705 对手场 = 1,562,720）；对手数据只进训练集，
  `state_norm`/类权重只用人类数据计算，验证集仍是同一份 215 场人类 val（同一 seed/划分）。
- 结果：**验证 loss 在每个评测点都比 v15 差**（同 LR 计划、同步数直接可比），2000 步后提前停止（`runs/seq_all_M2_v15o.log`）：

| step | v15 | v15o | 差值 |
|---:|---:|---:|---:|
| 250 | 5.531 | 5.712 | +0.181 |
| 500 | 4.100 | 4.377 | +0.277 |
| 750 | 3.704 | 3.727 | +0.023 |
| 1000 | 3.494 | 3.554 | +0.060 |
| 1250 | 3.353 | 3.432 | +0.079 |
| 1500 | 3.232 | 3.376 | +0.144 |
| 1750 | 3.173 | 3.260 | +0.087 |
| 2000 | 3.123 | 3.222 | +0.099 |

- 结论：把对手视角数据混进 BC 训练**没有收益、反而变差**，与 `docs/opponent-dataset.md` 的分析一致
  （408/532 状态维恒 0、10 个动作头只有 4 个可监督、yaw/pitch 标签被客户端插值平滑）。
  默认权重仍为纯人类数据的 **v15**；`recordings/seq/opponent_20261221/` 保持独立、不进 `all_*` 快照，
  留作以后"对手下一 tick 行为预测"辅助头 / 对手建模的素材，不建议再直接混入策略 BC。
