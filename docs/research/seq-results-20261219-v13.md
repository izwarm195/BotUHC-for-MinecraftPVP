# 最新全量数据重训（2026-12-19 深夜，v13）

## 1. 数据

- 快照：`training/recordings/seq/all_20261219c/`，由 `records/` + `records_bot1/` 全量转换
  （`--mode all --include-env`，2026-12-19 23:00 快照）。
  - 1,030 份可读录制 → **1,084 场 / 857,336 tick（全部 valid）**（v12 为 1,073 场 / 851,851 tick）。
  - 相比 v12 快照（all_20261219b）：**+11 场 / +5,485 tick**（12-19 21:29 之后新录的 11 场）。
  - 模式：盾斧 591 场 / 337,570 tick、BUHC 438 场 / 489,905 tick、剑 55 场 / 29,861 tick。
  - 服务器：cntier 735、cnpvp 233、mcbi 101、singleplayer 15。
  - Bot1：15 场 / 9,407 tick（与 v12 相同）。
  - 4 份录制 `no usable segment` 跳过；词表沿用 `vocab.json`（149 项）。
- 划分：`split_episodes(val_frac=0.15, seed=0)` 按模式分层 → **921 训练 / 163 验证**
  （v13 的验证集 = v12 的 161 个验证场 + 2 场新录制）。

## 2. 模型与训练（v13）

- 与 v12 完全相同的配置（preset **M2**，10,847,859 参数，6 层，延迟条件 + aux 瞄准回归 + EMA 0.999，
  6000 步，lr 3e-4→3e-5 余弦，warmup 200，wd 0.1，dropout 0.15，bf16，class alpha 0.5，
  head weights `1×9 + inv_move 4`，inv_move oversample 0.35 + permute，`--delay-probs 0.7,0.2,0.07,0.03`）。
- 命令（`training/` 下）：

```powershell
py -3.13 -u -m seq.train_bc --data "recordings/seq/all_20261219c/*.npz" `
  --preset M2 --steps 6000 --batch 8 --chunk 64 --stride 4 --window 200 `
  --lr 3e-4 --min-lr 3e-5 --warmup 200 --weight-decay 0.1 --dropout 0.15 `
  --class-weight-alpha 0.5 --head-weights 1,1,1,1,1,1,1,1,1,4 `
  --inv-move-oversample 0.35 --inv-move-permute --ema-decay 0.999 --aux-weight 0.1 `
  --delay-probs 0.7,0.2,0.07,0.03 --eval-every 250 --eval-chunks 128 --amp --device cuda `
  --log-every 50 --out runs/seq_all_M2_v13.pt
```

- 结果：最优（也是最后）step **6000**，验证 loss **2.778**（128 个随机 chunk，EMA 权重），
  用时约 1,698 s。验证曲线 5.404(250) → 4.160(500) → 3.313(1000) → 3.030(2000) →
  2.900(3000) → 2.845(3750) → 2.811(4750) → 2.778(6000)，全程单调下降、末段仍在降。
- 权重：`training/runs/seq_all_M2_v13.pt`、`.cw.json`，日志 `training/runs/seq_all_M2_v13.log`。
- 转换日志：`training/runs/convert_all_20261219c.log`；`seq.test_seq` 15 项全过（`runs/test_seq_v13.log`）。

## 3. 与 v12 的对比（同一验证集，非重叠 chunk 256，无类权重）

`seq.eval_compare --data "recordings/seq/all_20261219c/*.npz" --ckpts runs/seq_all_M2_v12.pt,runs/seq_all_M2_v13.pt --exclude-summary recordings/seq/all_20261219b/summary.json`

| 子集 | 场数 | 说明 | v12 | **v13** | 差值 |
|---|---:|---|---:|---:|---:|
| all | 163 | v13 验证集全部 | 2.7137 | 2.7735 | +0.060 |
| unseen | 82 | 不在 all_20261218 训练/验证集的 val 场 | 2.7962 | 2.8412 | +0.045 |
| new | 49 | v13 中 12-19 新录的 val 场 | 2.8470 | 2.9001 | +0.053 |
| fresh | 0 | 不在 v12 快照里的 val 场（新增录制都落在训练集，无 fresh val） | - | - | - |

- 公平性：v13 的 163 个验证场全部属于 v12 的验证集（v12 训练时都没见过），即 `clean` 子集 = 163 = `all`。
- 结论：这次新增的 11 场数据**没有带来提升**，v13 在上述子集上 loss 比 v12 高约 0.05–0.06。
  macro-F1 基本持平略降（yaw .430→.408、pitch .473→.453、slot .410→.384、move .810→.806、
  attack .856→.854、right .634→.631，inv_move .361→.362）；top-1 同样基本持平
  （yaw .630→.626、pitch .786→.780、move .879→.878）。差异可能来自训练随机性与数据顺序变化，
  未做更严格的多 seed 检验。按“使用最新全量数据训练”的指令，默认权重仍切到 v13；
  旧权重 `seq_all_M2_v12.pt` 保留，可用 `--ckpt/--class-weights` 回退。

## 4. 使用与默认值

- `seq/play_bot.py` 默认 `--ckpt runs/seq_all_M2_v13.pt --class-weights runs/seq_all_M2_v13.cw.json`；
  `recorder/run_policy.ps1` 默认权重同步切到 v13。
- 策略服务已重启加载 v13：PID 43356，`127.0.0.1:25598`，`--device cpu`，日志
  `training/runs/neural_bot_live_v13.log`，obs `training/runs/neural_obs_v13.jsonl`。
- 旧权重 `seq_all_M2_v12.pt` 保留，可用 `--ckpt/--class-weights` 回退。
- 评测文件：`training/runs/eval_compare_v13.json` / `.log`。
