# 最新数据训练结果（2026-12-18，v9；不含 Bot1）

## 数据

- 快照时间：**2026-12-18 23:18:30**；当时无进行中的录制。目录：`training/recordings/seq/all_20261218/`。
- 只读取 `versions/1.21.11-Fabric/pvprecorder/records/`，不读取 `records_bot1/`。
- 规模：**728 份录制 → 782 场 / 636,776 tick（全部 valid）**；4 份录制没有可用回合。23 份多回合录制被拆为单场。
  - BUHC 324 场 / 375,543 tick
  - 盾斧 420 场 / 239,507 tick
  - 剑 38 场 / 21,726 tick
- 服务器：cntier 527 场、cnpvp 168 场、mcbi 87 场。
- 词表：`vocab.json` 149 项。
- Bot1 数据：`records_bot1/` 当前 10 份原始录制，单独转换为 `training/recordings/seq/bot1/`（10 场 / 6,957 tick）；v9 训练集 `summary.json` 中 Bot1 条目为 **0**。
- 注意：上一版 `all_20261217_trim`（v8）曾把 10 场 Bot1 纳入训练；本次 v9 已完全剔除。`records_bot1/` 的隔离规则保持不变。

## 训练配置

- 模型：当前 M 预设（16 查询头 / 4 KV 头、QKV 小型 MLP），**10,828,913 参数**；window 200、chunk 64、stride 4、batch 8。
- 划分：按对局分层 85/15，seed 0 → **664 场训练 / 118 场验证（99,456 tick）**；每 batch 三模式轮询均衡。
- 优化：**5000 步**，lr 3e-4 → 3e-5 余弦，warmup 200，wd 0.1，dropout 0.15，bf16；`--class-weight-alpha 0.5`；`--head-weights 1,1,1,1,1,1,1,1,1,4`；`--inv-move-oversample 0.35`；`--inv-move-permute`。
- 结果：**最优验证 step 2500，val loss 2.958**；权重 `training/runs/seq_all_M16_v9.pt`，配套 `seq_all_M16_v9.cw.json`、`seq_all_M16_v9.log`、`seq_all_M16_v9_eval.txt`。
- 训练命令（从 `training/` 运行）：

```powershell
python -u -m seq.train_bc --data "recordings/seq/all_20261218/*.npz" `
  --preset M --steps 5000 --batch 8 --chunk 64 --stride 4 --window 200 `
  --lr 3e-4 --min-lr 3e-5 --warmup 200 --weight-decay 0.1 --dropout 0.15 `
  --class-weight-alpha 0.5 --head-weights 1,1,1,1,1,1,1,1,1,4 `
  --inv-move-oversample 0.35 --inv-move-permute --eval-every 250 --eval-chunks 64 `
  --amp --device cuda --log-every 50 --out runs/seq_all_M16_v9.pt
```

## 验证结果（118 场 / 99,456 tick）

- 分模式 val loss（未加权）：剑 **2.626**、盾斧 **2.692**、BUHC **3.009**。
- 分头结果：

| 头 | n | top-1 | majority | macro-F1 |
|---|---:|---:|---:|---:|
| move (9) | 99,338 | 0.877 | 0.338 | 0.834 |
| jump (2) | 99,338 | 0.937 | 0.893 | 0.850 |
| sprint (2) | 99,338 | 0.957 | 0.707 | 0.948 |
| attack (2) | 99,338 | 0.965 | 0.945 | 0.856 |
| sneak (2) | 99,338 | 0.999 | 0.988 | 0.975 |
| yaw (15) | 99,338 | 0.615 | 0.555 | 0.346（±1 档 89.7%） |
| pitch (9) | 99,338 | 0.776 | 0.737 | 0.432（±1 档 97.2%） |
| slot (10) | 99,338 | 0.948 | 0.977 | 0.381 |
| right (3) | 99,338 | 0.902 | 0.936 | 0.585 |
| inv_move (325) | 99,329 | 0.999 | 0.999 | 0.294 |

- 说明：v9 的验证集比 v8/旧版更大且对局组成不同，loss 与分头指标不能直接跨版本比较；v9 的训练数据是截至上述快照的最新非 Bot1 数据。

## 使用

- `seq/play_bot.py` 与 `recorder/run_policy.ps1` 默认权重已切到 `seq_all_M16_v9`。
- 2026-12-18 23:37 已重启策略服务，当前监听 `127.0.0.1:25598`，日志确认加载 `runs/seq_all_M16_v9.pt` 且 `calibrated True`；当前后台日志：`training/runs/neural_bot_live_v9.log`。
