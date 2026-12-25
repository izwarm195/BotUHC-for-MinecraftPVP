# 8 层 Transformer 实验（2026-12-19，v10）

## 变更

- 用户反馈 v9 过拟合，要求增加 Transformer 层数。
- `training/seq/train_bc.py` 新增 `--layers` 参数，可覆盖预设层数（0 = 使用预设）。
- 本次仅把 Transformer 从 **6 层加到 8 层**；其余架构/数据/超参保持不变，便于与 v9 做对照。
  - 预设 M 的 d_model 384、16 查询头 / 4 KV 头、QKV MLP、item_dim 64 等均不变。
  - 参数量：10,828,913（v9）→ **14,148,339**（v10）。
- 数据仍为 `training/recordings/seq/all_20261218/`：782 场 / 636,776 tick，其中 Bot1 为 **0**；验证划分相同（118 场 / 99,456 tick，seed 0）。

## 训练

- 从零训练 3500 步，其余超参与 v9 相同（window 200、chunk 64、stride 4、batch 8、dropout 0.15、wd 0.1、class alpha 0.5、inv_move 头权重 4、过采样 0.35、permute）。
- 结果：最优验证 **step 3250，val loss 2.969**；权重 `training/runs/seq_all_M16L8_v10.pt`，配套 `seq_all_M16L8_v10.cw.json`、`seq_all_M16L8_v10.log`、`seq_all_M16L8_v10_eval.txt`。
- 训练命令：

```powershell
python -u -m seq.train_bc --data "recordings/seq/all_20261218/*.npz" `
  --preset M --layers 8 --steps 3500 --batch 8 --chunk 64 --stride 4 --window 200 `
  --lr 3e-4 --min-lr 3e-5 --warmup 200 --weight-decay 0.1 --dropout 0.15 `
  --class-weight-alpha 0.5 --head-weights 1,1,1,1,1,1,1,1,1,4 `
  --inv-move-oversample 0.35 --inv-move-permute --eval-every 250 --eval-chunks 64 `
  --amp --device cuda --log-every 50 --out runs/seq_all_M16L8_v10.pt
```

## 验证结果（同一验证集：118 场 / 99,456 tick）

- 分模式 val loss：剑 2.800、盾斧 2.711、BUHC 3.018。
- 分头结果：

| 头 | n | top-1 | majority | macro-F1 |
|---|---:|---:|---:|---:|
| move (9) | 99,338 | 0.877 | 0.338 | 0.831 |
| jump (2) | 99,338 | 0.942 | 0.893 | 0.858 |
| sprint (2) | 99,338 | 0.958 | 0.707 | 0.949 |
| attack (2) | 99,338 | 0.965 | 0.945 | 0.858 |
| sneak (2) | 99,338 | 0.998 | 0.988 | 0.970 |
| yaw (15) | 99,338 | 0.608 | 0.555 | 0.371（±1 档 90.3%） |
| pitch (9) | 99,338 | 0.762 | 0.737 | 0.445（±1 档 97.2%） |
| slot (10) | 99,338 | 0.942 | 0.977 | 0.378 |
| right (3) | 99,338 | 0.907 | 0.936 | 0.612 |
| inv_move (325) | 99,329 | 0.999 | 0.999 | 0.564 |

## 与 v9 对比（相同数据、相同验证集）

- 总体验证 loss：v9 **2.958** → v10 **2.969**，基本持平，8 层没有降低验证损失。
- 分头：v10 的 jump/sprint/attack/right 和 `inv_move` macro-F1（0.294 → 0.564）提高；move/yaw/pitch/slot 略降。
- 结论：单纯加层对“过拟合”没有明显改善，更多是改变了各头之间的取舍；如果目标是严格降低验证损失，更有效的方向是加强正则化、减小容量或扩大/清洗数据。本次 v10 是按要求生成的 8 层版本。

## 使用

- 默认权重已切到 v10，策略服务已重启到 `seq_all_M16L8_v10.pt`。
- `--layers` 可用于后续层数实验；例如 10 层训练加 `--layers 10`。新模型需要重新生成对应 checkpoint，旧 checkpoint 的层数不受影响。
