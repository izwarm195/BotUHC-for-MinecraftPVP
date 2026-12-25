# 最新全量数据重训（2026-12-21 凌晨，v14）

## 1. 数据

- 快照：`training/recordings/seq/all_20261221/`，由 `records/` + `records_bot1/` 全量转换
  （`--mode all --include-env`，2026-12-21 00:07 快照）。
  - 1,256 份可读录制 → **1,310 场 / 1,045,723 tick（全部 valid）**（v13 为 1,084 场 / 857,336 tick）。
  - 相比 v13 快照（all_20261219c）：**+226 场 / +188,387 tick**（12-19 23:04 至 12-20 23:42 新录，
    其中 12-20 录制 218 场）。
  - 模式：盾斧 690 场 / 389,528 tick、BUHC 554 场 / 619,558 tick、剑 66 场 / 36,637 tick。
  - 服务器：cntier 867、cnpvp 318、mcbi 101、singleplayer 15、gordonhim 9。
  - Bot1：15 场 / 9,407 tick（与 v13 相同）。
  - 4 份录制 `no usable segment` 跳过；词表沿用 `vocab.json`（149 项）。
- 划分：`split_episodes(val_frac=0.15, seed=0)` 按模式分层 → **1,113 训练 / 197 验证**。
- 转换日志：`training/runs/convert_all_20261221.log`。

## 2. 模型与训练（v14）

- 与 v13 完全相同的配置（preset **M2**，10,847,859 参数，6 层，延迟条件 + aux 瞄准回归 + EMA 0.999，
  6000 步，lr 3e-4→3e-5 余弦，warmup 200，wd 0.1，dropout 0.15，bf16，class alpha 0.5，
  head weights `1×9 + inv_move 4`，inv_move oversample 0.35 + permute，`--delay-probs 0.7,0.2,0.07,0.03`）。
- 命令（`training/` 下）：

```powershell
py -3.13 -u -m seq.train_bc --data "recordings/seq/all_20261221/*.npz" `
  --preset M2 --steps 6000 --batch 8 --chunk 64 --stride 4 --window 200 `
  --lr 3e-4 --min-lr 3e-5 --warmup 200 --weight-decay 0.1 --dropout 0.15 `
  --class-weight-alpha 0.5 --head-weights 1,1,1,1,1,1,1,1,1,4 `
  --inv-move-oversample 0.35 --inv-move-permute --ema-decay 0.999 --aux-weight 0.1 `
  --delay-probs 0.7,0.2,0.07,0.03 --eval-every 250 --eval-chunks 128 --amp --device cuda `
  --log-every 50 --out runs/seq_all_M2_v14.pt
```

- 结果：最优（也是最后）step **6000**，验证 loss **2.687**（128 个随机 chunk，EMA 权重），
  用时约 1,370 s。验证曲线 5.277(250) → 3.751(500) → 3.240(1000) → 2.934(2000) →
  2.824(3000) → 2.744(4000) → 2.701(5000) → 2.687(6000)，全程下降（5750 处有 2.694 的小平台）。
- 权重：`training/runs/seq_all_M2_v14.pt`、`.cw.json`，日志 `training/runs/seq_all_M2_v14.log`。
- `seq.test_seq` 15 项全过。

## 3. 与 v13 的对比（同一验证集，非重叠 chunk 256，无类权重）

`seq.eval_compare --data "recordings/seq/all_20261221/*.npz" --ckpts runs/seq_all_M2_v13.pt,runs/seq_all_M2_v14.pt --exclude-summary recordings/seq/all_20261219c/summary.json`

| 子集 | 场数 | 说明 | v13 | **v14** | 差值 |
|---|---:|---|---:|---:|---:|
| all | 197 | v14 验证集全部（多数被 v13 训练过，对 v13 有利） | 2.6958 | 2.7650 | +0.069 |
| unseen | 103 | 不在 all_20261218 训练/验证集的 val 场 | 2.6596 | 2.7201 | +0.060 |
| new | 70 | 12-19 快照后新录的 val 场 | 2.6890 | 2.7415 | +0.053 |
| fresh | 36 | 不在 v13 快照里的 val 场（双方都没训练过） | 2.7976 | **2.7800** | **−0.018** |
| clean | 62 | v14 val 中排除 v13 训练集（双方都没训练过） | **2.7463** | 2.7582 | +0.012 |

- 公平性：`all`/`unseen`/`new` 上 v13 占优是因为 v13 训练时见过 all_20261219c 的 85%（覆盖了这些 val 场），属泄漏；
  真正双方都没见过的 `fresh`/`clean` 上二者互有胜负：fresh 36 场 v14 低 0.018，clean 62 场 v14 高 0.012，
  **整体基本持平（在单 seed 随机波动范围内）**。
- clean（62 场）分头 macro-F1（v13 → v14）：move .815/.809、jump .867/.865、sprint .940/.942、
  attack .842/.842、sneak .980/.973、yaw .429/.409、pitch .466/.464、slot .401/.387、
  right .640/.634、inv_move .214/.274。yaw/slot/right/sneak 略降，inv_move 提升。
- 按“使用最新全量数据训练”的指令，默认权重切到 v14；旧权重 `seq_all_M2_v13.pt` 保留，可回退。

## 4. 使用与默认值

- `seq/play_bot.py` 默认 `--ckpt runs/seq_all_M2_v14.pt --class-weights runs/seq_all_M2_v14.cw.json`；
  `recorder/run_policy.ps1` 默认权重同步切到 v14。
- 策略服务已重启加载 v14：PID 16684，`127.0.0.1:25598`，`--device cpu`，日志
  `training/runs/neural_bot_live_v14.log`，obs `training/runs/neural_obs_v14.jsonl`。
- 评测文件：`training/runs/eval_compare_v14.json` / `.log`、`training/runs/eval_clean_v14.log`。
