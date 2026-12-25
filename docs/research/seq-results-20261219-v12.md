# 最新全量数据重训（2026-12-19 晚，v12）

## 1. 数据

- 快照：`training/recordings/seq/all_20261219b/`，由 `records/` + `records_bot1/` 全量转换
  （`--mode all --include-env`，2026-12-19 21:29 快照）。
  - 1,019 份可读录制 → **1,073 场 / 851,851 tick（全部 valid）**（v11 为 850 场 / 668,886 tick）。
  - 相比 v11 快照（all_20261219）：**+223 场 / +182,965 tick**（12-19 白天到 20:45 新录 283 场中的增量，
    含 Bot1 15 场 / 9,407 tick，v11 时 Bot1 为 11 场）。
  - 模式：盾斧 585 场 / 334,663 tick、BUHC 433 场 / 487,327 tick、剑 55 场 / 29,861 tick。
  - 服务器：cntier 735、cnpvp 222、mcbi 101、singleplayer 15。
  - 4 份录制 `no usable segment` 跳过；词表沿用 `vocab.json`（149 项）。
- 划分：`split_episodes(val_frac=0.15, seed=0)` 按模式分层 → **912 训练 / 161 验证**。
- 转换日志：`training/runs/convert_all_20261219b.log`。

## 2. 模型与训练（v12）

- 与 v11 完全相同的配置（preset **M2**，10,847,859 参数，6 层，延迟条件 + aux 瞄准回归 + EMA 0.999，
  6000 步，lr 3e-4→3e-5 余弦，warmup 200，wd 0.1，dropout 0.15，bf16，class alpha 0.5，
  head weights `1×9 + inv_move 4`，inv_move oversample 0.35 + permute，`--delay-probs 0.7,0.2,0.07,0.03`）。
- 命令（`training/` 下）：

```powershell
py -3.13 -u -m seq.train_bc --data "recordings/seq/all_20261219b/*.npz" `
  --preset M2 --steps 6000 --batch 8 --chunk 64 --stride 4 --window 200 `
  --lr 3e-4 --min-lr 3e-5 --warmup 200 --weight-decay 0.1 --dropout 0.15 `
  --class-weight-alpha 0.5 --head-weights 1,1,1,1,1,1,1,1,1,4 `
  --inv-move-oversample 0.35 --inv-move-permute --ema-decay 0.999 --aux-weight 0.1 `
  --delay-probs 0.7,0.2,0.07,0.03 --eval-every 250 --eval-chunks 128 --amp --device cuda `
  --log-every 50 --out runs/seq_all_M2_v12.pt
```

- 结果：最优（也是最后）step **6000**，验证 loss **2.793**（128 个随机 chunk，EMA 权重），
  用时约 1,529 s。验证曲线 5.53(250) → 4.03(500) → 3.31(1000) → 3.03(2000) → 2.95(2500) →
  2.85(3750) → 2.82(4750) → 2.793(6000)，全程单调下降、末段仍在降。
- 权重：`training/runs/seq_all_M2_v12.pt`、`.cw.json`，日志 `training/runs/seq_all_M2_v12.log`。

## 3. 与 v11 的对比（同一验证集，非重叠 chunk 256，无类权重）

`seq.eval_compare --data "recordings/seq/all_20261219b/*.npz" --ckpts v11,v12`
（新增 `--exclude-summary recordings/seq/all_20261219/summary.json` 产出 `fresh` 子集）。

| 子集 | 场数 | 说明 | v11 | **v12** | 差值 |
|---|---:|---|---:|---:|---:|
| all | 161 | v12 验证集全部（含 v11 训练过的旧场，对 v11 有利） | 2.6785 | 2.7352 | +0.057 |
| unseen | 79 | 不在 v9/v10 训练集的 val 场（多数被 v11 训练过） | 2.7087 | 2.7282 | +0.020 |
| new | 48 | 12-19 快照后新录的 val 场 | 2.8078 | 2.7578 | −0.050 |
| fresh | 39 | 不在 v11 快照（all_20261219）里的 val 场 | 2.9163 | **2.8224** | **−0.094** |
| clean | 66 | 双方都没训练过的 val 场（v12 val 中排除 v11 训练集） | 2.8271 | **2.7806** | **−0.047** |

- 注意：`all`/`unseen` 上 v11 占优是因为 v11 训练时见过 all_20261219 全量（包括当时大部分 val 场），
  属于数据泄漏，不是泛化优势；真正双方都没见过的 `fresh`/`clean` 子集上 **v12 明显更低**。
- clean（66 场）分头 macro-F1（v11 → v12）：move .805/.802、jump .846/.851、sprint .945/.945、
  attack .837/.835、sneak .976/.979、yaw .426/.415、pitch .448/.452、slot .397/.405、
  right .621/.622、**inv_move .208/.485**。loss 收益主要来自 inv_move（CE 0.035→0.010）与
  jump/move/pitch/slot/right 的小幅改善；yaw 基本持平略降。

## 4. 使用与默认值

- `seq/play_bot.py` 默认 `--ckpt runs/seq_all_M2_v12.pt --class-weights runs/seq_all_M2_v12.cw.json`；
  `recorder/run_policy.ps1` 默认权重同步切到 v12。
- 策略服务已重启加载 v12：PID 23012，`127.0.0.1:25598`，`--device cpu`，日志
  `training/runs/neural_bot_live_v12.log`，obs `training/runs/neural_obs_v12.jsonl`。
- 旧权重 `seq_all_M2_v11.pt` 保留，可用 `--ckpt/--class-weights` 回退。
- 评测文件：`training/runs/eval_compare_v12.json` / `.log`、`training/runs/eval_clean_v12.log`。
- `seq.test_seq` 15 项全过。
