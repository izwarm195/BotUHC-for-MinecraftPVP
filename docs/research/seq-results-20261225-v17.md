# 最新数据重训（2026-12-25，v17）

## 1. 背景

- 2026-12-22 23:08（v16 快照 `all_20261222`）之后到 12-25 晚间，录制 mod 继续在 cntier / cnpvp 等服务器
  自动录制了 300 多份新对局（12-23 ~ 12-25 20:39）。本次用全量最新录制重建快照并重训，配方与 v16 一致
  （preset M4，26,084,277 参数），仅增加步数（7000 → 8000），然后重启策略服务加载 v17。

## 2. 数据

- 快照 `training/recordings/seq/all_20261225/`（`records` + `records_bot1` 全量，`--mode all --include-env`）：
  - 1,802 份可读录制 → **1,854 场 / 1,514,885 tick（全部 valid）**（v16 快照 1,531 场 / 1,256,262 tick；
    **+323 场 / +258,623 tick，+20.6%**）。其中 12-23 之后新录 298 场 / 235,561 tick。
  - 模式：盾斧 922 场 / BUHC 790 场 / 剑 142 场；Bot1 19 场 / 15,169 tick。
  - 服务器：cntier 1,025、cnpvp 620、mcbi 181、singleplayer 19、gordonhim 9。
  - 格式：pvprecorder-v2 1,766 份、v1 88 份；词表随录制扩展。
  - 划分 `split_episodes(val_frac=0.15, seed=0)` → **1,577 训练 / 277 验证**（v16：1,302 / 229）。
  - 跳过：unreadable 0（转换时正在录制的文件在读取阶段被跳过）、no ticks 2、no usable segment 6。
- stun 特征覆盖（`audit_stun_v17.json`）：`self_cd>0.02` 307,915 tick（20.3%）、`opp_cd>0.02` 137,309（9.1%）、
  `opp_blocking` 225,573（14.9%）、`opp_using` 463,108（30.6%）；含对手举盾 1,644 场、含自身被破盾 1,500 场。
- 转换日志 `training/runs/convert_all_20261225.log`（耗时约 21 分钟；内存峰值约 5.5 GB，加载阶段一次性
  读入全部录制，机器剩余内存很少但未 OOM）。

## 3. 训练（v17）

- 配置：与 v16 相同（M4，lr 3e-4→3e-5 余弦、warmup 200、wd 0.1、dropout 0.15、class alpha 0.5、
  head weights 1×9 + inv_move 4、inv_move oversample 0.35 + permute、EMA 0.999、aux 0.1、
  delay-probs 0.7/0.2/0.07/0.03、batch 8 × chunk 64 × stride 4 × window 200、bf16），步数 7000 → **8000**。
- 命令（`training/` 下）：

```powershell
py -3.13 -u -m seq.train_bc --data "recordings/seq/all_20261225/*.npz" `
  --preset M4 --steps 8000 --batch 8 --chunk 64 --stride 4 --window 200 `
  --lr 3e-4 --min-lr 3e-5 --warmup 200 --weight-decay 0.1 --dropout 0.15 `
  --class-weight-alpha 0.5 --head-weights 1,1,1,1,1,1,1,1,1,4 `
  --inv-move-oversample 0.35 --inv-move-permute --ema-decay 0.999 --aux-weight 0.1 `
  --delay-probs 0.7,0.2,0.07,0.03 --eval-every 250 --eval-chunks 128 --amp --device cuda `
  --log-every 50 --out runs/seq_all_M4_v17.pt
```

- 结果：最优（也是最后）step **8000**，验证 loss **2.627**（128 个随机 chunk，EMA 权重），训练循环用时
  1,470 s（约 24.5 分钟，RTX 5060 Laptop；期间游戏未运行）。验证曲线：
  5.039(250) → 3.827(500) → 3.522(750) → 3.262(1000) → 3.051(1500) → 2.899(2500) → 2.814(3250) →
  2.747(4500) → 2.697(5500) → 2.656(6500) → 2.632(7750) → **2.627(8000)**，除 6750 轻微回弹外单调下降。
- 权重：`training/runs/seq_all_M4_v17.pt`（104 MB）、`training/runs/seq_all_M4_v17.cw.json`，
  日志 `training/runs/seq_all_M4_v17.log`。
- 训练过程中的一次中断：首次启动在 step 4600（742 s）被外部打断，保留日志
  `training/runs/seq_all_M4_v17.killed-at-4600.log`（当时已自动保存的 step 4500 最优权重 val 2.747，
  与重跑一致，说明同 seed 可复现）；随后从零重跑 8000 步一次通过。

## 4. 与 v16 的对比（同一新快照 `all_20261225`，非重叠 chunk 256，无类权重）

`seq.eval_compare --data "recordings/seq/all_20261225/*.npz" --ckpts runs/seq_all_M4_v16.pt,runs/seq_all_M4_v17.pt --exclude-summary recordings/seq/all_20261222/summary.json --prev-summary recordings/seq/all_20261222/summary.json --prev-data-dir recordings/seq/all_20261222`

| 子集 | 场数 | 说明 | v16 (M4) | **v17 (M4)** | 差值 |
|---|---:|---|---:|---:|---:|
| all | 277 | 新快照验证集全部（v16 训练时见过其中大部分旧场次，对 v16 有利） | **2.6013** | 2.6035 | +0.002 |
| unseen | 187 | 不在 all_20261218 训练/验证集的 val 场（同样对 v16 有利） | 2.5724 | 2.5726 | +0.000 |
| new | 164 | 12-18 快照后新录的 val 场（对 v16 有利） | 2.5863 | 2.5855 | −0.001 |
| fresh | 51 | 12-22 快照后新录、不在 all_20261222 的 val 场（双方都未见过，公平） | 2.8015 | **2.7467** | **−0.055** |
| prevval | 27 | 同时在 all_20261222 验证集里的 val 场（双方都未训练过，公平） | **2.7046** | 2.7141 | +0.010 |

- 公平子集上：`fresh`（51 场新录制）v17 明显更低（−0.055）；`prevval`（27 场）v17 略高（+0.010）；
  `all`/`unseen`/`new` 基本持平（±0.002），且这三个子集对 v16 有数据泄漏优势（v16 见过旧快照的 85% 训练数据）。
- `all` 分头 acc/macro-F1（v16 → v17）：move .882/.825 → .881/.824、attack .963/.856 → **.964/.856**、
  yaw .650/.447 → .648/**.437**、right .920/.656 → .918/.655、slot .943/.400 → .942/**.388**、
  inv_move .998/.393 → .999/.360、pitch .792/.490 → .791/**.481**、jump .948/.871 → **.949/.872**；
  CE：move .397→.398、attack .081→.081、right .211→.209、yaw .924→.926、pitch .553→.551、inv_move .009→.010。
- 评测文件：`training/runs/eval_compare_v17.json` / `.log`。

## 5. 破盾条件化行为（`seq.audit_stun --data all_20261225 --model …`，盾斧验证集 138 场 / 70,891 tick）

| 条件 | 指标 | 人类 | v16 | **v17** |
|---|---|---:|---:|---:|
| 破盾机会（422 tick） | P(attack=1) 均值 / >0.5 比例 | 0.246 | 0.380 / 0.386 | **0.361 / 0.370** |
| 对手被破盾后的自由输出窗口（1,696 tick） | P(attack=1) 均值 / >0.5 比例 | 0.192 | 0.274 / 0.278 | **0.262 / 0.262** |
| 自身被破盾冷却中（17,633 tick） | 右键按下率（人类实测 / 模型 argmax=press） | 0.0121 | 0.0185 | **0.0183** |
| 同上 | P(right=press) 均值 | — | 0.0369 | **0.0353** |
| 对手举盾全部 tick（16,420 tick） | P(attack=1) 均值 / >0.5 比例 | 0.080 | 0.136 / 0.134 | **0.132 / 0.131** |

- 四项破盾条件化指标 v17 全部比 v16 更接近人类（破盾机会攻击倾向、对手被破盾输出、自身冷却期右键、举盾时攻击倾向）。
- 审计文件：`training/runs/audit_stun_v17.json`、`training/runs/audit_stun_v16_on25.json`。

## 6. 使用与默认值

- `training/seq/play_bot.py` 默认 `--ckpt runs/seq_all_M4_v17.pt --class-weights runs/seq_all_M4_v17.cw.json`；
  `training/run_policy.ps1` 默认权重同步切到 v17（并改为优先 `py -3.13`，默认 `--device cpu`）。
- 策略服务已重启加载 v17：`127.0.0.1:25598`，`--device cpu`，日志 `training/runs/neural_bot_live_v17.log`，
  obs `training/runs/neural_obs_v17.jsonl`。旧权重 `seq_all_M4_v16.pt` / `.cw.json` 保留可回退。
- 仓库统一为 `BotUHC-for-MinecraftPVP`（`training/`、`mods/bot/`、`mods/recorder/`、`tools/`、`docs/`、
  `legacy/26.3/`），本次训练与快照均在新仓库路径下完成。
