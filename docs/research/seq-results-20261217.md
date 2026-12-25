# 最新数据训练结果（2026-12-17，v7）

## 数据快照与 Bot1 隔离

- 快照时间：**2026-12-17 19:07:22**（正在录制的 `20261217-190714_auto_buhc_vs_unknown.jsonl.gz` 未纳入，避免读到未写完的对局）。
- 训练数据：`versions/1.21.11-Fabric/pvprecorder/records/` 中 356 份可读录制 → **412 场 / 307,676 tick（全部 valid）**，23 份多回合录制被拆分为单场 `.npz`。
  - 盾斧 241 场 / 122,834 tick
  - BUHC 138 场 / 165,757 tick
  - 剑 33 场 / 19,085 tick
  - 2 份录制没有可用对局段，转换时跳过。
- 训练数据目录：`training/recordings/seq/all_no_bot1_20261217/`（`vocab.json` 119 项）。
- Bot1 数据：截至 19:11 的 9 份 Bot1 原始录制已从 `records/` 移到 **`versions/1.21.11-Fabric/pvprecorder/records_bot1/`**，并单独转换为 **`training/recordings/seq/bot1/`**：9 场 / 6,475 tick（BUHC 4 场、剑 3 场、盾斧 2 场）。训练集的 `summary.json` 中 Bot1 条目为 0。
- 录制模组已改为将 `singleplayer_bot_arena` / 对手 `Bot1` 的录像直接写入 `pvprecorder/records_bot1/`（`RecorderManager.start`）；新 jar 已构建，将在当前游戏进程关闭后自动替换（`deploy_when_closed.ps1`），替换完成前新录的 Bot1 对局仍需手工归档。

## 训练配置（从零训练）

- 模型：`SeqPolicyNet` 预设 M，10,312,889 参数；window 200 tick（10 s）、chunk 64、stride 4、batch 8。
- 划分：按对局分层 85/15，seed 0 → 350 场训练 / **62 场验证（46,378 tick）**；每 batch 三模式轮询均衡。
- 优化：2500 步，lr 3e-4 → 3e-5 余弦，warmup 200，wd 0.1，dropout 0.15，bf16；`--class-weight-alpha 0.5`；`--head-weights 1,1,1,1,1,1,1,1,1,4`；`--inv-move-oversample 0.35`；`--inv-move-permute`。
- 结果权重：**`training/runs/seq_all_M_v7.pt`**（最优验证步数 **2000**，val loss **2.770**）。
- 配套文件：`runs/seq_all_M_v7.cw.json`、`runs/seq_all_M_v7.log`、`runs/seq_all_M_v7_eval.txt`。
- 训练命令（从 `training/` 运行）：

```powershell
python -u -m seq.train_bc --data "recordings/seq/all_no_bot1_20261217/*.npz" `
  --preset M --steps 2500 --batch 8 --chunk 64 --stride 4 --window 200 `
  --lr 3e-4 --min-lr 3e-5 --warmup 200 --weight-decay 0.1 --dropout 0.15 `
  --class-weight-alpha 0.5 --head-weights 1,1,1,1,1,1,1,1,1,4 `
  --inv-move-oversample 0.35 --inv-move-permute --eval-every 250 --eval-chunks 64 `
  --amp --device cuda --log-every 50 --out runs/seq_all_M_v7.pt
```

## 验证结果（62 场 / 46,378 tick）

- 分模式 val loss（未加权）：剑 **2.474**、盾斧 **2.329**、BUHC **3.180**。
- 分头结果：

| 头 | n | top-1 | majority | macro-F1 |
|---|---:|---:|---:|---:|
| move (9) | 46,316 | 0.890 | 0.356 | 0.795 |
| jump (2) | 46,316 | 0.940 | 0.881 | 0.864 |
| sprint (2) | 46,316 | 0.961 | 0.711 | 0.953 |
| attack (2) | 46,316 | 0.960 | 0.941 | 0.850 |
| sneak (2) | 46,316 | 0.998 | 0.977 | 0.977 |
| yaw (15) | 46,316 | 0.633 | 0.577 | 0.379（±1 档 90.9%） |
| pitch (9) | 46,316 | 0.800 | 0.763 | 0.421（±1 档 97.7%） |
| slot (10) | 46,316 | 0.950 | 0.980 | 0.371 |
| right (3) | 46,316 | 0.900 | 0.943 | 0.572 |
| inv_move (325) | 46,302 | 0.999 | 0.999 | 0.378 |

- 与 v6 相比（v6 的验证集是旧数据上的 44 场 / 33,309 tick，指标不是同一验证集）：move/jump/sprint/yaw/pitch 略升，attack/slot/right 略降；`inv_move` macro-F1 下降主要是这次验证集包含 62 个非零 swap 标签，其中 code 292（10 个）和 297（23 个）在训练集 350 场中没有出现，模型不可能预测出来；仅统计训练集中见过的 swap 类，macro-F1 为 0.411。该头仍然只适合作为低频动作使用，后续需要更多/更均衡的背包换位样本。
- 说明：训练数据明显增加（v6 的 292 场 / 217,453 tick → v7 的 412 场 / 307,676 tick），但训练步数保持 2500，因此相对每个样本的遍历次数反而减少；最优验证点早于 v6（step 2000 vs 2250）。

## 使用

- 新启动策略服务默认使用 v7：`recorder/run_policy.ps1`、`seq/play_bot.py` 的默认权重与类权重均已切到 `seq_all_M_v7`。
- 已运行的旧策略服务进程不会自动切换，需要重启后才会加载 v7。
- Bot1 数据只用于单独分析/评测，未参与本次训练。
