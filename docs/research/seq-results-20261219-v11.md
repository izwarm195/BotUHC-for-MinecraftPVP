# 全量数据重训 + 延迟适配 + 模型改进（2026-12-19，v11）

## 1. 数据（使用所有数据）

- 快照：`training/recordings/seq/all_20261219/`，由 `records/` + `records_bot1/` 全量转换（`--mode all --include-env`），
  796 份可读录制 → **850 场 / 668,886 tick（全部 valid）**（v9 为 782 场 / 636,776 tick）。
  - 模式：盾斧 471 场 / 266,622 tick、BUHC 336 场 / 378,189 tick、剑 43 场 / 24,075 tick。
  - 服务器：cntier 570、cnpvp 168、mcbi 101、singleplayer 11。
  - 新增：12-19 录制 60 场 / 35,490 tick；Bot1 11 场 / 7,446 tick（v9 完全剔除，v11 纳入）。
  - 词表 149 项；每场新增 `aux` [N,2] 连续瞄准目标 `[dyaw/45, dpitch/20]`（±1 裁剪）。
- 划分：`split_episodes(val_frac=0.15, seed=0)` 按模式分层 → 723 训练 / 127 验证（95,063 tick）。

## 2. 模型与训练（v11）

- 预设 **M2**：M（d_model 384、6 层、16 查询头 / 4 KV 头、QKV-MLP、item_dim 64、RoPE、QK-Norm、SwiGLU、
  value residual、attention sink）+ `item_queries 4→8`（物品集合的注意力池化查询数，保留更多槽位细节）。
  参数量 **10,847,859**（v9 10,828,913）。
- 新增：**延迟条件**（`use_latency`、`n_delay=4`，`delay_emb` 加到每 tick 融合 token）、
  **辅助连续瞄准回归**（`aux_out=2`，`tanh` 输出，MSE 权重 0.1）、**EMA 权重**（decay 0.999，验证/保存用 EMA）。
- 超参：6000 步（v9 5000），lr 3e-4→3e-5 余弦，warmup 200，wd 0.1，dropout 0.15，bf16，
  class alpha 0.5，head weights `1×9 + inv_move 4`，inv_move oversample 0.35 + permute，
  `--delay-probs 0.7,0.2,0.07,0.03`（每个 chunk 随机 d∈{0,1,2,3} 平移标签）。
- 命令（`training/` 下）：

```powershell
py -3.13 -u -m seq.train_bc --data "recordings/seq/all_20261219/*.npz" `
  --preset M2 --steps 6000 --batch 8 --chunk 64 --stride 4 --window 200 `
  --lr 3e-4 --min-lr 3e-5 --warmup 200 --weight-decay 0.1 --dropout 0.15 `
  --class-weight-alpha 0.5 --head-weights 1,1,1,1,1,1,1,1,1,4 `
  --inv-move-oversample 0.35 --inv-move-permute --ema-decay 0.999 --aux-weight 0.1 `
  --delay-probs 0.7,0.2,0.07,0.03 --eval-every 250 --eval-chunks 128 --amp --device cuda `
  --log-every 50 --out runs/seq_all_M2_v11.pt
```

- 训练结果：最优（也是最后）step **6000**，验证 loss **2.856**（128 个随机 chunk，EMA 权重）；
  分模式 val loss：剑 2.988、盾斧 2.446、BUHC 3.241。权重 `runs/seq_all_M2_v11.pt`、
  `runs/seq_all_M2_v11.cw.json`、日志 `runs/seq_all_M2_v11.log`（约 890 s）。
  验证曲线 5.21(250) → 3.87(500) → 3.49(750) → 3.29(1000) → 3.03(2000) → 2.97(2500) → 2.89(4000) → 2.856(6000)，
  EMA + 6000 步使后半程仍在缓慢下降。

## 3. 与 v9 / v10 的公平对比

同一评测脚本 `seq.eval_compare`（非重叠 chunk 256、无类权重、无平滑、10 头 CE 求和，v11 用 delay=0）：

| 子集 | 场数 | v9 (6L, v10.8M) | v10 (8L, v14.1M) | **v11 (6L, 10.85M)** |
|---|---:|---:|---:|---:|
| all（全部验证集） | 127 | 2.7963 | 2.7979 | **2.7789** |
| unseen（v9/v10 训练集之外） | 28 | 2.5607 | 2.5837 | **2.5529** |
| new（仅 12-19 新录 + Bot1） | 14 | 2.3597 | 2.3866 | **2.3037** |

分头（all，top-1 / macro-F1）：

| 头 | v9 | v10 | **v11** |
|---|---|---|---|
| move | .880 / .809 | .881 / .813 | .878 / .808 |
| jump | .936 / .852 | .943 / .865 | .944 / **.866** |
| sprint | .957 / .948 | .958 / .949 | .955 / .946 |
| attack | .964 / .856 | .965 / .861 | .964 / .859 |
| sneak | .999 / .985 | .999 / .985 | .999 / **.986** |
| yaw | .639 / .373 | .633 / .397 | .631 / **.416** |
| pitch | .789 / .436 | .777 / .453 | .776 / **.462** |
| slot | .947 / .402 | .940 / .399 | .942 / .406 |
| right | .907 / .591 | .908 / .612 | .911 / **.629** |
| inv_move | .998 / .202 | .999 / .404 | .999 / .357 |

在 `new` 子集上 v11 的 yaw macro-F1 0.435、right 0.620、jump 0.878、slot 0.394、pitch 0.460（v9：0.364/0.559/0.869/0.382/0.424）。

结论：v11 在三个子集上都是最低验证 loss，收益主要来自全量数据 + EMA/更长训练 + 延迟条件 + 辅助瞄准头；
yaw/pitch/right 三个最弱头的 macro-F1 提升最明显；move/slot 基本持平。绝对提升幅度不大（all −0.017 vs v9，
new −0.056 vs v9），属于“小幅但一致”的改进。

## 4. 延迟适配效果

`seq.eval_compare --delays 0,1,2,3`：把验证标签整体再平移 d 个 tick（模拟额外 d tick 的动作延迟）：

| 额外延迟 d | v10（无延迟条件） | **v11（延迟条件 + 随机延迟增广）** | 差值 |
|---:|---:|---:|---:|
| 0 | 2.7979 | **2.7789** | −0.019 |
| 1 | 2.9612 | **2.8090** | −0.152 |
| 2 | 3.2196 | **2.9215** | −0.298 |
| 3 | 3.4334 | **3.0184** | −0.415 |

- v10 在 d=1 时 loss 已明显恶化（+0.163），d=3 时 +0.636；v11 在 d=1 仅 +0.030，d=3 为 +0.240，
  且所有 d 下都优于 v10。推理延迟波动时把 `play_bot --delay` 设为 1/2/3 即可切换到对应档位的行为。

## 5. 推理延迟（详见 `docs/latency-analysis.md`）

- `play_bot` 改为 KV-cache 单步解码 + CPU 采样后：v11 `OnlinePolicy.step` CUDA 中位 **8.3 ms** / p90 15.5 ms
  （优化前 v10 整窗前向 30.3 / 37.2 ms）；CPU 中位 9.0 / p90 10.2 ms。单步解码与整窗前向 logits 最大误差 1e-5。
- 服务已用 v11 重启：PID 33024，`127.0.0.1:25598`，日志 `training/runs/neural_bot_live_v11.log`，
  obs 日志 `training/runs/neural_obs_v11.jsonl`（每行新增 `lat_ms`）。

## 6. 负结果（已保留为可选开关，最终未启用）

- `--factor-inv-move`：325 类 inv_move 头分解为 src(37)×dst(9) 乘积分布后无法表达 src/dst 相关性，
  叠加 325 类加权 CE，训练 loss 卡在 ~23、验证 loss ~4.6（同数据同配置无该开关为 ~2.86）。
- `--label-smoothing 0.03`：PyTorch 平滑项按目标类权重缩放，325 类 inv_move 头（36 个非零权重类、最高 4.3）
  被放大 ~1.6 倍（初始 CE 5.80→9.07），训练 loss 长期停在 21–23 不下降。最终训练未使用。

## 7. 关于开源模型

检索/评估了与 Minecraft 行为克隆相关的公开模型/代码：OpenAI VPT、STEVE-1、MineDojo/MineRL、
JARVIS-VLA、MineWorld、微软 `imitation_learning_in_modern_video_games` 等。它们要么是像素级
（128×128 画面 → 键盘/鼠标）、要么面向开放世界任务/视频生成，没有针对 1.21.11 1v1 PvP 的 20 Hz 结构化状态
（532 维 + 43 槽物品 token）与 10 个离散动作头的预训练权重；在单 tick <50 ms 的预算下引入视觉主干也不现实。
因此继续使用自研紧凑 Transformer（已吸收 Llama/Qwen 系 RMSNorm/RoPE/GQA/QK-Norm/SwiGLU、
ResFormer value residual、StreamingLLM attention sink 等开源设计），并在本轮加入延迟条件、辅助瞄准回归、
EMA 与全量数据重训。若未来要引入外部预训练，最可行的是用大规模录像做状态→动作自监督预训练再微调本头结构，
而不是直接套用像素级 VPT。

## 8. 使用与默认值

- `seq/play_bot.py` 默认 `--ckpt runs/seq_all_M2_v11.pt --class-weights runs/seq_all_M2_v11.cw.json`，
  新增 `--delay`（默认 0）。
- `recorder/run_policy.ps1` 默认权重同步切到 v11。
- 旧权重 `seq_all_M16_v9.pt` / `seq_all_M16L8_v10.pt` 保留，可通过 `--ckpt/--class-weights` 回退。
