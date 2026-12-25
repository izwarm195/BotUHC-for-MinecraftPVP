# 破盾状态特征 + M4 大模型重训（2026-12-22，v16）

## 1. 背景与动机

- 用户要求：① 检查眩晕破盾（axe shield-stun）录制完整性、推理是否正常；② 优化网络结构、倾向增加参数量；
  ③ 用现有数据重训。
- 审计结论见 `docs/stun-audit.md`：旧 532 维 state 丢弃了 `opp_blocking/opp_using`，盾冷却恒 0，模型看不到
  对手举盾与自身/对手 5 s 禁盾计时；线上 v15 破盾全靠 mod 的 `shield-break axe selected` 兜底，被打断后会
  立刻重按右键（冷却期内无效）。

## 2. 特征修复（STATE_DIM 532 → 536）

- `seq/features.py` 新增 `("stun", 4)` 组：`self_shield_cd`、`opp_shield_cd`、`opp_blocking`、`opp_using`。
- `seq/recorder_dataset.build_state`：新录制/线上用 `p.scd`（`ItemCooldownManager.getCooldownProgress` 精确值），
  旧录制按破盾签名推导；对手冷却按「自己持斧攻击沿 2 tick 内 + 对手 blocking/using 同时下降 + 距 ≤4.5」推导；
  支持 `stun_state` 跨 tick 连续（线上单 tick 与离线整段逐 tick 一致，误差 < 1e-6）。
- 录制 mod `pvprecorder` 与 `pvpbot1211` 的 `NeuralBridge` 均新增 `p.scd` 字段并重建部署（备份
  `*.bak-20261222-pre-scd`）；`play_bot` 传递 `stun_state` 并在 `neural_obs_*.jsonl` 记录
  `blocking/scd/opp_blocking/opp_using`。
- 测试：`seq.test_recorder_dataset` 新增 `test_stun_features`；`seq.test_seq` 15 项、`seq.test_opponent_dataset` 3 项全过。

## 3. 数据

- 快照 `training/recordings/seq/all_20261222/`（records + records_bot1 全量，2026-12-22 23:0x 转换，含新 stun 特征）：
  - 1,479 份可读录制 → **1,531 场 / 1,256,262 tick（全部 valid）**（v15 快照 1,433 场 / 1,164,481 tick；
    +98 场 / +91,781 tick，12-22 新录 98 场）。
  - 模式：盾斧 762 场（426,131 tick）/ BUHC 667 场（767,297 tick）/ 剑 102 场（62,834 tick）；Bot1 19 场 / 15,169 tick。
  - 服务器：cntier 937、cnpvp 410、mcbi 156、singleplayer 19、gordonhim 9；词表 151 项。
  - 划分：`split_episodes(val_frac=0.15, seed=0)` → **1,302 训练 / 229 验证**。
  - stun 特征覆盖：`self_cd>0.02` 247,969 tick（19.7%）、`opp_cd>0.02` 117,619（9.4%）、`opp_blocking` 185,417
    （14.8%）、`opp_using` 383,112（30.5%）；含对手举盾 1,369 场、含自身被破盾 1,238 场。

## 4. 网络结构（preset M4，26,084,277 参数，2.4× v15）

| 组件 | v15 (M2) | **v16 (M4)** |
|---|---|---|
| d_model | 384 | **512** |
| Transformer 层数 | 6 | **8** |
| 注意力头 (Q/KV) / head_dim | 16 / 4 / 24 | **16 / 4 / 32** |
| FFN | SwiGLU 8/3 | SwiGLU 8/3（随宽度 512→hidden 1408） |
| Q/K/V | 瓶颈 MLP（hidden 192） | 瓶颈 MLP（hidden 256） |
| 物品编码 | item_dim 64，8 个 attention-pool query | **item_dim 96，12 个 query** |
| 状态编码 | 单层 Linear(536→384) | **两层 MLP：536→768→512（SiLU）** |
| 其它 | RMSNorm、QK-Norm、RoPE、GQA、attention sink、value residual、tick/delay 条件、aux 瞄准头、EMA | 同左 |
| 参数量 | 10,847,859 | **26,084,277** |

- 设计思路：不是单纯堆层（v10 曾在 8 层 14.1M 上无收益），而是「加宽主干 + 加深深 1/3 + 提高物品/状态编码器
  容量」——破盾/举盾时机依赖 43 槽物品与 536 维状态里的细粒度组合（对手是否举盾、自身盾冷却、武器槽位、攻击条）。
- 实现：`seq/config.py` 新增 `state_hidden` 配置与 `M4` 预设；`seq/model.py` 在 `state_hidden>0` 时用两层 MLP
  替换线性 `state_proj`；`train_bc --preset` 支持 M4。KV-cache 增量解码与整窗前向 logits 误差 1.9e-8。
- 训练基准（batch 8 × chunk 64 × window 200，bf16）：GPU 步时 M2 53 ms → M4 83 ms，峰值显存 1.08→1.80 GB。

## 5. 训练（v16）

- 配置：与 v15 相同配方（lr 3e-4→3e-5 余弦、warmup 200、wd 0.1、dropout 0.15、class alpha 0.5、
  head weights 1×9 + inv_move 4、inv_move oversample 0.35 + permute、EMA 0.999、aux 0.1、
  delay-probs 0.7/0.2/0.07/0.03），步数 6000 → **8000**（更大模型 + 更多数据），eval-every 250。
- 命令（`training/` 下）：

```powershell
py -3.13 -u -m seq.train_bc --data "recordings/seq/all_20261222/*.npz" `
  --preset M4 --steps 8000 --batch 8 --chunk 64 --stride 4 --window 200 `
  --lr 3e-4 --min-lr 3e-5 --warmup 200 --weight-decay 0.1 --dropout 0.15 `
  --class-weight-alpha 0.5 --head-weights 1,1,1,1,1,1,1,1,1,4 `
  --inv-move-oversample 0.35 --inv-move-permute --ema-decay 0.999 --aux-weight 0.1 `
  --delay-probs 0.7,0.2,0.07,0.03 --eval-every 250 --eval-chunks 128 --amp --device cuda `
  --log-every 50 --out runs/seq_all_M4_v16.pt
```

- 结果：最优（也是最后）step **7000**，验证 loss **2.849**（128 个随机 chunk，EMA 权重），用时 1,752 s（29 min，
  期间游戏占用 GPU 时步时约 0.5 s，空闲约 0.15 s/step）。验证曲线 5.894(250) → 4.310(500) → 3.647(750) →
  3.433(1000) → 3.210(1750) → 3.054(3000) → 2.922(4500) → 2.867(6000) → **2.849(7000)**，全程下降。
- 权重：`training/runs/seq_all_M4_v16.pt`（104 MB）、`.cw.json`，日志 `training/runs/seq_all_M4_v16.log`。
- 训练器修复（首次运行在 step 4600 因 16 GB 内存不足 `MemoryError` 中断，未丢权重前教训）：
  - `train_bc` 把 chunk 描述符池在训练开始时构建一次并按模式分组，每步直接按模式轮询采样（原先每步重建
    ~30 万个 dict，既耗 ~0.2 s/step 又产生 ~100 MB 内存抖动）；`sampler.shifted_labels` 缓存改 int16。
  - 每次刷新最优验证 loss 时立刻原子写入 `--out`（`.tmp` + `os.replace`），进程中途崩溃也不丢最优权重。
  - 重训 7000 步一次通过（`chunk pool: 266,239 chunks, modes [(0, 13196), (1, 90343), (2, 162700)]`）。

## 6. 与 v15 的对比（同一新快照，非重叠 chunk 256，无类权重）

`seq.eval_compare --data "recordings/seq/all_20261222/*.npz" --ckpts runs/seq_all_M2_v15.pt,runs/seq_all_M4_v16.pt --exclude-summary recordings/seq/all_20261221b/summary.json --prev-summary recordings/seq/all_20261221b/summary.json --prev-data-dir recordings/seq/all_20261221b`

| 子集 | 场数 | 说明 | v15 (M2, 10.8M) | **v16 (M4, 26.1M)** | 差值 |
|---|---:|---|---:|---:|---:|
| all | 229 | v16 验证集全部（v15 训练时见过其中 85% 旧数据，对 v15 有利） | 2.7465 | **2.7274** | −0.019 |
| unseen | 139 | 不在 all_20261218 训练/验证集的 val 场 | 2.7333 | **2.7167** | −0.017 |
| new | 108 | 12-18 快照后新录的 val 场 | 2.7769 | **2.7577** | −0.019 |
| fresh | 16 | 12-22 新录、不在 all_20261221b 的 val 场（双方都未见过） | 2.6698 | **2.6054** | **−0.064** |
| prevval | 29 | 同时在 all_20261221b 验证集里的 val 场（双方都未训练过） | 3.0197 | **2.9883** | **−0.031** |

- 两个真正「双方都没见过」的公平子集（fresh 16 场、prevval 29 场）上 v16 都明显更低（−0.064 / −0.031），
  all/unseen/new 也一致更低（−0.017 ~ −0.019）。v16 在每一个子集上都优于 v15。
- `all` 分头 macro-F1（v15 → v16）：move .811→**.816**、attack .850→**.854**、yaw .423→**.425**、right .643→**.647**、
  inv_move .333→**.355**、pitch .474→.472、slot .401→.393、sneak .964→.961、jump .868→.867、sprint .946→.946；
  CE：move .416→.412、attack .084→.080、right .224→.217、yaw .980→.974、pitch .589→.588、inv_move .012→.012。
- 评测文件：`training/runs/eval_compare_v16.json` / `.log`。

## 7. 破盾条件化行为对比（`seq.audit_stun --model`，shield-axe 验证集 114 场 / 64,656 tick）

| 条件 | 指标 | 人类 | v15 | **v16** |
|---|---|---:|---:|---:|
| 破盾机会（对手举盾 & 持斧 & 距≤3.5 & 攻击条≥0.9 & 未使用物品，286 tick） | P(attack=1) 均值 / >0.5 比例 | 0.206 | 0.429 / 0.451 | **0.388 / 0.395** |
| 对手被破盾后的自由输出窗口（`opp_cd>0.02` & 近距 & 未使用，1,548 tick） | P(attack=1) 均值 / >0.5 比例 | 0.185 | 0.273 / 0.274 | **0.284 / 0.288** |
| 自身被破盾冷却中（`self_cd>0.05`，14,475 tick） | 右键按下率（人类实测 / 模型 argmax=press） | 0.0139 | 0.0285 | **0.0208** |
| 同上 | P(right=press) 均值 | — | 0.0672 | **0.0403** |
| 对手举盾全部 tick（13,283 tick） | P(attack=1) 均值 / >0.5 比例 | 0.078 | 0.148 / 0.141 | **0.136 / 0.133** |

- v16 在冷却期内无效重按右键的概率从 0.0285 降到 0.0208（−27%，更接近人类 0.0139），说明 `self_shield_cd`
  特征让模型学会「盾被打断后 5 s 内不要白按右键」。
- 破盾机会上模型攻击倾向从 0.429 降到 0.388，仍高于人类（0.206，注意攻击头是人类按住状态而非点击沿，
  且采样时会被 class weights 校准）；对手被破盾窗口的攻击倾向略升（0.273→0.284），更愿意趁禁盾输出。
- 审计文件：`training/runs/audit_stun_v15.json`、`training/runs/audit_stun_v16.json`。

## 8. 使用与默认值

- `seq/play_bot.py` 默认 `--ckpt runs/seq_all_M4_v16.pt --class-weights runs/seq_all_M4_v16.cw.json`；
  `recorder/run_policy.ps1` 默认权重同步切到 v16。
- 策略服务已重启加载 v16：PID 45172，`127.0.0.1:25598`，`--device cpu`（M4 单步 CPU 中位 13.0 ms / p90 14.7 ms，
  M2 为 8.1 / 9.4 ms，均远低于 50 ms tick），日志 `training/runs/neural_bot_live_v16.log`，obs
  `training/runs/neural_obs_v16.jsonl`（新增 `blocking/scd/opp_blocking/opp_using` 字段）。
- 旧权重 `seq_all_M2_v15.pt` / `.cw.json` 保留可回退；mods 备份 `pvprecorder-0.1.0.jar.bak-20261222-pre-scd`、
  `pvpbot1211-0.0.15-pvp1211.jar.bak-20261222-pre-scd`。
- 12-22 23:18 之后新录的录制（游戏已加载新 mod jar）自带精确 `p.scd`，下次转换快照时 `self_shield_cd` 直接取精确值。
