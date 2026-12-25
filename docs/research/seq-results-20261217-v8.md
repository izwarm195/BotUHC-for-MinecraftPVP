# 2026-12-17/18：掐掉开局等待 + KQV 小型 MLP + 16 注意力头（v8）

## 1. 录制 mod（pvprecorder）优化

- cntier 以前在 `After entering the arena` 或 `Round N starts!` 就直接开始录，导致把 ready-up / 倒计时等待录进第 1 回合（首回合没有 `Round 1 starts!`）和后续回合开头。
- 现在 `MatchDetector` 在 cntier 上只把这些消息当作“进入本回合的准备阶段”：
  - `Round N starts!` / `After entering the arena` 只 arm，不产生 START；
  - 记录双方 `X is ready`；本地与对手都 ready 的 tick 才发 START，录制文件从这个 tick 的 `t=0` 开始；
  - 对手 ready 行一直不来时，由客户端 tick 轮询在本地 ready 后 15 s 兜底开始；
  - 回合结束/断开时清理未完成的准备状态。
- 重新构建并部署 `pvprecorder-0.1.0.jar`（73,958 B，SHA256 `43566C58…CB78`）；旧版备份为 `pvprecorder-0.1.0.jar.bak-20261217-pre-readytrim`。需重启 1.21.11 客户端生效。

## 2. 数据：旧录制也掐掉等待

- `seq/recorder_dataset.py` 的 `find_segments` 同步修改：
  - cntier 首回合以“双方都 ready 的后一个 tick”为起点（旧录像从 arena entry 开始）；
  - `Round N starts!` 之后也等待双方 ready；只有本地 ready 时 30 s 超时或回合结束兜底；
  - 每次切出的单对局 `tick` 仍从 0 重新计数（`np.arange(m)`），截头后首个 token 的 tick 一定是 0。
- `--records` 支持逗号分隔多个目录。
- 新数据集：`training/recordings/seq/all_20261217_trim/`
  - 来源：`records`（424 个）+ `records_bot1`（10 个），共 434 个录制 → **490 局 / 365,024 tick（全部 valid）**；2 个录制无可用段被跳过；
  - 模式：盾斧 281 局、BUHC 167 局、剑 42 局；
  - 服务器：cntier 230、cnpvp 165、mcbi 85、singleplayer 10；
  - 与旧 `all_no_bot1_20261217` 共有的对局中，42 局因掐头变短，共减少 1,956 tick。
- 注释：`records_backup_pre_repair` 是修复前的旧副本，未纳入训练。

## 3. 模型

- `SeqConfig` 新增 `qkv_mlp`、`qkv_mlp_ratio`；`SeqBlock` 的 Q/K/V 从 `Linear` 改为两层小 MLP（SiLU，默认瓶颈宽度 `0.5*d_model`，向上取 64 的倍数）。
- 注意力头继续增加：预设 `S=16`、`M=16`（KV=4）、`L=32`（KV=8）。M 的 head_dim 由 32 变为 24；旧 checkpoint 缺 `qkv_mlp` 字段时自动按线性投影加载，兼容旧权重。
- 新 M 参数量：**10,828,913**（v7 为 10,312,889）。

## 4. 训练（拿全部数据）

- 从零训练，M 预设：
  - `window=200`，`chunk=64`，`stride=4`，`batch=8`；
  - 3000 步，lr `3e-4 → 3e-5` 余弦，warmup 200，wd 0.1，dropout 0.15，bf16；
  - `--class-weight-alpha 0.5`，`--head-weights 1,1,1,1,1,1,1,1,1,4`，`--inv-move-oversample 0.35 --inv-move-permute`；
  - 按对局分层 85/15，seed 0 → 验证集 73 局 / 51,846 tick。
- 权重：`training/runs/seq_all_M16_v8.pt`；配套 `seq_all_M16_v8.cw.json`、日志 `seq_all_M16_v8.log`、评估 `seq_all_M16_v8_eval.txt`。
- 最优验证 step 3000，val loss **2.615**（v7 为 2.770，但验证集不同，仅作趋势参考）；分模式：剑 2.695、盾斧 2.449、BUHC 3.083。

## 5. 验证集分头结果（73 局 / 51,773 tick）

| 头 | top-1 | majority | macro-F1 |
|---|---:|---:|---:|
| move | 0.891 | 0.359 | 0.805 |
| jump | 0.943 | 0.885 | 0.868 |
| sprint | 0.962 | 0.748 | 0.949 |
| attack | 0.961 | 0.940 | 0.853 |
| sneak | 0.999 | 0.985 | 0.977 |
| yaw | 0.647 | 0.605 | 0.391（±1 档 91.8%） |
| pitch | 0.786 | 0.774 | 0.429（±1 档 97.7%） |
| slot | 0.951 | 0.982 | 0.352 |
| right | 0.917 | 0.948 | 0.593 |
| inv_move | 0.999 | 0.999 | 0.388 |

## 6. 使用

- `seq/play_bot.py` 与 `recorder/run_policy.ps1` 的默认权重已切到 `seq_all_M16_v8`。
- 已运行的旧策略服务不会自动切权重，需要重启后才会加载 v8。
