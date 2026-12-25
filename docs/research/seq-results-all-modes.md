# 全模式序列模型 BC 训练结果（2026-12-16）

## 数据（按单一对局切分）

- 来源：`versions/1.21.11-Fabric/pvprecorder/records/*.jsonl.gz`（pvprecorder-v1/v2，1.21.11 客户端录制）。
- 切分：一次录制包含多场对局时（cntier 多回合、cnpvp 多回合、手动跨场）拆成多个独立 `.npz`，每个文件只含一场对局，`seg` 恒 0，`tick` 在该对局内从 0 重新计数；录制 mod 同步改为每场/每回合自动切新文件、文件内 `t` 从 0 开始。
- 规模：**217 个可读录制 -> 273 个单对局文件 / 202,689 tick（有效 200,530）**，23 个多对局录制被拆分；跳过 1 个未写完 gzip、2 个无有效段录制。
- 模式分布：盾斧 174 场 / 89,345 tick；BUHC 79 场 / 100,899 tick；剑 20 场 / 12,445 tick。服务器：cntier 139、cnpvp 70、mcbi 64。
- 特征：532 维状态（全模式 `--include-env` 读取 v2 录制的 398 维环境方块；v1 旧录制该块为 0）+ 43 槽物品 token + 显式对局 `tick` 输入。
- 词表：`recordings/seq/all/vocab.json` 共 111 项（含 cherry_planks、gold_nugget 等 BUHC 物品），已写入 checkpoint。
- 标签分布：`inv_move` 非零仅 1 个 tick（BUHC 数据几乎不含背包换位，模型基本输出 0）；其余动作头分布与旧盾斧数据相近，BUHC 的放水/岩浆/蜘蛛网/金苹果等由物品 token 与状态特征表达。

## 训练配置

- 模型：`SeqPolicyNet` 预设 M：**d_model 384 / 6 层 / 12 查询头 / 4 KV 头（head_dim 32）/ item_dim 64**，参数 10,312,889。
- 上下文：**window = 200 tick（10 秒 @20Hz）**；对局 tick 作为独立 2 维特征投影进融合层。
- 划分：按对局分层 85/15（seed 0）→ 训练 232 场 / 验证 41 场（29,618 tick）；每 batch 在三种模式间轮询均衡。
- 采样与优化：chunk 64、stride 4、batch 8；`--class-weight-alpha 0.5`；dropout 0.15；wd 0.1；lr 3e-4 → 3e-5 余弦，warmup 200；bf16；2500 步，取最优验证权重（step 2000，val loss 2.846）。
- 权重/日志：`training/runs/seq_all_M.pt`、`seq_all_M.cw.json`（采样校准用类权重）、`seq_all_M.log`、`seq_all_M_eval.txt`。

## 验证集分头结果（41 场 / 29,618 tick）

| 头 | top-1 | majority | macro-F1 | 备注 |
|---|---|---|---|---|
| move (9) | 0.873 | 0.334 | 0.798 | |
| jump (2) | 0.941 | 0.889 | 0.858 | class1 P 0.703 / R 0.801 / F1 0.749 |
| sprint (2) | 0.956 | 0.706 | 0.947 | class1 F1 0.924 |
| attack (2) | 0.961 | 0.942 | 0.852 | class1 P 0.617 / R 0.879 / F1 0.725 |
| sneak (2) | 0.999 | 0.984 | 0.985 | class1 F1 0.970 |
| yaw (15) | 0.615 | 0.573 | 0.364 | 平均档位误差 0.54，89.6% 在 ±1 档内 |
| pitch (9) | 0.765 | 0.755 | 0.418 | 平均档位误差 0.27，97.4% 在 ±1 档内 |
| slot (10) | 0.939 | 0.976 | 0.385 | 切槽类 R 0.49–0.75、P 0.11–0.31 |
| right (3) | 0.892 | 0.941 | 0.577 | 按下 P 0.286/R 0.586；松开 P 0.299/R 0.631 |
| inv_move (325) | 1.000 | 1.000 | 0.500 | 全预测 0（验证集仅 1 个非零标签） |

分模式验证 loss（未加权）：剑 2.815、盾斧 2.467、BUHC 3.168。

## 观察

- 三模式混合训练后整体指标与旧单模式盾斧模型接近（move 0.888→0.873，attack 0.956→0.961，sneak 0.997→0.999，right macro-F1 0.522→0.577），盾斧验证 loss 2.467 优于旧模型 2.609；BUHC 因环境/物品组合更多样 loss 最高（3.168）。
- 10 秒上下文 + 12 头 + 对局 tick 输入使单步训练成本从 ~0.1s 升到 ~0.12s（chunk 64 前接 199 上下文，T≈263），2500 步约 5 分钟（RTX 5060，bf16）。
- yaw/pitch 与 slot 的精确率仍偏低（人类微调/切槽噪声大，类权重导致过触发），闭环用 `seq_all_M.cw.json` 做概率校准。
- 尚未做本地闭环评测；下一步在 26.3 测试地图用三套 kit 做闭环观察。

## 文件

- 转换器：`training/seq/recorder_dataset.py`（单测 `training/seq/test_recorder_dataset.py`）
- 模型/训练/评估：`training/seq/{config,model,features,sampler,train_bc,eval_bc,play_bot}.py`
- 数据：`training/recordings/seq/all/`（.gitignore 忽略）
- 权重/日志：`training/runs/seq_all_M.pt` / `.cw.json` / `.log` / `_eval.txt`

## 更新（22:10）：背包换水标签修复 + inv_move 头训练（v6）

### 数据修复

- 问题：旧转换器把所有 `ui.screen != "none"` 的 tick 置 `valid=False` 并把前一行标签置 -1，导致打开背包时发生的换水（悬停水桶按 R=hotbar.5 单 tick 交换、鼠标拖拽多 tick）全部丢失；旧数据 `inv_move` 非零仅 1 个 tick。
- 修复（`seq/recorder_dataset.py`）：
  - `inv_move_labels()`：直接交换（相邻 tick 背包差分，含移入快捷栏回退）；光标拖拽按整个 episode 净交换记在光标清空 tick，中间 tick 置 -1；同一界面访问内换前背包未变的 tick 回填同一 swap code。
  - UI tick 保持 `valid=True`，前 9 个头填中性动作，第 10 个头按上述标签监督；`test_recorder_dataset.py` 新增 `inv_move_labels` 用例（单 tick 悬停按 R 交换、多 tick 鼠标拖拽、UI tick 入数据集）。
- 重生成 `recordings/seq/all`：236 个录制 → 292 局 / 217,453 tick（全部 valid）；`inv_move` 非零 **502 个 tick**（15 种 code，全在 BUHC；最多 `(13,4)` 背包水桶→快捷栏空桶 124 次）。

### 训练（v6）

- 配置同 v0（M 预设、window 200、chunk 64、stride 4、batch 8、class alpha 0.5、dropout 0.15、wd 0.1、bf16、2500 步），新增：
  - `--head-weights 1,1,1,1,1,1,1,1,1,4`（inv_move 头权重 4）；
  - `--inv-move-oversample 0.35`（每个 batch 以 0.35 概率把一个 chunk 换成含 swap 的 chunk，39 个）；
  - `--inv-move-permute`（对换入的 swap chunk 随机置换背包槽 9–35 并重映射标签，逼模型读槽位 token 而非背固定槽号；`train_bc.py` 中 `permute_backpack()`）。
- 中间实验：v2（仅数据修复）train 41/45、val 0/5；v3/v4（加权/过采样）过拟合更重；v5（加置换）train 18/45、val 0/5；v6（加换前 tick 回填，正样本 502）后泛化成功。
- 最终权重：`training/runs/seq_all_M_v6.pt`、`seq_all_M_v6.cw.json`、日志 `seq_all_M_v6.log`、评估 `seq_all_M_v6_eval.txt`；`play_bot.py` 默认已切到 v6 并重启。

### 验证结果（44 场 / 33,309 tick）

- 整体 val loss **2.591**（旧 2.846）；分模式：剑 2.731、盾斧 2.600、BUHC 2.711（旧 3.168）。
- 分头：move 0.888/macroF1 0.810，jump 0.936/0.841，sprint 0.957/0.948，attack 0.961/0.845，sneak 0.999/0.983，yaw 0.626/0.364，pitch 0.788/0.436，slot 0.957/0.392，right 0.910/0.579，inv_move macroF1 **0.786**（8 个非零标签中 6 个 top-1 正确，p≈0.82–0.85；33k 无交换 tick 误报 10 个）。
- 局限：模型只在“站定 + 快捷栏空桶 + 背包有水桶”时预测换水（人类开背包时无法移动，数据中正样本均为静止），移动中概率≈0；训练数据中人类在着火时大多未换水（137 行着火+可换状态里仅 7 行标为换水），所以“着火即换”的触发还不够强，需要更多此类录制。
