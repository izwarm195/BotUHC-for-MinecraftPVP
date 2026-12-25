# 对手视角数据可行性分析（`near` 观测 → 对手视角数据集，独立文件夹）

- 日期：2026-12-21
- 问题：录制里能否直接把对手的数据拿来训练（每场对局变两份 → 双倍数据量）？对手的数据一律放另一个文件夹。
- 结论：**不能"直接"当第二份自视角数据用**。录制模组只录本机客户端（`self` = izwarm）的输入/背包/效果/方块；对手只通过 `near` 列表被间接观测。据此重建的"对手视角轨迹"只有约 4 个动作头可靠、532 维状态里 408 维恒为 0，标签分布与人类自视角明显不同。已实现为独立数据集 `training/recordings/seq/opponent_20261221/`（只允许进训练集、绝不进验证集，也不混入 `all_*` 快照），并做了对照训练实验，见第 5 节。

## 1. 录制里对手到底有什么

`pvprecorder` 的 `near` 每 tick 最多 3 名 48 格内其他玩家，字段固定：

`name / uuid / pos(3) / vel(3) / yaw / pitch / dist / onground / sprint / sneak / using / blocking / hurt / hp / main / off / fire / onfire`

没有的：对手的按键输入（`in`/`mouse`）、41 槽背包（只有主/副手）、食物/饱和/攻击条/吸收/药水效果、`useticks`、自身周围 3×5×5 方块与 7×7 地形、ping、界面状态。

实测 400 份录制（363,758 tick）：对手出现在 `near` 的比例 **91.4%**（中位 91.8%），距离 <6 格占 61.7%；`hurt` 字段 2026-12-19 前的老录制缺失（318,457/332,457 有）。`near[].hp` 只在 cnpvp（0–20）可靠，mcbi/cntier 是 20/67 之类的服务器自定义值。

## 2. 动作标签可推断性（用 self 数据模拟"只通过 near 观测"）

把 self 自己的 `p` 当作 near 观测（无客户端插值，属**上界**），与真实 `in` 标签对比（150 份录制 / 141,861 tick）：

| 动作头 | 推断方式 | 与真值一致率 | 结论 |
|---|---|---|---|
| yaw / pitch | 相邻 tick `near.yaw/pitch` 差分 → 15/9 档 | 100%（无插值上界） | 可用，但对手视角受客户端 3 tick 实体插值平滑：dyaw 0 档占比 59.0%→38.7%，±1~6 档明显膨胀 |
| sneak | `near.sneak` | 100.0% | 可用 |
| right | `using/blocking` 边沿 | 分布 L1=0.029 | 可用 |
| sprint | `near.sprint`（isSprinting 标志） | 91.0% | **不用**：标志 48% 为真（双击 W 后持续），人类标签是按键状态 27% 为真，语义不同 → -1 |
| move | 速度投影到朝向系 | 9 类完全一致 50.6% | **不可用**（模型现在 move macro-F1 ~0.81）→ -1 |
| jump | `vel.y` 跳变 + 离地 | recall 0.34 / prec 0.47 | **不可用** → -1 |
| attack | 只能从 self 掉血/hurtTime 上升推"打中了" | 挥空/被盾挡完全不可见 | **不可用** → -1 |
| slot | 只看得到主手物品变化，不知道是哪个槽 | 无槽位索引 | **不可用** → -1 |
| inv_move | 完全不可见 | - | **不可用** → -1 |

## 3. 状态特征覆盖（532 维）

抽样 160 份人类/对手 npz（125,449 / 132,170 valid tick），逐维比较方差：

| 分组 | 维度 | 人类有变化维 | 对手有变化维 | 人类有变化但对手恒 0 |
|---|---:|---:|---:|---:|
| tick_self_opp | 41 | 38 | 35 | 3 |
| weapons | 6 | 6 | 6 | 0 |
| item_scalars | 67 | 34 | 23 | 11 |
| terrain | 98 | 98 | 0 | 98 |
| blocks | 75 | 75 | 0 | 75 |
| water | 75 | 75 | 0 | 75 |
| lava | 75 | 75 | 0 | 75 |
| cobweb | 75 | 71 | 0 | 71 |
| lag | 18 | 0 | 0 | 0 |
| round | 2 | 2 | 2 | 0 |
| **合计** | **532** | | | **408（76.7%）** |

对手视角可填的：位置/速度/朝向、受击/着地/潜行/举盾/使用/着火、主副手物品（43 槽 token 里只占 2 槽，其余 41 槽空）、原 self（现在是"对手"）的完整状态。不可填的：完整背包与箭/金苹果/方块/药水计数、食物/攻击条/吸收/效果、398 维环境方块、ping。对手不可见 tick 保持上一帧快照并 `valid=False`。

## 4. 实现（独立文件夹）

- 转换器：`training/seq/opponent_dataset.py`
  - `flip_ticks()` 把 `near` 里的对手改写成 `self`（`p`/`inv`/`near` 全部重写，原 self 变成 `near[0]`，名字取 `meta.self`），复用 `recorder_dataset.build_state/build_items`，环境维保持 0；`meta.mode`/分段沿用原录制（`find_segments` 用原 self 名），`value` 取反。
  - 动作标签按 `state[t] → action[t+1]` 同一拍对齐；只标 sneak / yaw / pitch / right 四个头，其余 -1；`aux` 取同一 yaw/pitch 差分（`train_bc` 的 aux 掩码由 attack 头改为 yaw 头，使对手 tick 也能监督 aux）。
  - 输出目录必须以 `opponent_` 开头（拒绝写进 `all_*`），词表直接复用人类快照的 `vocab.json`（物品 id 一致）。
  - CLI：`py -3.13 -u -m seq.opponent_dataset --records <records> --out recordings/seq/opponent_20261221 --mode all --include-env`
- 训练接入：`train_bc --opponent-data "recordings/seq/opponent_20261221/*.npz"`，**只拼进训练集**；`state_norm`、类权重在拼入前只用人方数据计算，验证集始终是纯人类 val（同一 `split_episodes(seed=0)`）。
- 测试：`python -m seq.test_opponent_dataset`（3 项：翻转字段/物品 token/标签与 aux、不可见 tick 掩码与快照保持、min_visible 过滤）。
- 当前数据（`records/` 人类对局，不含 `records_bot1/`；Bot1 视角等于模仿当前策略本身，不纳入）：
  - 1,367 份录制 → **1,409 场 / 1,146,252 tick（valid 1,097,748，95.8%）**；盾斧 722 场（94.9% 可见）、BUHC 615 场（96.3%）、剑 72 场（96.1%）。
  - 可监督 tick：sneak / yaw / pitch / right 各 1,096,299（95.6%）；move / jump / sprint / attack / slot / inv_move 均为 0（-1）。
  - 对手视角里模型能从 `prev_action` 的 6 个 -1 隐式分辨"这是对手样本"，但输入分布（408 维恒 0）仍与人类样本差异很大。
- 日志：`training/runs/convert_opponent_20261221.log`。

## 5. 对照实验（详见 `docs/seq-results-20261221-v15.md` 第 5 节）

- v15o = v15 同配方 + 每 2 份取 1 份对手场次（705 场 / 585,862 tick）只进训练集；同一份 215 场人类 val 上
  **每个评测点都更差**（step 250–2000 差值 +0.023 ~ +0.277，step 2000：3.222 vs v15 3.123），2000 步提前停止。
- 结论：对手视角数据**不能当"双倍数据"直接混入策略 BC**，默认模型仍用纯人类数据（v15）；
  该数据集保持独立、只作以后"对手行为预测"辅助头 / 对手建模的素材。
