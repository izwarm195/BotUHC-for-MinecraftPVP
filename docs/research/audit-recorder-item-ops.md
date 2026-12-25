# 录制 mod 物品操作准确性审计（2026-12-19）

对象：`recorder/`（pvprecorder 0.1.0，1.21.11 Fabric 客户端 mod）+ `training/seq/recorder_dataset.py` 标注。
样本：`versions/1.21.11-Fabric/pvprecorder/records/` + `records_bot1/` 全部可读录制，
审计时 **770 份录制 / 683,337 tick**（审计脚本 `training/seq/audit_recorder.py`，可重复运行）。

## 结论（先看这个）

- 模型实际使用的 10 个动作头（move/jump/sprint/attack/sneak/yaw/pitch/slot/right/inv_move）
  在 68 万 tick 上的录制是**准确、可对齐**的：
  - 右键/举盾/进食/放水/拉弓：按键边沿 + 原始鼠标事件双通道，0 条漏标（除下述 UI 关闭相邻 tick）；
  - 左键点击：含 898 次"单 tick 内按下又松开"的快速点击，全部通过 `ClickRecorder` 的鼠标原始事件补回；
  - 切槽：14,999 次 `sel` 变化全部有 slot 标签（UI 打开期间 4 次除外，按设计置为中性）；
  - 背包换物：UI 内 207 次真实交换全部有 inv_move 标签，另有 1,700+ 条 UI 预交换 tick 回填。
- 发现的**不准确/缺失**集中在"当前动作空间表达不了"或"极少见"的操作（见第 3 节），
  对盾斧模式基本无影响；对 BUHC 的副手/盔甲/丢弃操作是盲区。
- 本次同时给录制 mod 补了 3 个诊断字段（向后兼容，不影响旧数据）：`ping`、`in.drop`、`in.swap`。

## 1. 物品操作在录制里的字段

每个 tick 行（`TickSampler.build`，tick 结束采样）记录：

| 字段 | 含义 |
|---|---|
| `in.atk / use / atk_click / use_click` | 键状态（采样时刻）+ 上升沿 |
| `in.sel / yaw / pitch / dyaw / dpitch` | 快捷栏选中、朝向、本 tick 变化 |
| `mouse` | GLFW 原始鼠标按键事件 `[t_us, button, action]`（`ClickRecorder`，亚 tick 精度） |
| `inv.ids/cnt/dmg/sel` | 41 格背包（0-35 主背包+快捷栏、36 副手、37-40 盔甲） |
| `ui.screen / cursor_id / cursor_cnt` | 当前界面类名、光标上物品 |
| `p.using / useticks / blocking / hand` | 物品使用/格挡状态、已使用 tick 数、使用手 |
| `near[]`（对手） | `using / blocking / main / off / hurt / hp / ...` |

标注端（`recorder_dataset.py`）：
- `right`（3 类）：1=按下、2=松开、0=保持/无。来源 `use_click` + 鼠标 button 1 事件；
  单 tick 点击（press+release 同 tick）在下一 tick 自动补一个 2。
- `attack`（2 类）：按住状态（`atk` 或 `atk_click` 或本 tick 有 button 0 按下）。
- `slot`（10 类）：`sel` 变化 → `cur_sel+1`。
- `inv_move`（325 类）：相邻 tick 背包 diff → 精确交换（`a_src==b_dst && a_dst==b_src`）或拖拽/连锁移动回退；
  光标持有物品的中间 tick 标 -1（忽略）；同一界面访问内交换前的 tick 回填同一 swap code。
- UI 打开（`ui_i or ui_j`）的 tick：其余 9 头填中性动作，只监督 inv_move。

## 2. 实测统计（770 录制 / 683,337 tick）

```
按键/鼠标
  in_use_held          235,439      in_use_click        19,909
  in_atk_held           38,152      in_atk_click        15,838
  mouse_b1_press        19,701      mouse_b0_press      17,086
  sub_tick_right_click      48      单 tick 内右击（按键采样看不到，仅 mouse 事件可见）
  sub_tick_left_click      898      单 tick 内左击（同上，已由 mouse 事件补标）
  multi_b0_press_tick      530      同 tick 内多次左键按下（双击被折叠成 1 次 attack=1）
  right_press_unlabeled    149      全部是"上一 tick 界面刚关闭"的 tick（转换按 UI tick 置中性，见 3.4）
  attack_press_unlabeled     0
快捷栏
  sel_changes           14,999      slot_labeled        14,995（其余 4 次在 UI 内）
背包（无 UI 打开时，noworld）
  inv_changes           11,718
    hot_cnt:*（消耗/放置）  cobblestone 2659、arrow 1065、golden_apple 798、cobweb 754、
                          experience_bottle 126、oak_planks 20 ...  → 全部是右键 use 的结果
    hot_id:water_bucket->bucket 1294 / bucket->water_bucket 1219 / lava_bucket 590/510 → 桶操作（右键）
    hot_cnt:arrow / inv_cnt:arrow 1791 → 射箭消耗
    offhand 变化 712（white_wool/firework 等：副手物品被使用消耗）
    armor 变化 288、backpack 变化 1429（多为拾取、箭矢消耗、回合重置/死亡清包）
    这些变化均由 right 头 + 物品 token 体现，不是独立动作，无需额外标签。
背包（UI 打开时）
  inv_changes_ui           359
    labeled                207（真实交换/拖拽完成 tick）
    unlabeled              152：光标拖拽中间 tick（标 -1，设计如此）、穿脱盔甲 35、
                          背包内部移动 86、副手 11、丢弃物品（如 lapis_lazuli->None）等
光标持有物品          596 tick
```

## 3. 不准确 / 缺失项（按影响排序）

1. **背包界面内的细粒度操作无法表达**：只记录 `ui.screen`、光标物品和 tick 末背包快照，
   不记录光标坐标、点击的槽位、按键（数字键/Shift/Q）。因此：
   - 拖拽：中间 tick 标 -1，只在光标清空那一 tick 给出"净交换"标签（合理）；
   - 背包↔背包移动、拆分堆叠、穿脱盔甲、丢弃物品：没有对应动作头，只能从背包变化间接看到，标签为 0；
   - 真实交换被压缩成 `src(0-35) → dst(0-8)` 原子交换宏，多步操作会被近似。
   - 影响：盾斧/剑几乎不用背包界面；BUHC 的换水、补方块已覆盖（精确交换 + 回退）。
2. **副手槽不在 inv_move 动作空间内**（`src` 只到 35、`dst` 只到 8），F 键副手交换（`in.swap`）
   之前也没有记录，只能从 `inv[36]` 变化看出（无 UI 时 712 tick，其中多为副手消耗而非交换）。
   盾斧 kit 的盾固定副手，影响为 0；BUHC 的副手图腾/盾切换是盲区。本次已加 `in.swap` 字段便于后续统计。
3. **丢弃键（Q）** 之前未记录（`in.drop` 本次已加）。丢弃表现为快捷栏/背包数量减少或消失，
   会被 `inv_move=0` 且 `right=0` 的 tick 看到，但没有动作标签。
4. **UI 关闭相邻 tick 被置中性**：`convert_record` 用 `ui_i or ui_j` 判断，导致"上一 tick 界面打开、
   本 tick 已关闭"的 147 次右键（多为点关闭按钮）被正确清零，但也同时清掉了该 tick 的移动/视角标签。
   占 0.02%，保守起见保持现状（若要修，只应在 `ui_j` 打开时置中性）。
5. **同 tick 多次点击被折叠**：530 tick 内有 ≥2 次左键按下，标签仍只是一个 `attack=1`（按住语义）。
   原版客户端按住左键不会自动连击（只在按下沿 doAttack），所以按住语义与游戏一致；
   但"极快双击"在训练里不可区分。
6. **`use` 的按键边沿采样在 tick 末**：若玩家把右键改绑到键盘，单 tick 内的点击不会进入 `mouse` 事件，
   `use_click` 也可能漏；默认鼠标右键绑定下无影响（48 次单 tick 右击全部由 mouse 事件补回）。
7. **界面类名是 intermediary 名**（生产环境 `class_490` 等），只用于 `!= "none"` 判断，无影响。

## 4. 本次改动

- `recorder/.../TickSampler.java`：
  - 新增顶层 `ping`（`PlayerListEntry.getLatency()`，单人 0）——用于服务器延迟分析/训练适配；
  - `in` 新增 `drop`（`dropKey`）、`swap`（`swapHandsKey`）两个键状态，便于后续审计丢弃/副手交换。
  - 已 `gradlew build --offline` 重建 `recorder/build/libs/pvprecorder-0.1.0.jar`（74,262 B），
    通过 `deploy_recorder_ping.ps1` 在游戏退出后替换到 `mods/`（重启 1.21.11 生效）。
- 新增 `training/seq/audit_recorder.py`（本报告的复现脚本）。

## 5. 复现

```powershell
cd training
py -3.13 -m seq.audit_recorder --records "D:/.../pvprecorder/records,D:/.../pvprecorder/records_bot1"
```
