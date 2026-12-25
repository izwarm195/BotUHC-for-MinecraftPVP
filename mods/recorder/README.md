# pvprecorder — 1.21.11 客户端对局录制 mod

录制部分只读取本机客户端状态与按键、写本地文件；可选的自动战斗（仅 `autoBattleAccounts` 中的 bot 账号）会通过本地 Python 策略服务驱动客户端，且这些对局不录制。

## 功能

- **自动录制只保留三种模式**：`sword`（剑）、`shield_axe`（盾斧）、`buhc`（BUHC）；其他模式只写日志不录音，手动录制不受限制
- **自动检测 mcbi.top 角斗场对局**：监听服务器聊天
  - 开始：`比赛开始!` + `A vs B` + `| 装备: UHC/盾斧/击剑` + `| 竞技场: ...`
  - 结束：`比赛结束` / `对局结束`（延迟约 1 秒停止，保留胜利者/时长与最后状态）
  - `匹配成功！对手: X | 模式: Y` 作为开赛前预信息
  - 团队决斗 / 队内训练：`团队决斗开始!` + `队伍1: X的队伍 (1人)` / `队伍2: ...` + `| 装备: ...` + `A的队伍 vs B的队伍`，以 `团队决斗结束` 结束；1 人队伍会映射回 `X` 本人作为对手/胜者（多人队伍保留队伍名，模型按最近玩家兜底）
- **自动检测 cntier.club 决斗**：监听服务器聊天
  - 开始：每一回合的 `Round N starts!` 都开启一个新的对局录制文件（同一场 BO5 的多个回合分别存成多个文件、各自 tick 从 0 重新计数）；该消息缺失时用 `After entering the arena...` 兜底
  - 回合：中间的 `✔ X is ready` 用于补全对手；`Round N [View inventory]` 结束当前回合录制（延迟约 1 秒停止）
  - 结束：终局比分 `A 3 – 2 B [View inventory]`（延迟约 1 秒停止）
  - 模式不通过聊天下发时，按背包识别 `Sword`（剑）、`Shield Axe`（盾斧）、`UHC`（BUHC，需同时满足 ≥2 个 UHC 特征物品：水桶/岩浆桶/蜘蛛网/钻石镐，避免 SMP 等带单个桶的套装被误判），以及带 mace/末地水晶的 `Mace`/`Crystal`；识别后写入 `match_update`
  - 决斗邀请 `Player X challenged you to a first-to-N <Kit> duel.` 会解析对手与 `<Kit>`（如 `Spear Mace` → `mace`，`ShieldlessSMP` → 原始名不自动录），并覆盖之前队列/上一场残留的 kit；上一场终局比分（`A 3 – 2 B [View inventory]`）后新一局不再继承旧 kit/mode（只有同一场 BO 的 Round 2+ 才继承）
  - `pvprecorder/cntier-chat.log` 会持续记录 CNTIER 的所有聊天行（带时间戳、转义换行），用于核对/扩展聊天解析
- **自动检测 CNPVP（cnpvp.top）决斗**：监听服务器聊天；MCPVP 等其他服务器不自动录制
  - 开始：`开始！`；`全员准备，立即开始` 不是每局都有，仅在出现时作为提前启动信号
  - 对手：`A 加入房间（0 队）` / `B 加入房间（1 队）`，只有自己加入过房间才开录
  - 结束：`对局结束`，`X 获胜` 记录胜利者；回合间 `下一回合将在` 也会结束当前回合录制，下一回合 `开始！`/`全员准备，立即开始` 开启新文件（tick 从 0 重新计数）
  - 装备：`已加入 uhc` / `已加入 盾斧` 等队列消息只作为 `kit` 兜底，`mode` 仍按背包识别（多个队列可同时加入，不能只看最后一条）
  - `pvprecorder/cnpvp-chat.log` 会持续记录 CNPVP 的所有聊天行（带时间戳、转义换行），用于核对/扩展聊天解析
- **自动检测 GordonHim（gordonhim.com）决斗**：监听服务器聊天；每个回合单独录制成一个文件
  - 邀请：`X 向你发送了 Axe/Sword/BUHC 决斗请求`，下一行是 `[点击同意]`；`Axe` 映射为 `shield_axe`
  - 回合开始：`比分`/`套装`/`对手` 计分板 → `你的对手是 X` → `回合将在 N 秒后开始` → `★ ... ★` 开始行；实际录制从 `★` 行开始
  - 回合结束：下个回合的 `比分` 块、`回合将在` 倒计时、`你获得了胜利`/`你在这场决斗落败`、`回合获胜/失败`，或 `正在传送至大厅` 都会关闭当前回合文件；bot 也会在该信号处停止
  - `pvprecorder/gordonhim-chat.log` 持续记录 GordonHim 的所有聊天行及点击按钮文本，便于后续核对解析
- **单人 Bot 测试地图拉杆开关**：`[Arena] <kit> 就绪：...` 视为开局、`[Arena] 对局结束：...` 视为结束（对手 `Bot1`，竞技场 `singleplayer_bot_arena`）。只有 `leverSwitchPos` 处（默认 `-397,-61,246`，控制台后方凹槽里的拉杆）的拉杆为 ON 时才自动录制；拉杆 OFF 时停止正在进行的自动录制且不录新对局；对局中途打开拉杆立即开始录当前对局。仅单人存档生效，多人服务器逻辑不变
- **Backspace 手动开始/停止录制**（默认绑定；可在按键设置里改）。不再绑定鼠标中键，原版中键选取方块恢复正常
  - 当录制键与 vanilla 选取方块同键时，mixin 会取消 `doItemPick`，避免误触改变快捷栏
- **HUD 左上角**：`AUTO REC [buhc] vs xxx  12s  240t  88KB` 或 `PVP REC: OFF (Backspace: start/stop)`；停止后显示 5 秒保存信息
- **配置**：`config/pvprecorder.json`
  - `autoRecordMatches`（默认 true）、`manualToggle`、`showHud`、`includeNearbyPlayers`、`recordChat`、`recordInventory`、`recordWorld`（默认 true，记录方块/地形）、`maxRecordSeconds`(900)、`recordDir`("pvprecorder/records")、`ffaHitTriggers`（默认 `"izwarm"`，被这些玩家击打后 bot 自动应战的 FFA 触发名单，逗号分隔，`*` 表示任意玩家）
  - `leverSwitch`（默认 true）、`leverSwitchPos`（默认 `"-397,-61,246"`，`x,y,z`；留空或 `leverSwitch=false` 关闭）：单人测试地图的拉杆录制开关，拉杆 `powered=true` 时自动录制与 Bot1 的对局

## 输出

- 目录：`<gameDir>/pvprecorder/records/<YYYYMMDD-HHMMSS>_<auto|manual>_<mode>_vs_<opponent>.jsonl.gz`
- **Bot1 单独存放**：单人测试地图（`singleplayer_bot_arena`）或对手名为 `Bot1` 的录像写到同级目录 `<gameDir>/pvprecorder/records_bot1/`，不进入人类对局训练集；转换训练数据时只读取 `records/`，Bot1 数据单独转换到 `training/recordings/seq/bot1/`。
- **一个文件只存一次对局（单回合/单场）**：新对局/新回合开始时自动关闭旧文件并新建文件，`t` 在新文件中从 0 重新计数；手动录制遇到新对局也会自动切文件。文件名冲突时追加 `_2`、`_3` 后缀
- `<gameDir>/pvprecorder/registries.json`：物品/状态效果 raw id → `minecraft:xxx` 映射（离线转换用）
- `<gameDir>/pvprecorder/status.json`：当前录制状态（供外部检查）

### 每行 JSON 格式（pvprecorder-v2）

- `{"type":"meta",...}`：文件头（self/server/source/mode/kit/opponent/arena/config）
- `{"type":"match_update",...}`：开赛后解析到对手/装备/竞技场时的增量更新
- 每 tick 一行：
  - `t` 录制内 tick 序号，`ts` 毫秒时间戳，`ping` 当前服务器延迟（ms，来自 tab list；单人 0；2026-12-19 起）
  - `p` 自身状态：`pos/vel/yaw/pitch/hp/abs/food/sat/atkbar/hurt/onground/sprint/sneak/using/useticks/hand/blocking/fire/lava/onfire/water/swim/air/fx`
  - `inv`：`ids/cnt/dmg` 长度 41（0-35 背包快捷栏+主背包，36 副手，37-40 盔甲），`sel` 选中槽；空位 `-1`
  - `blocks`（可选，`recordWorld`）：75 个 0/1，按玩家朝向的相对坐标 `3 层(y=-1,0,+1) × 5×5(f=-2..2, r=-2..2)`，1=非空气；与旧 `PvpBridge` 方块网格布局一致
  - `water` / `lava` / `cobweb`（可选，`recordWorld`）：与 `blocks` 同序的 75 个 0/1 掩码；空气为全 0，其他非空气方块只置 `blocks=1`，因此“其他方块”彼此等价
  - `terrain`（可选，`recordWorld`）：98 个数，前 49 个为 7×7 地表高度（相对脚部，扫描 y=+2..-5，空/火跳过），后 49 个为同序 7×7 熔岩标记；顺序为 `f=-3..3` 外层、`r=-3..3` 内层，与 seq 特征的 terrain 块一致
  - `ui`：`screen` 当前界面类名，`cursor_id/cursor_cnt` 鼠标持物
  - `in`：`f/b/l/r/jump/sprint/sneak/atk/use/atk_click/use_click/drop/swap/sel/yaw/pitch/dyaw/dpitch`（原始按键与视角增量；`drop`/`swap` 为 Q/F 键状态，2026-12-19 起）
  - `mouse`（可选）：该 tick 内捕获的鼠标原始事件 `[[t_us, button, action], ...]`；`t_us` 为录制开始后的微秒数，`button` 0=左键/1=右键/2=中键，`action` 1=按下/0=松开。双击（例如 2–6ms 内的两次左键）在这里表现为两个独立的按下事件
  - `near`：48 格内最多 3 名其他玩家的位置/速度/朝向/血量估计/手持物（`main`/`off` 物品 raw id）/`using`/`blocking`/`hurt` 受击计时等
  - `chat`（可选）：本 tick 收到的聊天文本
- `{"type":"end",...}`：结束原因/时长/tick 数/压缩字节数

### 训练注意（重要）

- **动作与观测错一拍**：tick 记录在 `END_CLIENT_TICK` 写入，`p` / `inv` / `blocks` 已是本 tick 动作执行后的状态，而 `in` / `mouse` 是本 tick 实际按下的输入。做行为克隆时必须错开：用 `state[t]` 配 `action[t+1]`（或 `state[t-1]` 配 `action[t]`），不能把同一 tick 的后状态直接配同 tick 动作。
- **界面/暂停/加载中的 tick 不能当正常对局**：`ui.screen != "none"` 时应从动作损失中剔除。目前已见到 `class_433`（GameMenuScreen）和 `class_3928`（LevelLoadingScreen）。`mouse` 在界面里也会记录，不能直接当攻击。
- **BUHC 开局可能看不见对手**：大图开局双方距离常超过客户端 48 格追踪范围，`near` 会为空 5–7 秒。转换时要有“对手不可见”标志，不要把空 `near` 当成对手在原点；`near` 也不保证下标 0 就是对手，应按名字匹配。
- **`near[].hp` 在 mcbi 上不可靠**：截至当前数据，对手 `hp` 只有 20.0 和 67.0 两种值，而自己的血量是连续变化的；67 明显不是 0–20 的真实血量。这可能是服务器自定义血量或客户端未同步，不能直接当对手血量标签/特征。需要确认服务器血量口径，或改用服务端/计分板血量；至少应同时记录 `max_hp` / `absorption`，否则先不要把该字段喂给模型。
- **每局末尾约 20 tick 是对局结束后的尾帧**：应在 `比赛结束` / `对局结束` 的聊天行处截断；`end` 行是约 1 秒后才写的。
- **BUHC 的背包取物动作**：当前 mcbi UHC 套装主要物品都在快捷栏，绝大多数 tick 的 `inv_move` 标签都是 0；截至 23:35 的 44 局里只有 4 局共 6 次背包→快捷栏换位（换水桶/金粒），`mouse` 事件通常也没有记录到对应点击（可能是键盘/滚轮操作），但可以由 `inv` 快照的 slot 差异推出 swap。要训练 `inv_move`，需要补录足够多的真实背包取物操作，或做类别加权/过采样，并在录制端考虑补槽位级点击事件；换位标签应落在“打开背包/发起交换”的 tick，而不是交换完成后的 tick，否则模型会在已经打开界面的状态下学习 `inv_move`。
- **胜负标签**：mcbi 的 `胜利者` 行在 `比赛结束` 之后，旧 v2 的 `end` 里可能没有 winner，但聊天原文里有；转换时可以从 `chat` 补出。新版录制已修复该解析。

### 版本与旧数据

- `pvprecorder-v2`（当前）才包含 `blocks` / `water` / `lava` / `cobweb` 和 `terrain`；`v1` 旧录像缺少这些字段。
- 旧 `v1` 录像仍可用于剑/盾斧的动作模仿（玩家、背包、输入、对手手持物都在），但**不能**用来训练带 BUHC 方块类型观察的模型；即使离线转换时把缺失字段补 0，水/岩浆/蛛网也都会变成未知/其他。
- 如果要训练 BUHC 的放水、放岩浆、放蜘蛛网等行为，请只用 `v2` 录像。

## 自动战斗（仅对配置的 bot 账号）

`config/pvprecorder.json` 新增：

```json
"autoBattleMatches": true,
"autoBattleAccounts": "izwarm_bot",
"autoBattleHost": "127.0.0.1",
"autoBattlePort": 25598,
"ffaHitTriggers": "izwarm"
```

- 只有当前登录名在 `autoBattleAccounts`（逗号分隔，不区分大小写）中且 `autoBattleMatches=true` 时才会自动战斗；其他账号（例如录制用的 `izwarm`）行为完全不变。
- 沿用 `MatchDetector` 的对局检测（含 mcbi 团队决斗/队内训练、GordonHim 决斗）：检测到 `sword` / `shield_axe` / `buhc` 开局后自动接管，对局结束时自动停止并释放所有按键；不支持的 kit 不接管。GordonHim 的 `[点击同意]` 会由 bot 自动点击（仅接受上述三种 kit，录制账号仍需手动同意）。
- **FFA 手动对战**：bot 账号用鼠标中键点击某个玩家即可开始对策略服务接管并把他作为对手（`opponent` 字段），再次中键停止；聊天检测到的正式决斗运行中不会响应中键停止。若被 `ffaHitTriggers` 中的玩家击打（默认 `izwarm`，可逗号分隔多个名字，`*` = 任意玩家），bot 也会自动对该玩家开始 FFA 对战；停止后再次被击打会重新开始。
- **目标锁定**：策略按 `obs.opponent` 名字严格匹配 `near`；指定目标不在 48 格追踪列表时按“对手不可见”处理，不再回退到最近的 `near[0]`。因此斗某个玩家时不会因为目标暂时离开而把旁边另一个玩家（例如 `izwarm`）当成对手锁定和攻击。
- 手动 FFA / 被击打触发只对 `autoBattleAccounts` 中的账号生效，且同样不录制。
- 客户端每个 tick 通过和录制相同的 `TickSampler` 生成完整观测（`p` / `inv` / `near` / `ui` 及地形方块，`obs` 协议），发给本地 Python 策略服务（`seq.play_bot`，默认端口 25598），收到 10 个动作头后按原版按键语义执行：
  - 移动/跳跃/疾跑/潜行：设置对应 `KeyBinding`；
  - 攻击：按 0→1 边沿触发一次 `attackKey`；右键：按 1/2 的按下/松开状态维护 `useKey`；
  - 视角：按 `YAW_BINS` / `PITCH_BINS` 增量改 yaw/pitch（在 tick 开头改，原版随后用新视角更新准星目标）；
  - 切快捷栏、背包换位（`inv_move` 用 `SWAP` 槽位点击宏）。
- **自动战斗期间不录制**：bot 账号的对局不会创建录制文件，自动录制被跳过；手动 Backspace 在对局被接管时无效；若接管前已有录制会话会以 `auto_battle` 原因关闭。`status.json` 不会出现这些对局。
- **窗口不需要保持聚焦**：按 ESC 打开暂停菜单（或窗口失焦后自动打开的暂停菜单）时自动战斗继续工作。移动/跳跃/潜行/视角/切槽/背包交换直接生效；左右键改由模组直接调用原版 `doAttack` / `doItemUse`，并保持原版的攻击冷却与物品使用冷却。其他界面（背包、聊天等）打开时仍会暂停输入。单人集成服务器打开 ESC 会暂停世界，这种情况无法继续（多人服务器不受影响）。
- HUD 第二行显示 `BOT FIGHT [...] ...`（正式决斗）或 `BOT FFA [...] ...`（手动/被击打触发），以及 `connected/waiting_python`；空闲时显示 `BOT: armed (...)`。

启动策略服务（本机 Python 3.13 + torch/CUDA）：

```powershell
cd D:\.minecraft\.research\BotUHC-for-MinecraftPVP\training
py -3.13 -u -m seq.play_bot --ckpt runs/seq_all_M16L8_v10.pt --class-weights runs/seq_all_M16L8_v10.cw.json --port 25598
```

或直接运行 `recorder/run_policy.ps1`。然后用 `izwarm_bot` 登录 1.21.11-Fabric，正常排队进入决斗即可。策略服务未启动时 HUD 显示 `waiting_python`，此时 bot 不会行动（也不会录制）。

## 构建

```bash
cd recorder
JAVA_HOME=<JDK21> ../pilot/gradle... # 或任意 Gradle 8.14
gradle build --offline
# 产物 build/libs/pvprecorder-0.1.0.jar -> 放入 versions/1.21.11-Fabric/mods/
```
