# 单人测试地图（圆形竞技场 + 三种 kit）

- 26.3：`versions/fabric-loader-0.19.5-26.3/saves/Bot/datapacks/bot_control/`
- 1.21.11：`versions/1.21.11-Fabric/saves/Bot/`（见文末「1.21.11 迁移」）
- 生成脚本：`singleplayer/build_test_map.py`（`--target 26.3|1.21.11`，可重跑以重建 mcfunction）

## 地图

- 圆形平台：圆心 `(-368, 246)`，半径 30（直径 60），地面 y=-61（站立 y=-60），`smooth_stone` 地面 + 抛光安山岩描边，上方清空到 y=-30。
- 边界：半径 30~31.5 的隐形屏障墙（高 4 格）。
- 出生点：玩家西端 `(-391.5, -60, 246.5)` 朝东（yaw -90）；Bot1 东端 `(-344.5, -60, 246.5)` 朝西（yaw 90），相距 47 格。
- 玩家起点身后（x=-395）三个命令方块 + 朝东按钮 + 朝东告示牌（正反面都有文字，rotation=12）：`剑 Sword` / `盾斧 Shield Axe` / `BUHC UHC`。
- 首次进入世界或 `/reload`：`#minecraft:load` 调用 `bot_control:load`，若计分板 `#built bot_arena` 不等于 3 则重建场地（版本 3 起圆心在 -368,246 并自动传送玩家到西端）。

## 规则（每次对局重置）

- 关闭生物生成与自然回血：`spawn_mobs`、`spawn_monsters`、`spawn_patrols`、`spawn_wandering_traders`、`spawn_phantoms`、`natural_health_regeneration` 全部 false。
- `clear_arena.mcfunction`：每场开局重铺地面、清空 y=-60..-30 内所有方块（水/岩浆/蛛网/火/木板/圆石等全部移除），重建 kit 控制台，并清除 45 格内非玩家实体（掉落物/箭/船/生物）；随后 `setup_*` 清效果/背包、只给一次 `instant_health` 回满血（不再给 saturation 持续回血）。
- 胜负：`tick.mcfunction` 监听 `deaths` 计分板；玩家或 Bot1 任一方死亡立即 `pvpbot neural Bot1 stop` 停止对局并广播结果。

## 三种 kit（与训练录制布局一致，快捷栏槽 0 为主武器）

- **剑**：快捷栏 0 钻石剑、1 铁剑；全套钻石甲；无盾。
- **盾斧**：快捷栏 0 钻石斧、1 钻石剑、2 弓、3 弩、8 箭×5；副手盾；全套钻石甲。
- **BUHC**：快捷栏 0 斧、1 剑、2 弓、3 弩、4 水桶、5 岩浆桶、6 金苹果×8、7 蜘蛛网×8、8 圆石×64；背包 12/13/14 水桶、17 箭×10、22 岩浆桶、28 钻石镐、31 金粒×2、35 樱花木板×64；副手盾；全套钻石甲。

## 开始一场对局

点击对应按钮，或聊天输入：

```
/function bot_control:duel_sword
/function bot_control:duel_shield_axe
/function bot_control:duel_buhc
```

`duel_*` 先停止旧对局并确保 Bot1 存在，2 tick 后 `setup_*` 执行清场、传送、发 kit（玩家选择器用 `@a[name=!Bot1]`，避免 scheduled function 的 `@p` 选中 Bot1）、`pvpbot neural Bot1 25598` + `pvpbot neural Bot1 reset`，模型窗口清空、对局 tick 输入归 0。

## Bot 皮肤

pvpbot26 的 `BotSkin.sync` 每个 tick 检查假玩家：把真实玩家的 `textures` 属性复制到 Bot1 的 GameProfile，并重新广播玩家信息包（remove + initialize），使 Bot1 显示和玩家相同的皮肤（需重启 26.3 加载新 jar）。

## 1.21.11 迁移

同一个地图/数据包/三种 kit 已迁移到 1.21.11 实例（与 26.3 版本共存，互不影响）：

- 存档：`versions/1.21.11-Fabric/saves/Bot/`（`build_test_map.py --target 1.21.11` 生成）。
  - `level.dat` 由脚本直接写出：DataVersion 4671 / 1.21.11、`DataPacks.Enabled` 含 `file/bot_control`、
    与 26.3 存档相同的超平坦（bedrock 1 + dirt 2 + grass 1，features/lakes=0，plains）、
    `spawn` 在 `(-368,-60,246)`，`game_rules` 直接写入 spawn_mobs/spawn_monsters/spawn_patrols/
    spawn_wandering_traders/spawn_phantoms/natural_health_regeneration=0、immediate_respawn=1，
    `DragonFight` 为默认空状态（1.21.11 codec 必填，缺了会整份 level.dat 读取失败）。
  - 数据包 `pack.mcmeta` 为 `min_format/max_format = [94, 1]`；1.21.11 的 gamerule 名同样是 snake_case，
    其余命令（`item replace`、`data merge block`、告示牌 `front_text`、预装填弩组件等）与 26.3 数据包一致。
  - 1.21.11 在 `#minecraft:load` 阶段关卡尚未就绪：load 里的 `fill/setblock` 会静默失败而 `scoreboard` 照常成功，
    所以 1.21.11 版本不在 load 里建场，改为 `tick.mcfunction` 第一条
    `execute unless score #built bot_arena matches 5 if entity @a[name=!Bot1] run function bot_control:arena_build`
    （BUILD_VERSION=5）：玩家进世界后的第一个 tick 建场、传送并写 `#built=5`。
- **录制开关（拉杆）**：玩家在控制台正后方（中间命令块西侧一格）挖掉的地面格 `(-397,-61,246)` 放置拉杆
  `minecraft:lever[face=floor,facing=east,powered=...]`，即嵌在凹槽里、贴在下层泥土上。
  - 数据包：`console_place.mcfunction` 末尾按 `#lever bot_arena` 放置拉杆（0=OFF / 1=ON）；
    `clear_arena.mcfunction` 开头先把拉杆的 `powered` 状态存进 `#lever bot_arena`（重铺地面会覆盖该格），
    再调用 `console_place` 还原，所以每次开局/死亡重置不会把拉杆复位。
  - mod（pvprecorder）：`config/pvprecorder.json` 的 `leverSwitch`（默认 true）与 `leverSwitchPos`
    （默认 `"-397,-61,246"`）。仅单人存档生效：拉杆 ON 时，`[Arena] <kit> 就绪：...` 聊天触发自动录制
    （`auto_<mode>_vs_Bot1`，`mode` 为 sword / shield_axe / buhc），`[Arena] 对局结束：...` 后约 1 秒自动停；
    拉杆保持 ON 则下一场继续自动录；对局中途打开拉杆会立刻开始录当前对局；拉杆 OFF 时立即停止正在进行的自动录制，
    且不再自动录新对局（Backspace 手动录制仍可用）。HUD 未录制时显示 `lever ON/OFF` 状态。
  - 需重启 1.21.11 客户端加载新版 pvprecorder jar；旧存档进入后 `#built=4 != 5` 会自动重建场地并放置拉杆。
- 模组（已放入 `versions/1.21.11-Fabric/mods/`，需重启 1.21.11 客户端加载）：
  - `fabric-carpet-1.21.11-1.4.194+v251223.jar`（假玩家 `/player <name> spawn ...` 与 action pack）。
  - `pvpbot1211-0.0.15-pvp1211.jar`：由 `D:\.minecraft\.research\BotUHC-for-MinecraftPVP\mods\bot\` 构建（Stepan1411/pvp-bot-fabric v0.0.15
    的精简英文重写：只保留 Carpet 假玩家生成/管理 + `NeuralBridge` 1.21.11 移植 + 皮肤同步 + 盾牌/暴击修复 +
    `/pvpbot spawn|adopt|neural|remove|removeall|list`，去掉规则 AI、阵营、kit、路径、统计与客户端网络包；
    构建：`./gradlew build --console=plain`，依赖见该目录 `gradle.properties`）。
    `NeuralBridge` 在合法的下落攻击（离地、下落、非冲刺、无失明/水/攀爬/载具、攻击蓄力 > 0.9）时把
    `fallDistance` 补到 1.0 再调用 `attack`，避免 Carpet 假玩家在服务端暴击判定里丢失下落距离而打不出暴击。
    当目标举盾且策略仍发出攻击时，如果主手不是斧且快捷栏里有斧，会临时切到斧再执行这次攻击（只覆盖这次攻击的
    武器选择，不改变策略的移动/时机）；策略的切槽头经常用剑砍盾，而剑永远不会禁用盾牌。
    `ShieldStunMixin` 对所有玩家（真实玩家和 Carpet 假玩家）实现 Paper 的
    `skip-vanilla-damage-tick-when-shield-blocked`：被盾完全格挡的攻击跳过该次伤害 tick（不赋受击无敌帧、
    不触发防御者击退），但 `getDamageBlockedAmount` 里的斧头盾冷却照常执行，因此即使目标处于无敌帧，斧头命中
    盾牌也会开始 5 秒破盾冷却；`ShieldAttackerKnockbackMixin` 去掉原版 `takeShieldHit` 对攻击者的盾反击退，
    但保留玩家覆写里的斧头盾冷却。之前外部的 `shieldstun-0.1.5+1.21.11.jar` 已改名为 `.disabled`（它不作用于
    Carpet 假玩家，且在无敌帧内会跳过斧头盾冷却，导致 bot 有时一直破不了盾）。
  - 观察 schema 与 26.3 NeuralBridge / pvprecorder 完全一致，Python 侧 `seq.play_bot`（端口 25598）无需改动。
- 验证：用 1.21.11 原版服务端（loom 缓存的 `minecraft-merged.jar` + 版本 json 库）加载本存档，
  level.dat 无 codec 报错、数据包全部函数解析通过（`pvpbot` 行除外），`arena_build` 在关卡就绪后执行
  命令方块/按钮/告示牌/地面/屏障全部就位（`execute if block ...` 全通过）。
- 使用：重启 1.21.11 → 单人游戏列表选 `Bot` → 进世界后自动建场并传送到西端 → 点身后三个按钮之一开打。
- Bot 皮肤（1.21.11 移植，`BotSkin` + `PlayerManagerMixin` + `PlayerEntityGameProfileMixin`）：
  把真实玩家的 `textures` 属性（必要时经 `server.getApiServices().sessionService().fetchProfile` 拉取并缓存）
  写进 Bot1 的 `GameProfile`（通过 `@Shadow @Final @Mutable gameProfile` 的 mixin 替换私有 final 字段，
  不再用 26.3 的字符串反射，因为 1.21.11 运行时字段名是 intermediary），并在 `onPlayerConnect` HEAD
  广播 ADD_PLAYER 之前应用，随后每 tick `BotSkin.sync` 再补发 PlayerRemove + ADD_PLAYER 刷新。
