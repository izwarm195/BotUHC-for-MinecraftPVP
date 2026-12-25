# 单人测试地图（圆形竞技场 + 三种 kit）

- 存档：`D:\.minecraft\versions\1.21.11-Fabric\saves\Bot/`
- 数据包：`saves/Bot/datapacks/bot_control/`
- 生成脚本：`tools/singleplayer/build_test_map.py`（可重跑以重建 mcfunction 与 level.dat）

## 地图

- 圆形平台：圆心 `(-368, 246)`，半径 30（直径 60），地面 y=-61（站立 y=-60），`smooth_stone` 地面 + 抛光安山岩描边，上方清空到 y=-30。
- 边界：半径 30~31.5 的隐形屏障墙（高 4 格）。
- 出生点：玩家西端 `(-391.5, -60, 246.5)` 朝东（yaw -90）；Bot1 东端 `(-344.5, -60, 246.5)` 朝西（yaw 90），相距 47 格。
- 玩家起点身后（x=-395）三个命令方块 + 朝东按钮 + 朝东告示牌（正反面都有文字，rotation=12）：`剑 Sword` / `盾斧 Shield Axe` / `BUHC UHC`。
- 建场：`level.dat` 由脚本直接写出（DataVersion 4671 / 1.21.11、`DataPacks.Enabled` 含 `file/bot_control`、
  超平坦 bedrock 1 + dirt 2 + grass 1、`spawn` 在 `(-368,-60,246)`、gamerule 直接写入）。1.21.11 在
  `#minecraft:load` 阶段关卡尚未就绪（`fill/setblock` 会静默失败），所以不在 load 里建场，而是
  `tick.mcfunction` 第一条
  `execute unless score #built bot_arena matches 5 if entity @a[name=!Bot1] run function bot_control:arena_build`
  （BUILD_VERSION=5）：玩家进世界后的第一个 tick 建场、传送并写 `#built=5`。

## 规则（每次对局重置）

- 关闭生物生成与自然回血：`spawn_mobs`、`spawn_monsters`、`spawn_patrols`、`spawn_wandering_traders`、`spawn_phantoms`、`natural_health_regeneration` 全部 false，`immediate_respawn` true。
- `clear_arena.mcfunction`：每场开局重铺地面、清空 y=-60..-30 内所有方块（水/岩浆/蛛网/火/木板/圆石等全部移除），重建 kit 控制台，并清除 45 格内非玩家实体（掉落物/箭/船/生物）；随后 `setup_*` 清效果/背包、只给一次 `instant_health` 回满血。
- 胜负：`tick.mcfunction` 监听 `deaths` 计分板；玩家或 Bot1 任一方死亡立即 `pvpbot neural Bot1 stop` 停止对局并广播结果，2 tick 后 `post_death_reset` 清场并把双方传回两端。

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

`duel_*` 先停止旧对局并确保 Bot1 存在（`execute unless entity @a[name=Bot1] at @a[name=!Bot1] run pvpbot spawn Bot1`），
2 tick 后 `setup_*` 执行清场、传送、发 kit（玩家选择器用 `@a[name=!Bot1]`，避免 scheduled function 的 `@p` 选中 Bot1）、
`pvpbot neural Bot1 25598` + `pvpbot neural Bot1 reset`，模型窗口清空、对局 tick 输入归 0。

## 录制开关（拉杆）

- 位置：控制台正后方（中间命令块西侧一格）凹槽里的地面格 `(-397,-61,246)`，拉杆
  `minecraft:lever[face=floor,facing=east,powered=...]`。
- 数据包：`console_place.mcfunction` 末尾按 `#lever bot_arena` 放置拉杆（0=OFF / 1=ON）；
  `clear_arena.mcfunction` 开头先把拉杆的 `powered` 状态存进 `#lever bot_arena`（重铺地面会覆盖该格），
  再调用 `console_place` 还原，所以每次开局/死亡重置不会把拉杆复位。
- pvprecorder：`config/pvprecorder.json` 的 `leverSwitch`（默认 true）与 `leverSwitchPos`（默认 `"-397,-61,246"`）。
  拉杆 ON 时，`[Arena] <kit> 就绪：...` 触发自动录制（`auto_<mode>_vs_Bot1`，写到 `pvprecorder/records_bot1/`），
  `[Arena] 对局结束：...` 后约 1 秒自动停；对局中途打开拉杆立即开始录当前对局，拉杆 OFF 立即停止且不再自动录新对局
  （Backspace 手动录制仍可用）。HUD 未录制时显示 `lever ON/OFF` 状态。

## 模组

放入 `versions/1.21.11-Fabric/mods/`（改动 jar 后需重启客户端）：

- `fabric-api-0.141.1+1.21.11` 与 `fabric-carpet-1.21.11-1.4.194+v251223.jar`（假玩家 `/player <name> spawn ...` 与 action pack）。
- `pvpbot1211-0.0.15-pvp1211.jar`：由 `mods/bot/` 构建（pvpbot：Carpet 假玩家管理 + `NeuralBridge` + 皮肤同步 +
  盾牌/暴击修复 + `/pvpbot spawn|adopt|neural|remove|removeall|list`）。
  - `NeuralBridge` 在合法的下落攻击（离地、下落、非冲刺、无失明/水/攀爬/载具、攻击蓄力 > 0.9）时把
    `fallDistance` 补到 1.0 再调用 `attack`，避免 Carpet 假玩家在服务端暴击判定里丢失下落距离而打不出暴击。
  - 当目标举盾且策略仍发出攻击时，如果主手不是斧且快捷栏里有斧，会临时切到斧再执行这次攻击。
  - `ShieldStunMixin` 对所有玩家（真实玩家和 Carpet 假玩家）实现 Paper 的
    `skip-vanilla-damage-tick-when-shield-blocked`：被盾完全格挡的攻击跳过该次伤害 tick（不赋受击无敌帧、
    不触发防御者击退），但 `getDamageBlockedAmount` 里的斧头盾冷却照常执行；`ShieldAttackerKnockbackMixin`
    去掉原版 `takeShieldHit` 对攻击者的盾反击退，但保留玩家覆写里的斧头盾冷却。
- `pvprecorder-0.1.0.jar`：由 `mods/recorder/` 构建（录制 + 自动录制开关，见 `mods/recorder/README.md`）。
- 观察 schema 与 pvprecorder 一致，Python 侧 `seq.play_bot`（端口 25598）无需改动。

## Bot 皮肤

`BotSkin` + `PlayerManagerMixin` + `PlayerEntityGameProfileMixin`：把真实玩家的 `textures` 属性（必要时经
`server.getApiServices().sessionService().fetchProfile` 拉取并缓存）写进 Bot1 的 `GameProfile`
（通过 `@Shadow @Final @Mutable gameProfile` 的 mixin 替换私有 final 字段），并在 `onPlayerConnect` HEAD
广播 ADD_PLAYER 之前应用，随后每 tick `BotSkin.sync` 再补发 PlayerRemove + ADD_PLAYER 刷新。

## 使用

重启 1.21.11 → 单人游戏列表选 `Bot` → 进世界后自动建场并传送到西端 → 点身后三个按钮之一开打。
