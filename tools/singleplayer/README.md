# 单人测试地图（1.21.11，圆形竞技场 + 三种 kit）

用于在单人存档里和神经网络 Bot1 对打 / 录制对局。

## 文件

- `build_test_map.py`：生成 `D:\.minecraft\versions\1.21.11-Fabric\saves\Bot\` 的存档 `level.dat` 与数据包 `bot_control`（可重复运行，覆盖重建 mcfunction）。
- `tools/nbtread.py`、`tools/scan_blocks.py`：读写 NBT / 扫描存档方块的小工具。
- 本文档：地图与数据包说明。

## 使用

1. 确认策略服务在跑（`training/` 下 `py -3.13 -m seq.play_bot --port 25598 ...` 或 `training/run_policy.ps1`）。
2. 需要重启过 1.21.11 客户端并已把 `mods/bot`（pvpbot1211）和 `mods/recorder`（pvprecorder）的 jar 放进
   `versions\1.21.11-Fabric\mods\`，另外需要 Fabric API 与 Carpet 1.21.11。
3. 重建地图（可选，首次或改了脚本后）：`py -3.13 tools/singleplayer/build_test_map.py`。
4. 单人游戏列表选 `Bot` 进入：第一个 tick 自动建场并把玩家传到西端。
5. 转身面对身后三个按钮（剑 / 盾斧 / BUHC），右键一个开始对局；任一方死亡自动停局并清场。
6. 控制台后方凹槽里的拉杆是录制开关（ON 时 pvprecorder 自动把每场对局录到 `pvprecorder/records_bot1/`）。

也可以直接聊天输入 `/function bot_control:duel_sword`、`duel_shield_axe`、`duel_buhc` 开局。
详细规则、kit 列表、数据包实现见 `test-map.md`。
