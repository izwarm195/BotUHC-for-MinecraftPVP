# 单人模式测试说明

这里的两个 `mods` 文件夹是已经构建好的 26.3 模组，直接复制到对应 Fabric 版本的 `mods/` 目录即可。**不要混用两个文件夹里的模组**：`pvpmost` 会把玩家切成旁观者并接管服务端，和 `pvppilot` 助手模式冲突。

## 当前配置状态

已经在本机 HMCL 使用的游戏目录 `D:\.minecraft` 中配置好：

- 版本名：`fabric-loader-0.19.5-26.3`
- Minecraft `26.3` + Fabric Loader `0.19.5`
- `26.3` 的客户端 jar、全部 114 个库、5147 个资源对象已补齐
- 已按版本隔离设置游戏目录
- `versions\fabric-loader-0.19.5-26.3\mods\` 已放入助手模式所需模组：
  - Fabric API `0.163.0+26.3`
  - Carpet `26.3`
  - `pvpbot26`（规则对手）
  - `pvppilot`（神经网络助手）
- 已额外添加 26.3 版性能模组，清单见 `optimization-mods.txt`（Sodium、Sodium Extra、Reese's Sodium Options、Iris、Lithium、Krypton、FerriteCore、ImmediatelyFast、EntityCulling、MoreCulling、Cloth Config、BadOptimizations、Dynamic FPS、Debugify、Mod Menu、Placeholder API、IMBlocker）
- 已从 1.21.11 同步 `options.txt`：鼠标灵敏度、FOV、音量、视频设置、快捷栏键位等均沿用
- 助手键位在 26.3 配置里改为 **F8 开/关、F9 攻击、F10 切换目标**，避免和你的快捷栏 5/7/9（R/V/B）冲突
- 资源包和光影包未同步；`options.txt` 里只保留了原版资源包

在 HMCL 里选择 `fabric-loader-0.19.5-26.3` 直接启动即可。旧的 `26.3` 原版配置没有 Fabric，不能加载这些模组。

需要用的存储文件：

- Fabric API：`fabric-api-0.163.0+26.3.jar`
- Carpet：`carpet-26.3.jar`

## 方案一：助手模式（推荐先试）

**模型操控你自己的角色**，不会生成一个独立的神经网络实体。适合在单人存档里验证模型能不能动、能不能打。

1. 26.3 Fabric 配置的 `mods/` 中需要以下助手模组（本机已经放好；重装时从 `assistant/mods/` 复制）：
   - `fabric-api-0.163.0+26.3.jar`
   - `carpet-26.3.jar`
   - `pvpbot26-0.0.15-pvp26.jar`
   - `pvppilot-0.1.0.jar`
2. 启动 Python 助手（使用现有 Python 3.13 + torch，无需安装新 Python）：

   ```powershell
   cd D:\.minecraft\.research\BotUHC-for-MinecraftPVP
   powershell -NoProfile -ExecutionPolicy Bypass -File .\singleplayer\run_assistant.ps1
   ```

   也可以直接进入 `training/` 运行 `python -u assistant.py`。
3. 启动 26.3 Fabric，进入一个测试存档。此时 `pvppilot` 应该会在左上角显示助手状态；Python 控制台显示已连接。
4. 生成一个对手机器人：

   ```text
   /pvpbot spawn Bot1
   /pvpbot bot-management attack Bot1 <你的玩家名>
   ```

   注意 Carpet 假玩家出生时是空手。要给机器人一套可战斗的装备，可以给它物品，例如：

   ```text
   /give Bot1 diamond_axe
   /give Bot1 shield
   /give Bot1 diamond_helmet
   /give Bot1 diamond_chestplate
   /give Bot1 diamond_leggings
   /give Bot1 diamond_boots
   ```

   你自己也需要一套装备（建议同样给斧、盾、盔甲）。如果默认自动索敌生效，第一条命令后它可能已经开始靠近/攻击你。`/give` 和 `/pvpbot` 需要世界允许命令；创建单人世界时请打开“允许命令/作弊”。

5. 本机按 **F8** 打开神经网络接管，按 **F9** 让网络攻击最近的玩家（12 格内）。其他按键：**F10** 切换目标，**F8** 再按一次释放控制。模组默认键位是 R/V/B，但本机因和快捷栏 5/7/9 冲突，已在 `options.txt` 中改到 F8/F9/F10。

说明：

- `pvpbot26` 是规则机器人，不是神经网络；它在这里当对手。
- 神经网络由 `pvppilot` 驱动，控制的是**你的玩家**；它不会自己生成一个实体。
- 按 F9 后鼠标视角会被网络接管；打开背包或聊天时网络会释放按键。
- 需要 `pvpbot26` 的服务器端命令和 Carpet 的假玩家支持；单人模式下本地玩家默认有管理员权限。

## 方案二：竞技场模式（神经网络作为独立 bot 实体）

**模型生成并控制独立 bot**，在竞技场里互打；玩家通常作为旁观者，也可以用 `/walcz` 下场。这个模式在单人里是实验性的，官方文档只验证过独立服务器。

1. 使用**另一个** 26.3 Fabric 配置（不要和方案一混合），把 `show/mods/` 的全部 jar 放进 `mods/`：
   - `fabric-api-0.163.0+26.3.jar`
   - `carpet-26.3.jar`
   - `pvpmost-0.1.0.jar`
2. 先进入一个**新建的测试世界**。`pvpmost` 会在固定坐标生成玻璃竞技场、修改游戏规则，并把玩家切到旁观者传到等待区；不要在主世界或重要存档里直接用。
3. 启动竞技场 Python 端（复用本机已有的 `websockets`，不会安装它）：

   ```powershell
   cd D:\.minecraft\.research\BotUHC-for-MinecraftPVP
   python .\singleplayer\run_show.py --port 25599 --nazwa pvp7 --z_losowaniem --lag --przedmioty --etap6
   ```

   `pvpmost` 默认监听 `25599`；`show.py` 默认是 `25600`，所以这里必须写 `--port 25599`。
4. 控制台出现连接成功并显示竞技场后，你会在等待区；可用：

   ```text
   /walcz siekiera siekiera
   ```

   与网络对战（双方斧 + 全套装备）。具体中文/波兰语别名以模组内命令为准：`siekiera` 是斧，`miecz` 是剑，`piesci` 是拳头。
5. 停止时先关 Python，再退出存档；如果服务器/客户端卡在等 Python，先关掉 Python 再重启存档。

注意：

- `show.py` 默认假设有 3 个竞技场和对应数量的 bot；单人生成的集成服务端可能不完全符合它的运行假设。
- 如果连接不上，先看游戏日志是否出现 `pvpmost: waiting for Python on port 25599`，再检查 show 是否用了 25599 端口。
- `show.py` 里 `--port_gry` 默认是 25566，它用来检测是否有人在看；单人集成服务端通常没有这个监听端口，如果报错可以忽略或加 `--port_gry 0` 试试。

## 已构建的 jar 位置

- `mod/build/libs/pvpmost-0.1.0.jar`
- `pilot/build/libs/pvppilot-0.1.0.jar`
- `third_party/pvpbot26/build/libs/pvpbot26-0.0.15-pvp26.jar`
- 模型权重：`training/runs/pvp7/champion_stage6.pt` 和 `siec_pokaz.pt`


## 26.3 测试地图（圆形竞技场 + 三种 kit）

见 `singleplayer/test-map.md`：`saves/Bot` 数据包 `bot_control` 提供半径 30 圆形平台、双方两端出生、剑/盾斧/BUHC 三种 kit 按钮，以及每场开局重置模型 tick 输入。
