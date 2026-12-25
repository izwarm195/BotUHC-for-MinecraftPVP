# 眩晕破盾（axe shield-stun）录制与推理审计（2026-12-22）

## 1. 机制与可观测信号（1.21.11）

- 斧头命中举盾的对手时，`BlocksAttacksComponent.applyShieldCooldown` 给受害者 5 s（100 tick）盾冷却并立即
  `clearActiveItem()`：受害者客户端 `blocking` 1→0、`using` 1→0，而右键仍按住（`in.use=1`）。
- 冷却期间客户端可能继续预测 `using=1`，但服务端拒绝再次举盾（`ServerPlayNetworkHandler` 检查
  `ItemCooldownManager.isCoolingDown`），`blocking` 在冷却结束前一直为 0。实测：重按右键 631 次里 621 次
  30 tick 内没有恢复 blocking；冷却结束+5 tick 举盾延迟后才会重新 `blocking=1`（自我破盾后重新举盾的中位
  延迟 112 tick ≈ 100 冷却 + 5 延迟 + 反应）。
- 攻击方视角：对手的 `near[].blocking` / `near[].using` 同步下降（服务端 clearActiveItem 同步给客户端）。
- 自身盾冷却的准确值来自 `ItemCooldownManager.getCooldownProgress(shield, 0)`（0=可用，1=刚被破盾）。

## 2. 录制（pvprecorder 1.21.11 TickSampler）完整性

- 已有字段：`p.{blocking, using, useticks, hand, atkbar, hurt, hp, ...}`、`near[].{blocking, using, hurt, hp,
  main, off, ...}`、`in.{atk, atk_click, use, use_click, ...}`、`mouse`、`inv`（41 格）。
- 缺口：
  1. **自身盾冷却** 未记录（`p` 里没有 cooldown 字段）。
  2. **对手盾冷却** 无法直接读到（只能由 `near.blocking/using` 下降+自己的斧命中推断）。
  3. 没有显式命中/格挡/破盾事件；`invulnerableTime`（i-frames）也未记录。
- 修复：`TickSampler.playerJson` 新增 `p.scd`（盾冷却剩余比例 0..1，取主/副手 `BLOCKS_ATTACKS` 物品的最大值），
  `NeuralBridge.buildObs` 同步新增（服务端 bot 视角）。jar 已重建并在游戏未运行时部署（备份
  `*.bak-20261222-pre-scd`）。旧录制无 `scd`，转换时按破盾签名推导（见第 4 节）。

原始盾斧录制审计（`py -3.13 -m seq.audit_stun --raw`，675 份 shield_axe 录制 / 419,611 tick）：

| 项 | 数值 |
|---|---:|
| 自身举盾 tick / 对手举盾 tick | 67,780 / 81,730 |
| 自身被破盾事件（blocking 1→0、using=0、右键仍按、持盾、未切槽/未开 UI） | 1,137 |
| 被破盾后仍持盾重新举盾的延迟（136 例） | 中位 112 tick（p10 103 / p90 137.5） |
| 破盾后 80 tick 内重按右键 | 631 次，其中 30 tick 内仍未 blocking 621 次 |
| 自己持斧对举盾对手的攻击沿 | 2,527 |
| 其中 3 tick 内对手 blocking→0 且 using→0（确认破盾） | 1,057 |
| 按「对手持盾 + 自己斧攻击沿 2 tick 内 + 距≤4.5」推导的对手破盾事件 | 684（持续中位 108 tick） |
| 含 `scd` 字段的 tick | 0（旧录制） |

## 3. 数据集（`seq/recorder_dataset.build_state`）原有缺口

- 旧 532 维 state 里：
  - 自身 `blocking`/`using` 有（item_scalars），但 **`opp_blocking` / `opp_using` 虽然从 `near` 读了却从未写入
    state（死代码）**——模型完全看不到对手是否举盾。
  - `TARCZA_CD` 槽位硬编码为 0（注释 `shield cooldown (not recorded)`）——模型看不到自己/对手的盾冷却。
  - `event_ids/event_ages` 全 0（`shield_break` 等事件头未启用）。
- 后果：v15 及以前「破盾」只能靠距离/动作历史碰运气，且被打断后不知道自己 5 s 内举不了盾。

## 4. 修复：新增 `stun` 特征组（STATE_DIM 532 → 536）

`seq/features.py` 的 `STATE_GROUPS` 末尾追加 `("stun", 4)`（老 checkpoint 取前 532 列即可兼容）：

| 维度 | 含义 | 来源 |
|---|---|---|
| `self_shield_cd` | 自身盾冷却剩余比例 0..1 | 新录制/线上 `p.scd` 精确值；旧录制按破盾签名推导：blocking 1→0、using=0、右键仍按、持盾、未切槽/未开 UI、且对手主手为斧（i 或 i−1 tick）→ 从 1.0 每 tick −0.01，blocking 恢复即清零 |
| `opp_shield_cd` | 对手盾冷却剩余比例 0..1 | 推导：对手 blocking 1→0 且 using=0，同时自己最近 2 tick 内有持斧攻击沿且距离 ≤4.5 → 1.0，每 tick −0.01；对手重新 blocking 清零 |
| `opp_blocking` | 对手是否在举盾 | `near[].blocking` |
| `opp_using` | 对手是否在使用物品 | `near[].using` |

- 线上 `play_bot` 用同一个 `build_state`，新增跨 tick 的 `stun_state` 字典保证单 tick 调用与离线整段一致
  （测试逐 tick 对比误差 < 1e-6），并在 `neural_obs_*.jsonl` 里记录 `blocking/scd/opp_blocking/opp_using`。
- `eval_compare` 自动按 `net.cfg.state_dim` 截断/补零，新旧 checkpoint 可在同一份新数据上对比。
- 测试：`seq.test_recorder_dataset` 新增 `test_stun_features`（精确 scd、推导自冷却、对手冷却、在线连续性、
  剑/超距不触发），全部通过；`seq.test_seq` 15 项通过。

## 5. 推理侧现状（v15 线上日志，2026-12-22 22:33–22:45）

- 进攻破盾：Bot1 命中人类举盾 28 次，**全部为 Diamond Axe**（全部实际触发 5 s 禁盾）；其中仅 6 次是 mod 的
  兜底规则 `shield-break axe selected (slot 0)` 把非斧武器换成斧，22 次本来就是斧。说明「攻击→破盾」链路本身
  工作正常，但选斧是硬编码规则而不是模型感知到对手举盾后的决策。
- 被破盾防守：人类命中 Bot1 举盾 54 次：剑 40（不破盾）、斧 11（真实 5 s 禁盾）、未知 2、岩浆桶 1。被斧破盾后
  Bot1 常在 0.3–1.2 s 内立刻重按右键（此时冷却未结束、无效），因为它看不到 `self_shield_cd`。
- 其它推理问题（与破盾相关但独立）：
  - 今日 13,511 个线上 tick 中攻击按下沿 352 次，其中 27 次（7.7%）发生在 `using=True`（举盾/进食）时被
    `applyAction` 静默忽略；293 次发生在距≤3.5 内。
  - 147 次攻击被 `attack click blocked: no clear line of sight` 拒绝（42%），主要来自粗粒度俯仰分箱/方块遮挡。

## 6. 新快照与新模型上的复测

- 新快照 `training/recordings/seq/all_20261222/`（records + records_bot1 全量，2026-12-22 23:0x 转换）：
  1,479 份可读录制 → **1,531 场 / 1,256,262 tick（全部 valid）**（v15 快照 1,433 场 / 1,164,481 tick；
  +98 场 / +91,781 tick，12-22 新录 98 场）。盾斧 762 / BUHC 667 / 剑 102；Bot1 19 场 / 15,169 tick；词表 151 项。
- `seq.audit_stun --data recordings/seq/all_20261222`：

| 特征 | 非零 tick 数 | 占比 |
|---|---:|---:|
| `self_shield_cd > 0.02`（自身被破盾冷却中） | 247,969 | 19.7% |
| `opp_shield_cd > 0.02`（对手被破盾冷却中） | 117,619 | 9.4% |
| `opp_blocking`（对手举盾） | 185,417 | 14.8% |
| `opp_using`（对手使用物品） | 383,112 | 30.5% |

  含对手举盾的场次 1,369 / 1,531，含自身被破盾的场次 1,238 / 1,531。
- 模型条件化行为复测（`seq.audit_stun --model`，shield-axe 验证集 114 场）：
  - 自身被破盾冷却中（`self_cd>0.05`，14,475 tick）模型右键按下率：v15 0.0285 → **v16 0.0208**（人类 0.0139），
    无效重按减少 27%；
  - 破盾机会（286 tick）P(attack=1)：v15 0.429 → v16 0.388（人类 0.206）；对手被破盾窗口（1,548 tick）
    P(attack=1)：v15 0.273 → v16 0.284（人类 0.185）。
- 新快照上 v16 对 v15 的验证 loss：all 2.7465→2.7274、fresh 16 场 2.6698→2.6054、prevval 29 场 3.0197→2.9883。
  详见 `docs/seq-results-20261222-v16.md`。
