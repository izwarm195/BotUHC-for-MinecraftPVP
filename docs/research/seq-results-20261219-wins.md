# 只用获胜对局训练的实验（2026-12-19）

目的：验证"只用自己赢的对局做 BC"是否能比全量数据（v11）更强。

## 数据

- 来源：`training/recordings/seq/all_20261219/`（850 场 / 668,886 tick）
- 过滤：`summary.json` 中 `value == 1.0` → **375 场 / 290,552 tick**
  - buhc 145、shield_axe 200、sword 30
- 目录：`training/recordings/seq/wins_20261219/`（375 个 npz 硬链接 + vocab + summary）
- 注意：`value` 是**按整份录制**用聊天/end.winner 判定的；有 14 份录制包含 2–5 个回合
  （BO3/BO5，共 50 场），回合间胜负无法从聊天还原，会被统一当成 win，约 4–13% 的
  回合标签可能是噪声（5 回合制必然含失败回合）。

## 训练

与 v11 完全相同配置（M2，6 层，10,847,859 参数，6000 步，EMA 0.999，delay 条件，
aux 瞄准回归，class alpha 0.5，head weights 末位 4，inv_move 过采样 + 置换），
仅数据换成 wins。split_episodes(val_frac 0.15, seed 0) → 319 训练 / 56 验证。
最优验证权重为 **step 3500，val loss 2.796**（win-only 验证集）。

- 权重：`training/runs/seq_wins_M2_20261219.pt`
- 类权重：`training/runs/seq_wins_M2_20261219.cw.json`
- 日志：`training/runs/seq_wins_M2_20261219.log`

## 对比（`seq.eval_wins`，非重叠 chunk 256，无类权重）

| 子集 | 场数 | 胜/负/未知 | v11 | wins-only | 差值 |
|---|---:|---|---:|---:|---:|
| v11_val（v11 自己的验证集） | 127 | 45/33/49 | **2.7789** | 2.8137 | +0.035 |
| wins_val（win 模型自己的验证集） | 56 | 56/0/0 | 2.5084* | 2.7956 | +0.287 |
| clean（v11_val 中排除 win 模型训练集） | 88 | 6/33/49 | **2.8457** | 2.9713 | +0.126 |
| wins_clean（上述 clean 中的胜场，双方都未训练） | 6 | 6/0/0 | **2.5154** | 2.6190 | +0.104 |

\* v11 在 v11 训练时已见过大多数 wins_val 场，不能直接比较。

各头 macro-F1（clean，88 场）：move .797 vs .769、attack .858 vs .853、yaw .411 vs .383、
pitch .449 vs .436、right .629 vs .595、slot .418 vs .394、inv_move .475 vs .340；
wins-only 在所有头上持平或更差。

## 结论

- 从零只用 375 场胜局训练**没有带来提升**：clean 子集 loss 高 0.13，8 个头里 7 个
  macro-F1 下降。丢弃失败/未知对局损失了 43% 的成功示范，且多回合标签存在噪声。
- wins_clean 只有 6 场，样本太少；目前不能断言对"胜局"本身一定更差，但整体不支持上线。
- 若继续这个方向，建议：按回合还原胜负后再筛；或保留全量数据、对胜利对局加权采样；
  或在 v11 上小学习率微调胜局（而不是从零训练）。
