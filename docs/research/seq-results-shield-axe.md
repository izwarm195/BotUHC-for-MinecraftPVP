# 盾斧序列模型 BC 首批训练结果（2026-12-15）

> 注：本文为旧版 2 秒上下文 / 单模式盾斧首批结果；2026-12-16 已按单一对局切分全量数据、升级为 10 秒上下文 + 12 注意力头 + 对局 tick 输入并用三模式全部数据重训，见 `docs/seq-results-all-modes.md`。

## 数据

- 来源：`versions/1.21.11-Fabric/pvprecorder/records/*.jsonl.gz`（pvprecorder-v1/v2，1.21.11 客户端录制）。
- 筛选：`meta.mode == shield_axe` 或按背包 kit 识别为盾斧（与 mod `KitClassifier` 一致）；盾斧套装固定为钻石斧、钻石剑、盾、弓、弩、箭、钻石四件套。
- 规模：**83 局 / 88 段 / 47,819 tick（有效 47,346）**；mcbi 33 局（15,789 tick）、cntier 47 局（30,147 tick，含 1 局 5 回合共 4,174 tick）、cnpvp 3 局（1,883 tick）。其中 50 局是 meta.mode 为空的手动录像，按背包识别纳入。未纳入：BUHC 40、剑 6、mace 1、过短 1。
- 输出：`training/recordings/seq/shield_axe/*.npz`（83 个）、`vocab.json`（104 项，无 UNKNOWN）、`summary.json`。
- 盾斧不读环境方块：`terrain/blocks/water/lava/cobweb` 共 398 维恒 0（转换时直接跳过录制里的这些字段），有效状态特征 134 维 + 43 槽物品 token。`lag` 18 维恒 0。
- 动作标签分布（有效 tick）：move 最频繁前二 0.340/0.305；jump=1 9.3%；sprint=1 25.2%；attack=1 5.9%；sneak=1 3.4%；yaw 中位档 58.8%、pitch 中位档 81.0%；slot 非 0（切槽）1.4%；right 按下/松开各 2.0%；inv_move 恒 0。
- 校验：`python -m seq.test_recorder_dataset` 通过；真实数据上 yaw/pitch 档位与原始朝向变化一致率 98.1%/99.6%，slot 标签与下一 tick 选中槽一致 678/680。

## 训练配置

- 模型：`SeqPolicyNet` 预设 M（10.46M 参数，d_model 384，6 层，window 40）。
- 数据划分：按段 85/15 留出（seed 0）→ 75 训练段 / 13 验证段（6,323 tick）。
- 采样：chunk 64、stride 4、batch 8；`--class-weight-alpha 0.5` 按头逆频率类权重；`--amp`（bf16）。
- 主结果（正则化版，`runs/seq_shield_axe_M_reg.pt`）：
  `--steps 1200 --lr 3e-4 --min-lr 3e-5 --warmup 100 --weight-decay 0.1 --dropout 0.15 --eval-every 100`，取最优验证权重（step 800，val loss 2.609）。
- 对照（长跑版，`runs/seq_shield_axe_M.pt`）：
  `--steps 4000 --lr 3e-4 --min-lr 3e-5 --warmup 150 --weight-decay 0.05 --dropout 0.05 --eval-every 250`，最优验证权重在 step 750（val loss 2.705）；之后训练 loss 降到 ~0.03、训练集各头准确率 ~100%，验证 loss 升到 7.0，明显过拟合。

## 验证集分头结果（正则化版，13 段 / 6,323 tick）

| 头 | top-1 | majority 基线 | macro-F1 | 备注 |
|---|---|---|---|---|
| move (9) | 0.888 | 0.345 | 0.784 | |
| jump (2) | 0.946 | 0.893 | 0.868 | class1 P 0.710 / R 0.834 / F1 0.767 |
| sprint (2) | 0.964 | 0.753 | 0.951 | class1 F1 0.926 |
| attack (2) | 0.956 | 0.942 | 0.827 | class1 P 0.590 / R 0.797 / F1 0.678 |
| sneak (2) | 0.997 | 0.961 | 0.981 | class1 F1 0.963 |
| yaw (15) | 0.631 | 0.599 | 0.359 | 平均档位误差 0.50，91.3% 在 ±1 档内 |
| pitch (9) | 0.813 | 0.804 | 0.391 | 平均档位误差 0.21，98.3% 在 ±1 档内 |
| slot (10) | 0.978 | 0.984 | 0.564 | 切槽类（1–4）R 0.52–0.67、P 0.28–0.48 |
| right (3) | 0.913 | 0.960 | 0.522 | 按下 P 0.201/R 0.535；松开 P 0.259/R 0.419 |
| inv_move (325) | 1.000 | 1.000 | 1.000 | 全预测 0（盾斧数据无背包换位） |

长跑版（step 750）对照：move 0.875/0.723、jump 0.947/0.869、sprint 0.964/0.951、attack 0.957/0.825、sneak 0.999/0.992、yaw 0.616/0.326、pitch 0.798/0.377、slot 0.970/0.509、right 0.921/0.515、inv_move 1.000/1.000（格式：top-1 / macro-F1）。

## 观察

- 类权重让稀有类真正被学到：不切槽/不按键的多数类基线在 slot/right/attack 上很高，但模型对切槽、右键按下/松开、攻击都有可观召回（right 按下 53.5%、切槽 52–67%、attack 79.7%），只是精确率偏低（约 0.2–0.6），存在过触发。
- yaw/pitch 的 top-1 只略高于多数类基线：人类鼠标每 tick 微调幅度小、噪声大，分档标签本身不可完全预测；但误差分布很集中（pitch 98% 在 ±1 档内），闭环控制可按概率分布/期望转向使用。
- 10M 参数对 47k tick 明显偏大：长跑版很快把训练集背到 ~100% 准确率而验证 loss 上升；正则化版（dropout 0.15 + wd 0.1 + 1200 步余弦）验证 loss 2.609、各头 macro-F1 普遍更高。
- 对手 HP 在 mcbi（恒 20/67）与 cntier（数百~上千）不可靠，已回退满血常数；cnpvp 可靠。`CELUJE`、盾冷却、延迟等在途特征为近似或 0。
- 尚未做闭环评测（本地 26.3 竞技场需要动作/特征适配与 pvppilot 接入）；下一步：补录更多盾斧对局、尝试 S 预设/更强正则、分服务器评估、再做闭环与多模式混合训练。

## 文件

- 转换器：`training/seq/recorder_dataset.py`，单测 `training/seq/test_recorder_dataset.py`
- 训练/评估：`training/seq/train_bc.py`、`training/seq/eval_bc.py`
- 数据：`training/recordings/seq/shield_axe/`（.gitignore 忽略）
- 权重/日志：`training/runs/seq_shield_axe_M_reg.pt` / `.log`（主），`training/runs/seq_shield_axe_M.pt` / `.log`（长跑对照）
