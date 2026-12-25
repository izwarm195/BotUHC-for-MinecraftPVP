# 序列策略网络（10 秒上下文 + 小参数量 Transformer）设计与计划

- 日期：2026-12-15（2026-12-16 更新：10 s 上下文、12 注意力头、全模式数据重训、对局 tick 输入、按对局切分数据）
- 状态：模型、数据管线、三模式 BC 训练与 26.3 测试地图均已实现
- 适用范围：pvpmost / pvppilot 观测体系（当前 26.3），录制数据统一在 1.21.11 进行；后续扩展到 UHC bot

## 1. 目标与约束

1. 在原有 mod 观测基础上**重新设计策略/价值网络**，**从头训练，不继承** `champion_stage6.pt` 的任何参数。
2. 网络单次输入**过去 10 秒（200 tick @20Hz）的全部状态**，使用因果 Transformer 或其变体。
3. 训练采用 **chunk 因果训练**（一次前向监督整段）**+ stride 4~8 抽样**。
4. 为后续 UHC bot 留出**灵活的物品状态输入**：物品不写死在固定特征列里，而是可扩展的 item token（物品词表 embedding + 数值属性）。
5. 先做人类对局录制 + 行为克隆（BC）预训练，数月后再做强化学习（PPO）。
6. 数据管线（录制）全部在 1.21.11 版本进行，细节待定；本文只约定模型侧接口。

## 2. 现状与问题

旧网络（`training/network.py`，`Siec`）：

- 输入固定 508 维：4 tick 帧堆叠（4×41）+ 武器/延迟/物品/地形等附加特征；动作 9 个头（`GLOWY = [9,2,2,2,2,15,9,10,3]`）。
- 结构：`Linear(508→2048) + 3 个残差块 → 策略/价值头`，26.3M 参数，纯 MLP，无时间注意力。
- 物品特征是**写死的列**：箭/金苹果/牛排/圆石/熔岩桶/治疗药水/8 号位药水等（`cechy_przedmiotow`、`cechy_etapu6`），换一套 kit（UHC）就要改输入维度、无法复用权重。
- 4 tick（0.2 秒）上下文不足以学习对手的节奏、连招、盾时机、W-tap、走位周期。

## 3. 架构调研与选型

### 3.1 2025–2026 小参数量序列模型格局

| 方向 | 代表 | 核心 | 对本任务的适配性 |
|---|---|---|---|
| 现代全注意力 Transformer | Llama/Qwen 系现代组件、nanochat、modded-nanogpt 配方 | RMSNorm、QK-Norm、RoPE、SwiGLU、GQA、注意力 sink、value residual、Muon 优化器 | **最佳**：T=40~80 时注意力开销可忽略，精度/召回最强，纯 PyTorch 无定制 kernel，CPU/MPS/CUDA 都能跑 |
| 线性注意力 / Delta 规则 | Gated DeltaNet、Kimi Linear 的 KDA（Qwen3-Next / Kimi K3 采用 3:1 混合） | 门控 delta 更新固定大小状态，长上下文省 KV cache | 优势在 ≥4k token 长序列；T=40 无收益，且需 Triton 等内核、精确召回弱于全注意力 |
| 状态空间模型 | Mamba-3（ICLR 2026，指数梯形离散化 + 复值状态 + MIMO）、Mamba-2、Nemotron-H 混合 | 线性递归、恒定状态 | 同上；作者自己也建议检索类任务用 Mamba+Attention 混合；小序列上复杂度不划算 |
| 线性 RNN / xLSTM | RWKV-7、xLSTM | 并行训练 + 常数推理 | 适合流式长序列；短上下文质量通常不及同规模全注意力 |
| 卷积混合 | LFM2 等 | 短卷积 + 分组查询注意力混合 | 可作消融；工程与生态不如标准 Transformer 成熟 |

### 3.2 选型结论

**默认采用：紧凑型 decoder-only 因果 Transformer，使用现代组件**：

- Pre-RMSNorm；QK-Norm（q/k 按 head 做 RMSNorm 再 RoPE）；
- RoPE 位置编码（theta=10000）；
- GQA（预设 S 8/2、M 12/4、L 16/8 查询/KV 头；head_dim=32）；
- SwiGLU FFN（隐层约 8/3·d，64 对齐）；
- 每头可学习 **attention sink** 逻辑值（稳定流式 softmax，防止窗口内无有效 key 时退化）；
- **Value Residual**（ResFormer 风格：后续层 value 混入首层 value，可学习系数、初始为 0）；
- 残差输出投影按 `1/sqrt(2N)` 缩放初始化；
- **滑窗因果注意力**：窗口 W=200（10 秒），训练时在长 chunk 上用带状因果掩码一次前向监督所有位置；推理时用 KV cache，每 tick 只算 1 个新 token，复杂度 O(W)。

**为什么不选 Mamba-3 / Gated DeltaNet 作为默认**：它们的收益来自长上下文与推理显存；本任务窗口只有 40~80 token，全注意力的 O(T²) 完全可忽略，而线性/SSM 变体在短序列上无质量优势、精确回看（如「对手 12 tick 前举过盾」）反而更弱，且引入自定义内核和平台兼容成本。代码保留 `layer_type` 扩展点，后续若把窗口拉长到数百 tick 可做混合层消融（例如 3 层线性注意力 + 1 层全注意力）。

### 3.3 参数量预设

| 预设 | d_model | 层数 | 头数 (Q/KV) | item_dim | 参数量 | 用途 |
|---|---|---|---|---|---|---|
| `S` | 256 | 4 | 8 / 2 | 48 | 3,345,711 | CPU 采集/快速消融 |
| `M`（默认） | 384 | 6 | 12 / 4 | 64 | 10,312,889 | 主训练 |
| `L` | 512 | 8 | 16 / 8 | 96 | 24,949,171 | 数据充足后放大 |

> 43 槽位使 item token 激活显存增大，item_dim 相应调小（48/64/96）；实际训练按显存调整 batch/chunk。

## 4. 模型设计

### 4.1 每个 tick 的输入（结构化，不再是一个 508 维拼接向量）

每个 tick 由四部分组成，网络内部 token 化：

1. **`state`**：连续/标量状态向量（`[T, F_state]`）。包含自身运动学/血量/饥饿/攻击条/受击/无敌/着地/疾跑/潜行/视角、对手相对位置/速度/朝向/血量估计/可见动作、武器与护甲、使用物品进度、药水效果、火焰/熔岩、地形 7×7 高度与熔岩图、3 层 5×5 方块网格（非空气 + 水/岩浆/蜘蛛网掩码，其余方块合并为同一类）、延迟在途动作与 ping、回合时间等。用运行均值/方差标准化并截断 ±5。
2. **`items`**：物品槽 token 集合（见 4.2）。
3. **`events`**（可选）：近期离散事件（受击、破盾、命中、举盾、消耗物品、放置方块……），事件类型 embedding + 事件年龄（tick 数 / W），默认关闭时全零。
4. **`prev_action`**：上一 tick 实际执行的动作（各动作头索引，`-1` = 无/回合开始），每个头独立 embedding 求和；让模型知道自己的冷却与输入历史。**第 t 个 tick 的 token 只看 a_{t-1} 及更早，不泄漏 a_t。**
5. **对局 tick（`tick`）**：本场对局开始后的 tick 数（每场从 0 重新计数），作为独立输入经 `Linear(2→d_model)` 投影后拼入融合层，特征为 `[tick/1200, log1p(tick)/log1p(1200)]`。每场对局/测试地图重开时重置为 0。

另外输入 `seg`（回合/片段编号，阻止跨回合注意力）与 `valid`（padding 掩码）。

### 4.2 面向 UHC 的灵活物品表示

**物品槽 token**：对每个槽位 s 生成 token：

```
item_token[s] = item_embedding[item_id] + slot_embedding[s] + num_proj(item_nums[s])
```

- 槽位共 **43 个**（完整背包）：自身快捷栏 0–8、主背包 9–35（27 格）、副手 36、盔甲 37–40、对手可见主手 41 / 副手 42（槽位身份由 `slot_embedding` 学习）。BUHC 里放在背包中的木板、水桶、岩浆桶、金苹果、蜘蛛网、镐子、圆石等都在 token 中可见。
- `item_id` 为整数词表索引：`0 = EMPTY`、`1 = UNKNOWN`，其余为物品 ID（可由 1.21.11 物品注册表或 JSON 词表生成，`ItemVocab` 支持增删与保存）。**新增物品只需扩词表/换 JSON，不改网络结构**；未见过的 ID 落入 UNKNOWN。
- `item_nums` 每槽 K=4 个数值：`[log1p(count)/6, 是否选中, 耐久比例, 冷却比例]`（按需扩展）。
- 槽位 token 经 **4 个可学习 query 的注意力池化**压成固定长度摘要，再投影进 `d_model`；空槽也作为「EMPTY 物品」token 参与，模型可自行学会忽略。

这样 UHC 里的金苹果/附魔金苹果/药水/末影珍珠/蜘蛛网/水桶/熔岩桶/弓/弩/三叉戟/重锤/图腾/方块/食物等全部走同一套 token，不再需要硬编码列；对旧 26.3 RAW 观测，`seq/features.py` 提供兼容构造器：能从 RAW 推出的物品（手持类别、盾、箭等）映射到词表，其余槽位填 EMPTY，同时保留原标量特征作为兜底。`pack_inventory()` 接受完整 36 格背包（物品 id + 数量）打包成 43 槽张量，是 1.21.11 录制管线的直接入口。

### 4.3 时间主干

- 每 tick 的融合向量：`Linear([state_proj, item_summary, event_summary, action_emb]) → RMSNorm → d_model`，作为该 tick 的 token。`state` 维度 `F_state = 532`（`seq/features.py` 中 `STATE_GROUPS` 定义）。
- N 层因果 Transformer block（3.2 的现代组件），每层带滑窗因果掩码：位置 i 只能直接看同 `seg` 内 `max(0, i-W+1)..i`。注意是**每层**滑窗，堆叠 N 层后有效感受野会大于 W（信息经深层间接传播），这正是标准滑窗注意力的性质；KV cache 同样只保留最近 W-1 个位置的 K/V，与训练前向逐位等价。
- 输出：`RMSNorm → 策略头 Linear(d, sum(glowy))`（按 `GLOWY` 切分 10 个头）+ `价值头 Linear(d, 1)`；后续可加辅助头（预测对手下一 tick 动作、伤害、胜负）做预训练表示学习。
- 动作接口：前 9 个头与旧网络一致（移动 9、跳 2、疾跑 2、攻击 2、潜行 2、yaw 15、pitch 9、快捷栏 10、右键 3），**第 10 个头 `inv_move`（325 类）= 背包取物/换位**：0 表示不动，`1 + src*9 + dst` 表示把槽位 `src`（0–35，快捷栏或主背包）与快捷栏 `dst`（0–8）交换（`vocab.encode_inv_move / decode_inv_move`）。客户端/服务端 mod 把它作为原子交换宏执行（打开背包→拿起→放下→关闭，或直接交换槽位）；人类录制时由背包点击序列解析成同一规范动作。后续需要合成/丢弃/副手切换时可继续追加动作头，`glowy` 可配置。
- 同时提供增量推理 `step(token_inputs, cache)`，KV cache 只保留最近 W-1 个位置。

### 4.4 Chunk 因果训练与 stride 抽样

- 训练 chunk 长度 `L = 64`（可调 128~512），前接 `W-1 = 199` 个上下文 tick 作为历史，**只对后 L 个位置计损失**；一次前向监督 L 个决策。
- 采样：在每个回合/片段内按 `stride s ∈ [4, 8]` 取起点（每 epoch 随机相位偏移，避免固定对齐）；跨回合边界由 `seg` 掩码隔断，不跨回合注意。
- 10 秒窗口 = 200 token，滑窗注意力使 chunk 内每个位置的可见范围与推理时完全一致。

### 4.5 三模式同时录制（剑 / 盾斧 / BUHC）：由 kit 自行推断模式

- 三个模式使用**同一个网络、同一套输入和动作头**，不额外喂"模式 id"；模式差异完全由 43 槽物品 token（背包里有什么、手里拿什么、快捷栏怎么排）和状态特征体现，模型自己根据 kit 学会行为模式。
- 录制数据带 `mode` 元数据（0 sword / 1 shield_axe / 2 buhc / -1 未知），**只用于**：① 按模式分层切分训练/验证集；② 每个 batch 内按模式轮询均衡采样（避免 BUHC 或剑的数据量把另一个模式淹没）；③ 分模式评估指标。
- BUHC 专属动作（`inv_move`）在剑/盾斧模式下标签恒为 0，模型会自然学会只在需要时从背包取物；若某模式完全不含背包交互，也可对 `inv_move` 头做类别加权/负样本降权。
- BUHC 的其它需求（放方块/水/岩浆的瞄准、吃金苹果、蜘蛛网、镐子破方块、弓弩）复用现有 9 头 + 地形/方块观测；若后续发现需要合成、丢弃物品等新原语，再追加动作头。

## 5. 训练方案

### 5.1 阶段 A：行为克隆（BC）预训练（人类录制数据）

- 损失：各动作头交叉熵（可对攻击/举盾/切槽/右键等稀有头加权或类别平衡），可选价值回归（回报/胜负）与辅助头；`action == -1` 或 `valid == 0` 的位置忽略。
- 优化：AdamW（weight decay 0.01~0.1，β2=0.95），warmup + cosine，grad clip 1.0，bf16/fp16 混合精度；数据足够后可试 Muon（矩阵参数用 Muon，其余 AdamW，modded-nanogpt 配方）。
- 评估：分头 top-1 / 平衡准确率 / macro-F1 / 对数损失；时间切分验证集（同一局不能跨集）；再在本地竞技场对规则 bot 做闭环评测。
- 数据划分：按对局/日期切分；旧数据回放 + 新数据增量微调。

### 5.2 阶段 B：DAgger（可选但推荐）

用当前策略通过 pvppilot 自动打，关键 tick 由人接管纠正，纠正数据回灌；比纯被动录制更高效。

### 5.3 阶段 C：强化学习（PPO）

- 复用 `features.Sedzia` 的奖励/课程/自博弈/对手池；网络换成序列策略。
- 工程约束：rollout 存 RAW 观测序列（不存 40-tick 窗口），更新时现场重建滑窗；截断 BPTT（16~32 tick）并携带 KV/隐藏状态；策略 log-prob 用窗口内重算；加 KL 约束或辅助 BC loss 防止冲掉预训练先验。
- 评估沿用 exams / show / assistant 适配层。

## 6. 代码结构与当前实现

```
training/seq/
  config.py      模型/训练配置与预设（S/M/L）
  vocab.py       物品词表、槽位定义、事件类型、动作布局
  model.py       SeqPolicyNet：ItemSetEncoder、RoPE、现代 Transformer block、KV cache、掩码
  features.py    状态特征 schema、RAW 249 兼容构造器、合成数据生成器
  sampler.py     chunk + stride 抽样（按回合切分、带上下文、损失掩码）
  train_bc.py    BC 训练骨架（支持 .npz 数据或 --synthetic 自测；类权重/AMP/周期验证与最优权重）
  recorder_dataset.py  pvprecorder .jsonl.gz -> seq .npz 转换（分段、特征、物品 token、动作标签对齐）
  eval_bc.py     在留出对局上分头/分类别评估（top-1、majority、macro-F1、稀有类 P/R/F1）
  test_seq.py    冒烟/正确性测试
  test_recorder_dataset.py  录制转换单测
docs/seq-model-plan.md  本文档
```

接口约定（录制数据 `.npz` / 内存中的 match 对象）：

| 字段 | 形状 | 说明 |
|---|---|---|
| `state` | `[N, F_state]` float32 | 单 tick 状态特征（schema 见 `seq/features.py`） |
| `item_ids` | `[N, 43]` int32 | 槽位物品词表索引，0=空（9 快捷栏 + 27 主背包 + 副手 + 4 盔甲 + 2 对手可见） |
| `item_nums` | `[N, 43, 4]` float32 | 每槽数值属性 `[log1p(count)/6, selected, durability, cooldown]` |
| `event_ids` / `event_ages` | `[N, 4]` int32 / float32 | 可选事件 token |
| `actions` | `[N, 10]` int16 | 人类实际动作索引（-1=忽略）；第 10 头为 `inv_move`（325 类） |
| `seg` | `[N]` int32 | 回合/片段编号（按对局切分后每文件恒为 0） |
| `tick` | `[N]` int32 | 对局内 tick，每场从 0 重新计数（模型显式输入） |
| `mode`（可选） | `[N]` int8 | 录制模式元数据：0 剑 / 1 盾斧 / 2 BUHC / -1 未知 |
| `valid` | `[N]` bool | 有效 tick |
| `value`（可选） | `[N]` float32 | 回报/胜负目标 |

## 7. 数据管线（已落地：pvprecorder 1.21.11 录制 -> seq .npz）

> 转换入口（在 `training/` 下运行）：
> `python -m seq.recorder_dataset --mode all --out recordings/seq/all --include-env`
> 读取 `versions/1.21.11-Fabric/pvprecorder/records/*.jsonl.gz` 与 `registries.json`，把一次录制中拆出的**每场对局单独输出为一个 `.npz`**（多回合/多场录像文件名追加 `_m01`、`_m02`…），每个文件 `seg` 全 0、`tick` 从 0 重新计数；同时输出 `vocab.json`、`summary.json`。

### 7.1 数据来源与筛选

- 录制格式：pvprecorder-v1/v2（1.21.11 客户端 mod）。`meta.mode` 存在时直接采用；`meta.mode` 为空（cntier/cnpvp 手动录制）时按背包物品用与 mod `KitClassifier` 一致的规则识别 kit。
- **以单一对局为单位存储**：一次录制里可能包含多场对局（cntier 同一场 BO5 的多个回合、cnpvp 多回合、手动录制跨多场）。转换器按 `find_segments` 把每场对局拆成独立的 `.npz`，`tick` 在该对局内从 0 重新计数；录制 mod 也已同步调整：每场对局/回合开始时自动切新文件，文件内 `t` 从 0 开始。
- 全量数据（2026-12-16 20:22）：**217 个可读录制 -> 273 个单对局文件 / 202,689 tick（有效 200,530）**，其中 23 个多对局录制被拆分；按模式：盾斧 174 场（89,345 tick）、BUHC 79 场（100,899 tick）、剑 20 场（12,445 tick）；按服务器：cntier 139、cnpvp 70、mcbi 64。另跳过 1 个未写完的 gzip 和 2 个无有效段录制。
- 分段（`find_segments`）：
  - mcbi：`比赛开始` 开段，`比赛结束` 收段（段后尾帧丢弃）；
  - cntier：`Round N starts!` 进入等待，`<self> is ready` 起段，`Round N [View inventory]` / 比分行 `A x – y B [View inventory]` 收段（每个回合独立成一场）；录制起点略早于 ready（前 60 tick 内）时把段首对齐到 ready tick；
  - cnpvp：`开始！` 起段，`对局结束` / `（A 击败 B）下一回合将在…` 收段；
  - 段外 tick（大厅、ready 前、回合结算后）丢弃；最短段 40 tick。

### 7.2 状态特征（532 维 schema；全模式统一读环境方块）

- 沿用 `STATE_GROUPS` 的 532 维布局：`tick_self_opp` 41 + `weapons` 6 + `item_scalars` 67 + `terrain` 98 + `blocks/water/lava/cobweb` 300 + `lag` 18 + `round` 2。
- **环境方块**：全模式数据统一用 `--include-env` 读取 v2 录制里的 `terrain/blocks/water/lava/cobweb` 398 维；v1 旧录制没有这些字段，对应维保持 0。测试地图的平坦地面/边界与录制里的地形特征同分布。在线推理与训练保持一致：`NeuralBridge.buildObs` 按与 `pvprecorder TickSampler.addWorldJson` 相同的布局发送 `terrain(98)/blocks(75)/water(75)/lava(75)/cobweb(75)`，`play_bot.py` 以 `include_env=True` 调用 `build_state`（此前在线恒传 `include_env=False` 且 mod 不发环境字段，模型在线看不到任何世界方块）。水掩码按方块身份 `state.is(Blocks.WATER)` / 录制侧 `isOf(Blocks.WATER)` 判定：匹配所有 `minecraft:water` 方块状态，**包含流动水（level 1–7）与下落水**，不只水源方块；水方块被水桶放置后蔓延出的每一格流动水在 3×5×5 网格内都记为 water=1。含水方块（waterlogged，如含水的台阶）不是 `minecraft:water` 方块，不计入 water 掩码。地形高度图把水（非空气）视为地面高度。
- **自身着火**：`item_scalars` 的 `fire/lava/onfire` 三维（state 全局下标 103–105，即 `[min(remainingFireTicks/8, 2), isInLava, isOnFire]`）来自录制 `p.fire/p.lava/p.onfire` 与 `NeuralBridge` 同名属性；训练数据中 onfire=1 共 4477 tick（fire 饱和值 2.0 共 1003 tick、lava 992 tick），checkpoint 的 `state_norm` 对三维均有非零均值/方差（mean 0.0094/0.0046/0.0207，var 0.0187/0.0046/0.0202），模型在线已经能知道自己是否着火；26.3 服务端 `isOnFire()` 等价于 `remainingFireTicks > 0`，不燃烧时为 0，与录制分布一致。
- `tick_self_opp`：按 `state_from_raw` 同一定义从录制 `p`/`near` 计算；绝对坐标改为**相对段起点**（`(pos-pos[0])/7, /3, /7`），避免不同服务器坐标量级（mcbi 个位数 vs cntier 五万）破坏标准化；`CELUJE` 用与 `features.celownik` 相同的视线-碰撞箱 slab 射线检测（3 格手长）分别算我方瞄准对手与对手瞄准我方；对手不可见时所有对手相关维置 0，可见性另由 `item_scalars.widzi[0]` 给出。
- 对手血量：`near[].hp` 在 mcbi（恒 20/67）和 cntier（数百至上千）不可靠；仅当整段所有值都在 0–20 范围内（cnpvp）才使用，否则回退满血常数 1.0。`bilans`（`round` 第 2 维）用自身掉血 +（可靠时）对手掉血估算。
- `weapons`：由手持物品名映射（剑=1，斧=2，其余=0）one-hot；`item_scalars` 由录制背包/状态尽力还原（TRZYMA 手持类别、选中槽、using/useticks/blocking、箭/金苹果/食物/方块计数、kit mask、吸收、再生效果、7 种旧效果等级/时长、着火/岩浆、桶/药水计数、widzi、wypadl）；录制未提供的字段（盾冷却、钓鱼钩/浮标、箭矢实体、动作在途延迟）保持 0。
- 已知缺口：录制没有 `invulnerableTime`、`shield cooldown`、`attack cooldown (opponent)`、`ping/延迟`、`对手手持 using ticks`，对应特征为 0/近似值；效果只跟踪旧 7 种（服务器给的其他效果如 invisibility/darkness/resistance 不进特征，weakness 会进）。

### 7.3 物品 token（43 槽）

- 录制 `inv` 的 41 槽（0–35 背包/快捷栏、36 副手、37–40 盔甲）直接对应 token 槽位 0–40；对手可见主/副手（`near[].main/off`）放 41/42 槽。
- raw id 经 `registries.json` 名称映射到 `ItemVocab`（默认词表 + 录制中出现过的全部物品名，保存为 `vocab.json`；当前 104 项，UNKNOWN=0）。
- 数值 4 维：`[log1p(count)/6, selected(快捷栏选中槽), 耐久比例(1 - dmg/max_durability，1.21.x 耐久表；不可耐久物品=0), 冷却=0]`。

### 7.4 动作标签（10 头）与对齐

- 动作由录制 tick 的 `in`/`mouse` 得到：
  - `move`(9)：`forward = f - b`、`strafe = l - r`（+1=左，与旧 `RUCH`/Carpet `setStrafing` 一致），索引 `(forward+1)*3 + (strafe+1)`；
  - `jump/sprint/sneak`：按键状态；`attack`：`in.atk`（tick 末左键按住）或 `in.atk_click`（按下沿）或 `mouse` 左键按下（含 repair 脚本补回的双击）。注意这是**按键状态**而非点击事件：232k 原始 tick 中 attack=1 共 13,425 tick，其中 7,625 tick（57%）是按住尾巴（上一 tick 已按下、本 tick 没有新按下），只有 5,800 tick 是真正的新按下沿；单 tick 内 ≥2 次左键的 tick 仅 123 个，`repair_double_clicks.py` 也只补了 7 个事件（盾斧 3 个），且 `encode_raw_actions` 对一 tick 内任意次按下只输出 1 个 boolean 标签，所以双击识别不是连点的原因；
  - `yaw/pitch`：`in.dyaw/dpitch` 最近档位（15/9 档，与旧 `YAW_PROGI/PITCH_PROGI` 一致）；
  - `slot`：选中槽与上一 tick 不同 → `sel+1`，否则 0；
  - `right`：按键状态跳变 0→1 记 1（按下）、1→0 记 2（松开）、保持记 0；tick 内右键点击（mouse 按下且 tick 末未按住）记 1 并在下一 tick 补 2；
  - `inv_move`（`inv_move_labels()`）：相邻 tick 背包快照差分检测 `src<->dst` 交换（含“移入快捷栏”回退）；光标拖拽（鼠标拿起→多 tick→放下）按整个 episode 的首尾背包净交换记在光标清空的 tick，拖拽中间 tick 置 -1；同一背包界面访问中、换之前背包未变的 tick 回填同一 swap code（人类已决定要换，Bot 无界面，该状态任意 tick 都适合换）。
- **错一拍对齐**：`state[t]` 配 tick `t+1` 的输入标签；每段最后一行无标签（-1）。
- `ui.screen != "none"` 的 tick **保持 `valid=True`**：前 9 个头填中性动作（move 中位、视角 0 档、无按键，界面打开时移动输入本就不生效），第 10 个头按 `inv_move_labels` 监督（-1 忽略）；这样悬停按 R（hotbar.5）/ 鼠标拖拽等背包内换水都被保留。`near` 为空不剔除（用可见性特征表达）。
- 校验：`python -m seq.test_recorder_dataset`（4 组单测）通过；真实数据上 yaw/pitch 档位与原始朝向变化一致率 98.1%/99.6%，slot 标签与下一 tick 选中槽一致 678/680，环境维恒 0，无 NaN/UNKNOWN token。

### 7.5 训练与评估（盾斧首批）

- `train_bc.py` 新增：`--class-weight-alpha`（按头 `w_c ~ (1/freq_c)^alpha`，均值归一到 1，缓解人类输入类别极不平衡：slot 切换 1.4%、right 按下/松开各 2%、attack 5.9%、sneak 3.4%）、`--dropout`、`--amp`（bf16）、`--eval-every`（周期验证并回滚保存最优 val 权重）；修复了 CUDA 下 `state_norm.update` 设备不匹配的 bug。
- 全模式重训命令：`python -m seq.train_bc --data "recordings/seq/all/*.npz" --preset M --steps 2500 --batch 8 --chunk 64 --stride 4 --window 200 --lr 3e-4 --min-lr 3e-5 --warmup 200 --weight-decay 0.1 --dropout 0.15 --class-weight-alpha 0.5 --eval-every 250 --eval-chunks 64 --amp --device cuda --log-every 50 --out runs/seq_all_M.pt`。训练器会把合并后的 `vocab.json`（111 项）和类权重 `seq_all_M.cw.json` 一并写入 checkpoint 旁。
- 评估：`python -m seq.eval_bc --ckpt runs/seq_all_M.pt --data "recordings/seq/all/*.npz"`（与训练相同的按对局 85/15 划分，输出分头 top-1 / majority / macro-F1 及稀有类 P/R/F1）。
- 结果：见 `docs/seq-results-all-modes.md`（旧盾斧首批结果见 `docs/seq-results-shield-axe.md`；权重 `training/runs/seq_all_M.pt`，类权重 `runs/seq_all_M.cw.json`，日志 `runs/seq_all_M.log`，数据 `training/recordings/seq/all/`，已被 .gitignore 忽略）。

### 7.6 闭环控制一致性（NeuralBridge 26.3 + play_bot）

- 实测 26.3 服务端假玩家（`play_bot --log-obs` 逐 tick 记录）逐 tick 物理即原版：重力 0.08、空气阻力 0.98、起跳 0.42（顶点 1.2522 格）、步行 0.2159、疾跑 0.2806 格/tick，与 1.21.11 人类录像完全一致（重力/跳跃无需改动）。
- `NeuralBridge.applyAction` 按客户端 `LocalPlayer.applyInput/modifyInput` 与 `aiStep` 复刻输入管线：
  - 对角线归一化 0.7071；使用物品（`isUsingItem && !isPassenger`）乘 `UseEffects.speedMultiplier`（默认 0.2）；潜行/爬行乘 `Attributes.SNEAKING_SPEED`（0.3）；0.98 输入阻尼由 `LivingEntity.applyInput` 负责（不重复乘）。
  - Carpet 的 `setSneaking` 不再调用（其内部 sneaking 保持 false，避免再乘一次 0.3），改用 `bot.setShiftKeyDown`；移动输入经 action pack 的 forward/strafing 写入。
  - 疾跑为持久状态机（同客户端 `isSprintingPossible`/`isSlowDueToUsingItem`/`isMovingSlowly`/水平碰撞停止等）；右键使用在移动缩放前处理（按下当 tick 即减速）；左键攻击不再因使用物品被忽略；切槽仅在主手使用时释放使用。
  - 左键攻击按原版客户端语义触发（修复连点）：`MinecraftClient.handleInputEvents` 只在 `attackKey.wasPressed()`（0→1 按下沿）调用 `doAttack()`，按住左键只继续挖方块、不会重复攻击实体；`doAttack()` 还先检查 `Player.cannotAttackWithItem(mainHand, 0)`（物品 `MINIMUM_ATTACK_CHARGE` 组件，攻击条未蓄够时客户端直接忽略该次点击）。此前 `NeuralBridge` 每个 `attack=1` tick 都调 `bot.attack()` + `resetAttackStrengthTicker()`，把人类一次 2–4 tick 的按住拆成 20 CPS 连点且每击都重置攻击条（伤害极低）。现改为 `attack && !attackHeld` 上升沿 + `cannotAttackWithItem` 门控（被门控时只打日志 `attack click ignored: below minimum attack charge`）；实测 79,979 条闭环日志中 attack=1 占 5.5%，按上升沿折算点击率 2.3%，与人类点击率 2.5% 一致。
  - 隔墙打人修复：此前命中判定只有欧氏距离 `distanceTo(target) <= 3.6`，服务端又信任攻击包，导致隔墙也能造成伤害。现改为调用 26.3 客户端同款攻击拾取 `bot.getAttackRangeWith(active).getClosesetHit(bot, 1.0f, e -> e == target)`（等价于 `LocalPlayer.raycastHitResult`：按当前视线方向先做方块 `ClipContext.Block.OUTLINE` 射线裁剪、再做实体命中盒拾取，取最近者），只有返回 `EntityHitResult(target)` 才执行 `bot.attack(target)`；被方块挡住/超出攻击距离时只挥手并打印 `attack click blocked: no clear line of sight to <name>`。注意 state 的 `celuje` 特征仍是纯几何准星命中（录制侧没有完整世界可做遮挡射线，v1 录制无方块数据），所以模型可能仍会尝试隔墙点击，但不会生效。
- `play_bot.py`：物品词表改用 checkpoint 内保存的 `vocab`；`recorder_dataset.build_state` 新增 `origin_pos`，在线单 tick 推理的相对位置特征以回合起点为原点（此前恒 0，属训练/在线特征错位）；`test_recorder_dataset.py` 增加单 tick 在线特征与离线整段逐行一致的回归测试。
- 采样校准（修复类权重导致的动作放大）：类加权 CE 的最优解满足 `p_model(c|x) ∝ w_c · p_true(c|x)`，直接采样会把 jump/attack/right 放大 2–3 倍并加剧 yaw/pitch 抖动。`play_bot.py` 增加 `--class-weights runs/seq_shield_axe_M_reg.cw.json`，采样前按 `p_model / w_c`（`w_c=0` 的类排除）还原人类动作分布；验证集分布 L1：attack 0.048→0.005、right 0.149→0.014、yaw 0.208→0.073、pitch 0.138→0.069、slot 0.027→0.010，`inv_move` 恒 0。
- 套装槽位对齐训练数据：`gear.mcfunction` 改为 hotbar 0=钻石斧(默认选中) 1=钻石剑 2=弓 3=弩 8=箭×5、副手盾、全套钻石甲（玩家同布局）；此前 slot0=剑/slot1=斧/箭在 slot4×64 与训练 kit 分布不一致，模型按槽位切斧/剑会拿错武器。
- `NeuralBridge`：yaw 每 tick `Mth.wrapDegrees` 归一化到 [-180,180]（此前无限累加）；`neural` 启用时把选中槽重置为 0（对应斧）。
- 无额外速度：`NeuralBridge` 不写 `deltaMovement`、不传送、不加推力，只写按键状态（Carpet action pack forward/strafing + shift/jump）与客户端一致的斜向归一化、使用物品/潜行减速、疾跑状态机；实测 6751 tick 闭环日志地面 p95 水平速度 0.234 < 疾跑上限 0.2806，超过 0.3 的样本全部是受击击退滞空（onground=false）。
- 对局 tick 输入与重置：`play_bot.py` 把 `tick_idx`（从 0 起）作为显式 `tick` 输入喂给网络，收到 mod 的 `{"type":"reset"}` 时窗口清空、`tick_idx=0`；`NeuralBridge` 在启用/重连时发送 `reset`，并新增 `/pvpbot neural <bot> reset` 供测试地图每场开局调用。
- 测试地图（26.3 `saves/Bot` 数据包 `bot_control`，由 `singleplayer/build_test_map.py` 生成）：半径 30 的圆形平台（直径 60），边界隐形屏障；玩家与 Bot1 在东西两端相距 47 格对视出生；玩家身后三个按钮/命令方块分别选择剑、盾斧、BUHC 套装，点击即重置双方状态、发对应 kit、传送到两端并重置模型 tick 输入。详见 `singleplayer/test-map.md`。

### 7.7 最新数据重训（2026-12-17，v7）与 Bot1 隔离

- 快照 2026-12-17 19:07:22：356 份非 Bot1 录制 → **412 场 / 307,676 tick**；截至 19:11 的 9 份 Bot1 原始录制移到 `pvprecorder/records_bot1/`，单独转换为 `recordings/seq/bot1/`（9 场 / 6,475 tick），训练集 `all_no_bot1_20261217` 中 Bot1 条目为 0。
- `recorder` 的 `RecorderManager.start` 已改为将单人测试地图 / 对手 Bot1 的录像写到 `records_bot1`；训练转换继续只读 `records/`。新 jar 已构建并在当前游戏关闭后自动部署。
- v7 沿用 M 预设与 v6 的窗口/优化/类别加权/背包换位配置，2500 步从零训练；最优 val step 2000、val loss 2.770（62 场 / 46,378 tick）。权重 `training/runs/seq_all_M_v7.pt`，默认策略服务已指向 v7。
- 完整数据分布、分头指标及命令见 `docs/seq-results-20261217.md`。

### 7.8 最新数据重训（2026-12-18，v9；不含 Bot1）

- 快照 2026-12-18 23:18:30：只读 `records/`，728 份录制 → **782 场 / 636,776 tick**（valid 全部）；BUHC 324、盾斧 420、剑 38；词表 149 项。
- Bot1 仍单独存放：`records_bot1/` 10 份 → `recordings/seq/bot1/`（10 场 / 6,957 tick），v9 训练集 Bot1 条目为 0。上一版 v8 的 `all_20261217_trim` 曾带入 10 场 Bot1，v9 已剔除。
- v9 沿用 2026-12-17 的 M 预设（16 头 + QKV MLP，10,828,913 参数）与优化配置，从零训练 5000 步；最优验证 step 2500、val loss 2.958（118 场 / 99,456 tick）。权重 `training/runs/seq_all_M16_v9.pt`。
- 策略服务已于 2026-12-18 23:37 重启并加载 v9；默认配置同步指向 v9。详细数据与评估见 `docs/seq-results-20261218-v9.md`。

### 7.9 8 层 Transformer 对照实验（2026-12-19，v10）

- 针对过拟合反馈，把 Transformer 从 6 层加到 **8 层**（其余 M 宽度、头数、QKV MLP、数据和超参不变），`train_bc.py` 新增 `--layers` 覆盖项；参数量 10,828,913 → 14,148,339。
- 使用与 v9 相同的 782 场 / 636,776 tick（Bot1=0）和相同验证划分（118 场 / 99,456 tick），3500 步，最优 step 3250、val loss 2.969（v9 为 2.958，基本持平）。jump/sprint/attack/right 与 inv_move macro-F1 提高，move/yaw/pitch/slot 略降。
- 权重 `training/runs/seq_all_M16L8_v10.pt`；服务已重启到 v10，默认配置同步指向 v10。详细结果见 `docs/seq-results-20261219-v10.md`。

## 8. 里程碑与风险

1. **M1（已完成）**：计划文档 + `SeqPolicyNet` 实现 + 因果性/缓存一致性/抽样测试；并已扩展 **43 槽完整背包 + `inv_move` 背包取物动作头 + 三模式（剑/盾斧/BUHC）元数据与均衡采样**。
   - 已验证（`python -m seq.test_seq`，12 项全部通过）：前向形状、因果性、单层窗口掩码、跨回合隔离、KV cache 与整段前向逐位一致（logits 误差 ~1e-8）、物品词表扩展、RAW 249 适配器前 41 维与旧 `cechy_ticku` 完全一致、chunk/stride 抽样与 padding/损失掩码、prev_action 对齐、`inv_move` 编解码与 325 类头、43 槽 BUHC 背包打包、模式元数据与 batch 均衡。
   - `python -m seq.train_bc --synthetic 2048 --preset S --steps 20` 冒烟训练通过（含分模式 val 输出，CPU 约 3 s）。
2. **M2（已完成）**：1.21.11 录制管线与数据 schema 落地；首批盾斧数据 83 局 / 88 段 / 47,819 tick 已转为 seq `.npz`（盾斧不读环境方块）。
3. **M3（进行中）**：BC 预训练已跑通（M 预设，正则化版 val loss 2.609，step 800 最优，分头与稀有类指标见 `docs/seq-results-shield-axe.md`）；本地闭环评估待接入。
4. **M4**：DAgger / 数据扩充，接入 UHC 物品词表与扩展动作头。
5. **M5**：PPO 微调与自博弈课程。

风险：
- 人类数据类别极不平衡（攻击/举盾/切槽/`inv_move` 稀疏，尤其 `inv_move` 绝大多数 tick 为 0）→ 加权采样 + 混合规则 bot/自博弈数据；`inv_move` 头可单独加权或对 0 类降权。
- 43 槽位 × 40 tick 的 item token 激活显存较高 → 已调小 item_dim，训练时按显存调 batch/chunk；必要时可只对变化槽位编码或分块。
- BUHC 的背包 UI 点击是连续多 tick 操作 → 统一解析为规范 `inv_move` swap 宏，避免模型学习无意义的界面停留。
- 离散视角档位与人类鼠标精度不匹配 → 预训练可用更细分箱或连续头，RL 阶段再对齐 ABI。
- 序列策略 PPO 的显存/吞吐 → 存 RAW 观测、重建窗口、截断 BPTT、KV cache。
- 1.21.11 与 26.3 观测/机制差异 → 特征 schema 版本化，录制与训练解耦（存原始字段、离线重算特征）。

## 9. 参考

- Mamba-3（ICLR 2026，CMU / Princeton / Together AI / Cartesia）：指数梯形离散化、复值状态、MIMO；作者建议检索任务用混合架构（Together AI 博客 / OpenReview）
- Gated DeltaNet / Kimi Delta Attention：Qwen3-Next 3:1 混合线性注意力、Kimi Linear 75% KV cache 降低
- RWKV-7、xLSTM、LFM2、Nemotron-H 混合架构公开资料
- nanochat / modded-nanogpt：现代小 Transformer 训练配方（RMSNorm、QK-Norm、RoPE、SwiGLU、Muon 等）
- ResFormer（value residual）、Attention Sink（StreamingLLM）公开论文

## 10. v11 更新（2026-12-19）

### 数据
- `training/recordings/seq/all_20261219/`：`records` + `records_bot1` 全量，`--mode all --include-env`。
  850 场 / 668,886 tick（全部 valid）：盾斧 465 场、BUHC 343 场、剑 42 场；含 Bot1 11 场 / 7,446 tick、12-19 新增 51+ 场。
- 每场新增 `aux` [N,2]：连续瞄准目标 `[dyaw/45, dpitch/20]`（裁剪到 ±1，UI tick 为 0），仅用于辅助损失。

### 模型（preset `M2`，10.7M 参数）
- `M2` = M（d_model 384、6 层、16 头/4 KV、QKV-MLP、item_dim 64）+ `item_queries 4→8`。
- **延迟条件化** `use_latency/n_delay`：`delay_emb = Embedding(n_delay, d_model)` 加到每 tick 融合 token；
  `sampler.shifted_labels(data, d)` 把动作标签 / `prev_action` / `aux` 整体平移 d 个 tick（跨回合末尾 -1）；
  `train_bc --delay-probs 0.7,0.2,0.07,0.03` 每个 chunk 采样 d∈{0..3}；`play_bot --delay 0` 默认。
- **辅助连续瞄准头** `aux_out=2`：`tanh(Linear(d_model,2))`，MSE 权重 0.1（`--aux-weight`）。
- 训练配方：`--ema-decay 0.999`（验证/保存用 EMA 权重）、6000 步余弦、其余同 v9（batch 8、chunk 64、stride 4、window 200、
  dropout 0.15、wd 0.1、class alpha 0.5、head weights 1×9 + inv_move 4、oversample 0.35、permute）。
- 推理：`OnlinePolicy` 改为 KV-cache 单步解码 + CPU 采样（见 `docs/latency-analysis.md`）。

### 负结果（保留为可选开关，最终 v11 未启用）
- `--factor-inv-move`（325 类 inv_move 头分解为 src 37 × dst 9 的乘积分布）：乘积形式无法表达
  src/dst 之间的相关性，叠加 325 类加权 CE 后 inv_move 损失居高不下（训练 loss 卡在 ~23、val loss ~4.6），
  已停用。
- `--label-smoothing 0.03`：PyTorch 的平滑项按目标类权重缩放，对 36 个非零权重类、权重最高 4.3 的 325 类
  inv_move 头把损失放大 ~1.6 倍（初始 inv_move CE 5.80→9.07），训练 loss 长期停在 21–23；最终训练改为 0。

## 11. v12 更新（2026-12-19 晚，最新全量数据重训）

- 数据快照 `training/recordings/seq/all_20261219b/`：`records` + `records_bot1` 全量（21:29），
  1,019 份录制 → 1,073 场 / 851,851 tick（全部 valid）；盾斧 585、BUHC 433、剑 55；Bot1 15 场；
  较 v11 快照 +223 场 / +182,965 tick。划分 912 训练 / 161 验证。
- 模型与 v11 同配置（preset M2，10,847,859 参数，延迟条件 + aux 瞄准回归 + EMA 0.999，6000 步），
  最优 step 6000，val loss 2.793；权重 `training/runs/seq_all_M2_v12.pt` / `.cw.json`。
- 公平对比（`seq.eval_compare`，新增 `--exclude-summary` 产出 `fresh` 子集）：双方都未训练过的
  `clean` 66 场 v11 2.8271 → v12 **2.7806**；`fresh` 39 场 2.9163 → **2.8224**；收益主要来自
  inv_move（macro-F1 .208 → .485）。`all`/`unseen` 上 v11 略低是因其训练时见过旧快照全量，属泄漏。
- 默认权重与策略服务已切到 v12（PID 23012，端口 25598，`runs/neural_bot_live_v12.log`）。
  详见 `docs/seq-results-20261219-v12.md`。

## 12. v13 更新（2026-12-19 深夜，最新全量数据重训）

- 数据快照 `training/recordings/seq/all_20261219c/`：`records` + `records_bot1` 全量（23:00），
  1,030 份录制 → 1,084 场 / 857,336 tick；盾斧 591、BUHC 438、剑 55；Bot1 15 场；
  较 v12 快照 +11 场 / +5,485 tick。划分 921 训练 / 163 验证。
- 模型与 v12 同配置（preset M2，10,847,859 参数，6000 步），最优 step 6000，val loss 2.778；
  权重 `training/runs/seq_all_M2_v13.pt` / `.cw.json`。
- 公平对比（v13 val 163 场均为 v12 未见过的场）：v12 2.7137 → v13 **2.7735**（+0.060）；
  unseen 82 场 2.7962 → 2.8412；new 49 场 2.8470 → 2.9001。新增 11 场未带来提升，
  各头 macro-F1 基本持平略降；按指令仍将默认权重切到 v13，v12 保留回退。
- 默认权重与策略服务已切到 v13（PID 43356，端口 25598，`runs/neural_bot_live_v13.log`）。
  详见 `docs/seq-results-20261219-v13.md`。

## 12. v14 更新（2026-12-21 凌晨，最新全量数据重训）

- 数据快照 `training/recordings/seq/all_20261221/`：`records` + `records_bot1` 全量（12-21 00:07），
  1,256 份录制 → 1,310 场 / 1,045,723 tick（全部 valid）；盾斧 690、BUHC 554、剑 66；Bot1 15 场；
  较 v13 快照 +226 场 / +188,387 tick。划分 1,113 训练 / 197 验证。
- 模型与 v13 同配置（preset M2，10,847,859 参数，延迟条件 + aux 瞄准回归 + EMA 0.999，6000 步），
  最优 step 6000，val loss 2.687；权重 `training/runs/seq_all_M2_v14.pt` / `.cw.json`。
- 公平对比：双方都未训练过的 `fresh` 36 场 v13 2.7976 → v14 **2.7800**（−0.018）；
  `clean` 62 场 v13 **2.7463** → v14 2.7582（+0.012）；整体基本持平（单 seed 波动内）。
  `all`/`unseen`/`new` 上 v13 更低是因其训练时见过旧快照 85% 数据，属泄漏。
- 默认权重与策略服务已切到 v14（PID 16684，端口 25598，`runs/neural_bot_live_v14.log`）。
  详见 `docs/seq-results-20261221-v14.md`。

## 13. v15 更新（2026-12-21 晚，最新全量数据重训）

- 数据快照 `training/recordings/seq/all_20261221b/`：`records` + `records_bot1` 全量（12-21 21:26–21:37），
  1,381 份录制 → 1,433 场 / 1,164,481 tick（全部 valid）；盾斧 726、BUHC 625、剑 82；Bot1 19 场 / 15,169 tick；
  较 v14 快照 +123 场 / +118,758 tick。划分 1,218 训练 / 215 验证。
- 模型与 v14 同配置（preset M2，10,847,859 参数，延迟条件 + aux 瞄准回归 + EMA 0.999，6000 步），
  最优 step 6000，val loss 2.832；权重 `training/runs/seq_all_M2_v15.pt` / `.cw.json`。
- 公平对比：双方都未训练过的 `fresh` 22 场 v14 2.3866 → v15 **2.3465**（−0.040）；`all`/`unseen`/`new`
  上 v14 更低是因其训练时见过旧快照 85% 数据（泄漏）。
- 默认权重与策略服务已切到 v15（PID 56284，端口 25598，`runs/neural_bot_live_v15.log`）。
  详见 `docs/seq-results-20261221-v15.md`。
- 对手视角数据：新增 `seq/opponent_dataset.py`（独立文件夹 `recordings/seq/opponent_20261221/`，
  只进训练集 `train_bc --opponent-data`），可行性、覆盖率与对照实验见 `docs/opponent-dataset.md`。
- 训练器内存优化：`load_npz` 两遍读入 + 预分配，训练时只保留 val 切片，避免全量数据在 16 GB 机器上存两份。
- v15o 对照（人类 + 1/2 对手视角数据，只进训练集）：每个验证点都比 v15 差（step 2000 3.222 vs 3.123），
  提前停止；对手视角数据不进策略 BC，保留独立文件夹作对手建模素材。

## 14. v16 更新（2026-12-22 深夜，破盾状态特征 + M4 大模型）

- 眩晕破盾审计（`docs/stun-audit.md`）：旧 532 维 state 丢弃了 `opp_blocking/opp_using`、盾冷却恒 0、
  事件头全 0；线上 v15 破盾全靠 mod 的 `shield-break axe selected` 兜底，自身被破盾后仍会在冷却期重按右键。
- 新增 `("stun", 4)` 状态组（`self_shield_cd, opp_shield_cd, opp_blocking, opp_using`），STATE_DIM 532→536；
  `pvprecorder` 与 `pvpbot1211` NeuralBridge 新增 `p.scd`（精确盾冷却比例）；旧录制按破盾签名推导；
  `play_bot` 跨 tick 传递 `stun_state`。`seq.test_recorder_dataset` 新增 `test_stun_features`。
- 数据快照 `training/recordings/seq/all_20261222/`：1,479 录制 → 1,531 场 / 1,256,262 tick（盾斧 762 / BUHC 667 /
  剑 102；Bot1 19 场）；划分 1,302 训练 / 229 验证。`self_cd>0.02` 247,969 tick、`opp_cd>0.02` 117,619 tick。
- 模型 preset **M4**（26,084,277 参数，2.4× M2）：d_model 512、8 层、16/4 头（head_dim 32）、item_dim 96、
  item_queries 12、两层状态编码 MLP（536→768→512）。`train_bc --preset M4`，7000 步，best step 7000 val 2.849。
- 公平对比（新快照同一 val）：fresh 16 场 v15 2.6698 → v16 **2.6054**（−0.064）；prevval 29 场 3.0197 → **2.9883**
  （−0.031）；all 2.7465 → **2.7274**。破盾条件化：冷却期无效右键率 0.0285 → 0.0208（人类 0.0139）。
- 训练器：chunk 池缓存 + 按模式直接采样（~0.2 s/step CPU 开销消失）、`shifted_labels` int16 缓存、每次刷新最优
  验证立即原子保存 checkpoint（防 OOM 丢权重）。默认权重与服务切到 v16（PID 45172，CPU 单步 13 ms）。
  详见 `docs/seq-results-20261222-v16.md`。

## 15. v17 更新（2026-12-25 晚，最新全量数据重训 + 仓库统一）

- 数据快照 `training/recordings/seq/all_20261225/`：1,802 录制 → 1,854 场 / 1,514,885 tick（全部 valid；
  盾斧 922 / BUHC 790 / 剑 142；Bot1 19 场）；较 v16 快照 +323 场 / +258,623 tick（+20.6%，其中 12-23 后新录
  298 场 / 235,561 tick）。划分 1,577 训练 / 277 验证。stun 覆盖：`self_cd>0.02` 307,915 tick、
  `opp_cd>0.02` 137,309、`opp_blocking` 225,573、`opp_using` 463,108。
- 模型与 v16 同配置（preset M4，26,084,277 参数），步数 7000 → 8000；最优 step 8000，val loss 2.627，
  训练循环 1,470 s。权重 `training/runs/seq_all_M4_v17.pt` / `.cw.json`。首次启动在 step 4600 被外部打断，
  从零重跑一次通过（同 seed 复现 step 4500 val 2.747）。
- 公平对比（新快照同一 val）：fresh 51 场 v16 2.8015 → v17 **2.7467**（−0.055）；prevval 27 场 2.7046 → 2.7141
  （+0.010）；all/unseen/new 基本持平（+0.002 / +0.000 / −0.001，且这三个子集对 v16 有旧数据泄漏优势）。
- 破盾条件化：破盾机会攻击倾向 0.380→0.361（人类 0.246）、对手被破盾窗口 0.274→0.262（人类 0.192）、
  自身冷却期右键按下率 0.0185→0.0183（人类 0.0121）、对手举盾时攻击倾向 0.136→0.132（人类 0.080），
  四项均比 v16 更接近人类。
- 仓库统一：`training/`（seq 训练+服务）、`mods/bot/`（pvpbot 1.21.11）、`mods/recorder/`（pvprecorder）、
  `tools/`（测试地图/部署脚本）、`docs/`、`legacy/26.3/` 合并为一个仓库 `BotUHC-for-MinecraftPVP`
  （GitHub `izwarm195/BotUHC-for-MinecraftPVP`，权重与录制数据不入库）。默认权重与服务切到 v17
  （`127.0.0.1:25598`，`--device cpu`，`runs/neural_bot_live_v17.log`）。
  详见 `docs/research/seq-results-20261225-v17.md`。
