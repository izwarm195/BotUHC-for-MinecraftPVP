# 延迟分析与训练/推理适配（2026-12-19）

三条链路：录制（客户端 20 Hz）→ 训练（离线）→ 在线推理（mod ↔ Python 策略服务）。
本文件只讨论与"延迟"有关的测量和改动；模型结构与重训见 `seq-results-20261219-v11.md`。

## 1. 推理延迟：优化前 vs 优化后

优化前 `training/seq/play_bot.py` 每 tick 做两件浪费的事：
1. 把整个 200 tick 窗口（`state [1,200,532]` + item tokens ≈ 0.5 MB）重新 `np.stack` 并拷到 GPU，
   再整窗前向一次（200× 冗余计算）；
2. 采样时 10 个头各自在 GPU 上 `torch.multinomial`（10 次同步）。

`bench_latency.py`（RTX 5060 Laptop 8 GB，与运行中的游戏共享 GPU）与真实 tick 上的 `OnlinePolicy.step` 计时：

| 路径 | v8 (6 层, 10.8M) | v10 (8 层, 14.1M) |
|---|---:|---:|
| 整窗前向 (GPU, 中位/p90) | 10.5 / 13.7 ms | 18.9 / 27.1 ms |
| KV-cache 单步 (GPU, 中位/p90) | 9.3 / 16.2 ms | 12.1 / 16.3 ms |
| 整窗前向 (CPU, 中位/p90) | 24.2 / 25.3 ms | 31.8 / 32.5 ms |
| KV-cache 单步 (CPU, 中位/p90) | 9.1 / 9.3 ms | 11.9 / 12.4 ms |

`OnlinePolicy.step` 全流程（JSON→特征 0.24 ms + 网络 + 采样）：

| 设备 | 优化前（整窗） | 优化后（KV cache + CPU 采样） |
|---|---:|---:|
| CUDA | 中位 30.3 / p90 37.2 ms | **中位 12.3 / p90 16.3 ms**（v10）；**v11 中位 8.3 / p90 15.5 ms** |
| CPU | 中位 18.1 / p90 23.1 ms | 中位 13.0 / p90 13.8 ms（v10）；v11 中位 9.0 / p90 10.2 ms |

改动（`seq/play_bot.py`）：
- `OnlinePolicy` 持有 `KVCache`，每 tick 只把最新 1 个 tick 送入 `net.step`（RoPE 绝对位置随缓存递增，
  cache 只保留最近 `window-1=199` 个 K/V，加上当前共 200 个，与训练时的滑窗掩码等价）；
- 采样移到 CPU：一次 D2H 拷贝 logits（几百个 float）+ 10 个极小分布；
- 等价性：随机输入整窗前向 vs 逐步 KV 解码，logits 最大误差 **1.05e-5**（见 `test_seq.test_kv_cache_equivalence`，
  以及新增的带 delay 条件的逐步一致性测试）；`test_seq` 15 项全过。

### 实测在线 tick 间隔（优化前，`runs/neural_obs_all.jsonl` 304,883 个 tick）

```
dt ms: mean 49.79  p50 50.00  p90 59.70  p99 73.20  max 965.2
dt > 55 ms 的比例: 18.6%   dt > 100 ms: 0.12%
```

原因：`pvpbot-1.21.11` 的 `NeuralBridge.onEndTick` 在**服务端线程**同步发送 obs 并
`readResponse`（SO_TIMEOUT 150 ms）。Python 慢于 50 ms 时，整个服务端 tick 被拖长 → 集成服务器掉 TPS、
游戏"慢动作"；超过 150 ms 还会超时丢动作并 `clearControls`。优化后单步 8–12 ms（p90 10–16 ms），
远低于 50 ms 预算，tick 不再被拉伸；`play_bot` 的 `--log-obs` 现在每个 obs 记录 `lat_ms`，可在线核对。

## 2. 服务器延迟

两条在线执行路径，延迟模型不同：

| 路径 | 观察 | 动作生效 | 服务器 ping 的影响 |
|---|---|---|---|
| 客户端 AutoBattle（`pvprecorder`，联机服务器） | 客户端 END tick 采样 → 异步 socket → 下个 START tick 应用 | 客户端输入在 tick t+1 发出，经 ping/2 到服务端 | 人类录像也是客户端视角：看到的状态已延迟 ping/2，动作也延迟 ping/2 到服务端。**策略与人类经历完全相同的 ping 路径**，训练映射 `state[t] → action[t+1]` 已隐含该延迟 |
| 服务端 NeuralBridge（`pvpbot`，单人测试场） | 服务端 END tick 采样 | 服务端下一 tick START 应用 | ping = 0（同机集成服务器），训练里 singleplayer 录像同样为 0 ping |

结论：
- **联机不需要为 ping 额外改训练**：bot（客户端 mod）和录制时的人类走同一条延迟链路；唯一额外延迟是推理耗时。
  优化前推理 30–37 ms 时，若偶发超过 END→START 间隔（~50 ms），AutoBattle 的 `pendingAction.id` 会跳过该 obs
  （动作直接丢失而不是延后），表现为掉帧/抽动；优化到 12 ms 后基本消除。
- **服务端路径**的延迟就是服务端 tick 拉伸（见上节），不是丢 tick。
- 录制 mod 新增 `ping` 字段（`TickSampler`，来自 tab list 的 `getLatency()`），以后可以按 ping 分组统计人类行为，
  也可以把 ping 作为可选条件特征（本轮数据里没有历史 ping，未使用）。

## 3. 训练适配：延迟条件化 + 随机延迟增广

虽然当前延迟已经 <1 tick，但为了对慢机器、GC 抖动、服务器卡顿保持鲁棒，训练端加入了**显式延迟条件**：

- 定义：标准对齐（d=0）是 `state[t] → action[t+1]`（与两个 mod 的实现一致）。若链路再多 d 个 tick 延迟，
  则从 `state[t]` 选出的动作在 t+1+d 生效，目标应为 `action[t+1+d]`。
- 实现：
  - `SeqConfig.use_latency / n_delay`：`delay_emb = Embedding(n_delay, d_model)` 加到每 tick 融合 token；
  - `sampler.shifted_labels(data, d)`：把标签、`prev_action`、`aux` 目标整体平移 d（跨回合末尾置 -1），
    按 `(data, d)` 缓存；
  - `train_bc --delay-probs 0.7,0.2,0.07,0.03`：每个 chunk 按该分布采样 d∈{0,1,2,3} 并写入 batch 的 `delay`；
  - 在线：`play_bot --delay 0`（默认，当前 12 ms 推理对应的档位）；若目标机器推理 p90 接近或超过 50 ms，
    改为 `--delay 1` 即可使用训练好的 d=1 行为。
- 其它与延迟相关的训练改动：
  - `--aux-weight 0.1`：辅助连续瞄准回归（`aux` = `[dyaw/45, dpitch/20]`，tanh 输出），给最弱的 yaw/pitch 头
    更密的监督信号；
  - `--ema-decay 0.999`：验证与最终权重使用 EMA，降低验证 loss 抖动（在线采样更稳）；
  - `--label-smoothing 0.03`：抑制 15 类 yaw/9 类 pitch 等头的过度自信。

## 4. 复现

```powershell
cd training
py -3.13 bench_latency.py runs/seq_all_M16_v8.pt runs/seq_all_M16L8_v10.pt   # -> runs/latency_bench.json
py -3.13 -m seq.test_seq                                                      # KV cache 等价性等 15 项
```
