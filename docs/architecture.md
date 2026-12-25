# Architecture

## The three sides

```
┌────────────────────────────── recording side ──────────────────────────────┐
│  Minecraft 1.21.11 client + mods/recorder (pvprecorder)                    │
│  • auto-detects duels on supported servers (cntier / cnpvp / mcbi / …)     │
│    and on the singleplayer test map (lever switch)                         │
│  • writes one .jsonl.gz per duel/round: meta + per-tick state/inputs       │
│    (p / inv / blocks / terrain / near / ui / in / mouse)                   │
│  • optional auto-battle: acts as TCP client of the policy server           │
│    (the bot account's own client is driven by the model)                   │
└────────────────────────────────────────────────────────────────────────────┘
                                   │  .jsonl.gz
                                   ▼
┌────────────────────────────── training side ───────────────────────────────┐
│  training/seq (Python)                                                     │
│  recorder_dataset.py : recordings -> matches (.npz)                        │
│     536-dim state (seq/features.py), 43-slot item tokens, 10 action heads  │
│     (move, jump, sprint, attack, sneak, yaw, pitch, slot, right, inv_move) │
│  train_bc.py         : behaviour cloning (presets S/M/M2/M4), EMA, aux aim │
│  eval_compare.py / audit_stun.py / eval_wins.py / audit_recorder.py        │
│  play_bot.py         : local TCP policy server (127.0.0.1:25598)           │
│     obs (same schema as recorder) -> action [10 ints] per tick             │
└────────────────────────────────────────────────────────────────────────────┘
                                   │  TCP JSON lines (NeuralBridge protocol)
                                   ▼
┌────────────────────────────── deployment side ─────────────────────────────┐
│  mods/bot (pvpbot, Fabric 1.21.11 server-side)                             │
│  • /pvpbot spawn <name>   Carpet fake player                               │
│  • /pvpbot neural <bot> [port] | reset | stop                              │
│  • NeuralBridge: builds the observation at END_SERVER_TICK, applies the    │
│    action at START_SERVER_TICK of the next tick (vanilla-accurate input:   │
│    movement/sprint state machine, block placement, attack press edges,     │
│    crit fallDistance fix, axe auto-switch vs raised shields)               │
│  • BotSkin: copies the real player's skin onto the bot                     │
│  • shield fixes: Paper-style blocked-hit skip, offhand axe shield cooldown │
│    restore, no shield recoil on the attacker                              │
└────────────────────────────────────────────────────────────────────────────┘
```

The recorder mod doubles as a deployment path on real servers (its auto-battle mode drives the
player's own client through the same `play_bot` TCP protocol), while `mods/bot` is the deployment
path used on the singleplayer test map (and any server with Carpet).

## NeuralBridge protocol (1.21.11)

One JSON object per line over TCP; the mod is the client, Python is the server on `127.0.0.1:<port>`.

| Direction | Message |
|---|---|
| mod → python | `{"type":"hello","bot":"Bot1","items":{id:name},"effects":{id:name}}` |
| mod → python | `{"type":"reset"}` (on connect and on `/pvpbot neural <bot> reset`) |
| mod → python | `{"type":"obs","id":N,"p":{…},"inv":{…},"blocks":[…],"water":[…],"lava":[…],"cobweb":[…],"terrain":[…],"near":[…],"ui":{…}}` |
| python → mod | `{"id":N,"a":[10 action indices]}` — movement, jump, sprint, attack, sneak, yaw bin, pitch bin, hotbar slot, right button, inventory move |

The observation schema is shared with the recorder (`pvprecorder` v2), so the same
`recorder_dataset.build_state` / `build_items` code builds features offline and online.

## Data flow details

- **Recording** (`mods/recorder`): tick = state after the tick's action + raw inputs of that tick;
  labels are aligned by one tick (row for state[t] gets input of t+1).
- **Dataset** (`training/seq/recorder_dataset.py`): splits multi-match recordings into one match per
  `.npz`, drops pre/post-round ticks, encodes the 10 action heads, keeps inventory-screen ticks with
  only `inv_move`. A snapshot is a directory of `.npz` files + `summary.json` + `vocab.json`.
- **Training** (`training/seq/train_bc.py`): chunks sampled over episodes with `split_episodes`
  (val_frac 0.15, seed 0), delay-conditioned (0-3 ticks), EMA weights, optional class-weight
  calibration file `<ckpt>.cw.json` used by the policy server to undo class-weight bias.
- **Serving** (`training/seq/play_bot.py`): rolling 200-tick window + KV cache, match-tick input,
  `{"type":"reset"}` clears the window; `--log-obs` writes per-tick obs/action JSONL for debugging.

## Legacy 26.3 stack

`legacy/26.3/` holds the original upstream research stack (Java 26.3 `pvpmost` server arena mod,
`pvppilot` client assistant mod, PPO self-play training scripts `train.py` / `show.py` / `assistant.py`
and their docs). It uses a different observation/action space (508-dim state, 9 heads) and is not
connected to the 1.21.11 behaviour-cloning pipeline; it is kept as reference and as groundwork for
the reinforcement-learning stage.
