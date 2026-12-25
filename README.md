# BotUHC for Minecraft PvP

A Minecraft Java PvP bot project. It combines a **pretrained sequence policy** that fights with basic BUHC
skills, a **recording mod** that turns real duels into training data, and an **in-game bot mod** that plays
the policy tick-by-tick through a local Python server.

The whole pipeline lives in this single repository:

```
record  ──▶  convert  ──▶  train  ──▶  serve  ──▶  play
pvprecorder  recorder_dataset  train_bc  play_bot  pvpbot / pvprecorder auto-battle
```

## Project scope

The goal is one project that can do all of the following:

1. **Ship a pretrained model** — *available now*: an M4 sequence policy (26.1M parameters) trained by
   behaviour cloning on human duel recordings (shield-axe / BUHC / sword), served by `training/seq/play_bot.py`.
2. **Fine-tune on the user's own recordings** — *next*: record duels with the recorder mod, convert them
   with the same dataset pipeline and fine-tune the pretrained checkpoint, with a user-friendly GUI.
3. **Continue training with reinforcement learning** — *planned*: start from the pretrained policy and
   improve it with RL.

Everything is meant to end up in a single mod. Until then the components stay separate
(`mods/bot`, `mods/recorder`, `training/`), as laid out below.

## Repository map

| Path | Side | Content |
|---|---|---|
| `mods/bot/` | deployment | **pvpbot** (Fabric 1.21.11, server-side): Carpet fake-player bot driven tick-by-tick by the policy server (NeuralBridge TCP protocol), skin sync, shield/crit fixes |
| `mods/recorder/` | recording | **pvprecorder** (Fabric 1.21.11, client-side): records duels to `.jsonl.gz`, optional auto-battle through the policy server |
| `training/` | training | Python package `seq/`: dataset conversion (`recorder_dataset`), BC training (`train_bc`), evaluation (`eval_compare`, `audit_stun`, `eval_wins`), policy server (`play_bot`), model/tests |
| `tools/` | ops | `singleplayer/` test-map builder & scripts, `deploy/` jar deploy scripts, `run_policy.ps1`, `monitor-match.ps1` |
| `docs/` | docs | [architecture](docs/architecture.md), [roadmap](docs/roadmap.md), and `research/` (detailed experiment log, Chinese) |
| `legacy/26.3/` | reference | The original 26.3 PPO self-play stack (`pvpmost` arena server mod, `pvppilot` client mod, PPO training scripts, old docs). Kept for reference / RL groundwork, not used by the 1.21.11 pipeline |

## Quick start (current pipeline)

Requirements: Java 21, Python 3.12+ with PyTorch (CUDA recommended), Minecraft 1.21.11 + Fabric Loader 0.18.4+
with Fabric API and Carpet 1.21.11.

1. **Model weights** are published as GitHub Releases, not committed (weights and recordings are large).
   Put the checkpoint and its class weights into `training/runs/`, e.g.
   `runs/seq_all_M4_v17.pt` + `runs/seq_all_M4_v17.cw.json`.
2. **Policy server** (listens on `127.0.0.1:25598`):
   ```bash
   cd training
   py -3.13 -m seq.play_bot --ckpt runs/seq_all_M4_v17.pt --class-weights runs/seq_all_M4_v17.cw.json --port 25598 --device cpu
   ```
   or `training/run_policy.ps1`.
3. **Build the mods** (each is its own Gradle project; `mods/bot/libs/` needs
   `fabric-carpet-1.21.11-*.jar`, which is not committed):
   ```bash
   cd mods/bot && ./gradlew build
   cd ../recorder && ./gradlew build
   ```
4. **Play**:
   - *Singleplayer test map*: `py -3.13 tools/singleplayer/build_test_map.py --target 1.21.11`, then in the
     `Bot` world the duel buttons start `Bot1` (pvpbot) against you. See `tools/singleplayer/test-map.md`.
   - *Real servers*: pvprecorder's auto-battle connects the client to the policy server; recordings land in
     `<gameDir>/pvprecorder/records/`.

Detailed guides: [training/README.md](training/README.md), [mods/bot/README.md](mods/bot/README.md),
[mods/recorder/README.md](mods/recorder/README.md), [tools/singleplayer/test-map.md](tools/singleplayer/test-map.md).

## Data and weights

- Recordings (`training/recordings/`), training runs (`training/runs/`) and checkpoints (`*.pt`) are **not**
  in git; see `.gitignore`.
- Dataset conversion: `py -3.13 -m seq.recorder_dataset --records "<records>,<records_bot1>" --mode all --include-env --out recordings/seq/<snapshot>`

## License

MIT ([LICENSE](LICENSE)). `mods/bot/` is derived from [Stepan1411/pvp-bot-fabric](https://github.com/Stepan1411/pvp-bot-fabric)
and keeps its Unlicense. Other bundled files: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Not an official Minecraft product. Not approved by or associated with Mojang or Microsoft.
