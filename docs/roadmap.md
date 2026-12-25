# Roadmap

The project is built in three stages. Everything is intended to end up in one mod; until then the
components stay separate (`mods/bot`, `mods/recorder`, `training/`).

## Stage 1 — Pretrained model (current)

- Sequence policy (`training/seq`, preset M4, ~26M parameters) trained by behaviour cloning on
  human 1.21.11 duel recordings (shield-axe / BUHC / sword kits).
- Local policy server (`play_bot.py`) and two deployment paths: `mods/bot` (Carpet fake player in
  singleplayer test map) and `mods/recorder` auto-battle (real servers).
- Recording pipeline (`mods/recorder`) and dataset conversion (`seq.recorder_dataset`).
- Current checkpoint: `seq_all_M4_v17.pt` (see `docs/research/seq-results-20261225-v17.md`).

## Stage 2 — Fine-tune on your own recordings, with a GUI

Goal: a user who can play Minecraft records their own duels and gets a personalised policy without
touching the command line.

Planned shape (not implemented yet):

- **One desktop app** (Python, ships the `training/seq` package) with a simple flow:
  1. *Record* — install `mods/recorder`, play duels; the app shows detected recordings and a
     dataset summary (matches, ticks, kits, opponents).
  2. *Fine-tune* — one button starts `recorder_dataset` conversion + `train_bc --init <pretrained>`
     with conservative defaults (small LR, few hundred steps, validation split on the user's own
     matches); progress and validation loss are shown live.
  3. *Play* — start/stop the local policy server with the fine-tuned checkpoint.
- Checkpoints stay local (`training/runs/`); the GUI never uploads recordings or weights.

Needed code changes:
- `train_bc.py`: `--init <ckpt>` warm-start (load weights, reset optimizer/EMA, fresh step counter).
- A thin job runner / state file so the GUI can start, monitor and stop conversion and training.
- Packaging (PyInstaller or a small local web UI) once the flow is stable.

## Stage 3 — Reinforcement learning on top of the pretrained model

Goal: continue improving the pretrained policy by playing instead of imitating.

- The 1.21.11 environment already provides what RL needs: Carpet fake players driven tick-by-tick
  through the NeuralBridge protocol (`mods/bot`), deterministic server-side stepping, and a
  self-play setup (two bots, one policy server each) or bot-vs-human recordings as a reference.
- Open questions to settle before implementation: reward shaping (damage, shield breaks, win/loss),
  episode control (duel start/reset via `/pvpbot neural <bot> reset`), throughput (server tick
  pacing vs. policy latency), and keeping the BC policy as a KL/behaviour anchor.
- The RL loop is built on the same 1.21.11 stack (mods/bot + training/seq); no separate legacy stack is kept.

## Stage 4 — One mod

Merge the deployment mods into a single Fabric mod (`mods/bot` + `mods/recorder` features:
record, auto-battle, neural bot, test-map helpers) with one config file and one build.
