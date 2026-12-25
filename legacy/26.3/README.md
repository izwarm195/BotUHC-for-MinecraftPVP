# legacy/26.3 — original PPO self-play stack (reference)

This directory keeps the original upstream research stack that BotUHC forked from
(SynthSarcasm/minecraft-pvp-neural-network, MIT). It is **not** used by the active 1.21.11
recording / behaviour-cloning / deployment pipeline; it is kept for reference and as groundwork for
the reinforcement-learning stage (see `docs/roadmap.md`).

| Path | Content |
|---|---|
| `pvpmost/` | Fabric 26.3 server mod: builds arenas, spawns Carpet fake players, steps the game tick-by-tick in lockstep with Python |
| `pvppilot/` | Fabric 26.3 client mod: plays the 26.3 network through a real client (assistant / pilot) |
| `training/` | PPO self-play training scripts (`train.py`), curriculum/exams (`new_stage6.py`, `exam*.py`), spectator/dashboard (`show.py`, `panel.py`, `panel_web/`), assistant bridge (`assistant.py`) — code identifiers are Polish |
| `docs/` | Upstream docs: `design.md`, `setup.md`, `results.md`, `glossary.md` |
| `servers/` | `start.sh` + `server.properties.template` for the show/training/eval servers (macOS / Java 25) |
| `assistant.command`, `stop_show.sh`, `show_for_friend.sh` | macOS helper scripts |

Notes:
- The 26.3 stack uses a different observation/action space (508-dim state, 9 heads) and a different
  Minecraft version from the 1.21.11 `training/seq` pipeline; do not mix checkpoints between them.
- Paths inside these files assume the original repository layout (scripts expect to be run from
  `legacy/26.3/training`, mods from `legacy/26.3/pvpmost` / `legacy/26.3/pvppilot`).
- `third_party/pvpbot26` (the rule-based opponent used in 26.3 stage 6) has been removed.
