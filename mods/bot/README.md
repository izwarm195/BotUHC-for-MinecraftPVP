# PVP Bot (1.21.11)

A Carpet fake-player bot whose inputs come tick-by-tick from a Python policy over a local TCP
connection (`NeuralBridge`). Built for the 1.21.11 neural test map; it is a trimmed, English-only
rewrite of [Stepan1411/pvp-bot-fabric](https://github.com/Stepan1411/pvp-bot-fabric) v0.0.15 with the
rule-based AI, factions, kits, paths, stats, client networking and multi-language wiki removed.

## Requirements

- Minecraft 1.21.11, Fabric Loader 0.18.4+, Fabric API 0.141.1+1.21.11
- Carpet 1.21.11 (`libs/fabric-carpet-1.21.11-1.4.194+v251223.jar` is on the compile classpath)

## Build

```bash
./gradlew build
# -> build/libs/pvpbot1211-0.0.15-pvp1211.jar
```

Copy the jar into the instance's `mods/` directory.

## Commands

| Command | Description |
|---|---|
| `/pvpbot spawn <name>` | Spawn a Carpet fake player at the command source's position and track it |
| `/pvpbot adopt <name>` | Track an already-online player |
| `/pvpbot neural <bot> [port]` | Hand the bot to the Python policy (default port `25598`) |
| `/pvpbot neural <bot> reset` | Start a new episode (clears the policy context, tick input -> 0) |
| `/pvpbot neural <bot> stop` | Pause neural control and release all inputs |
| `/pvpbot remove <name>` | Clear and kill a tracked bot |
| `/pvpbot removeall` | Remove every tracked bot |
| `/pvpbot list` | List tracked bots |

## Neural bridge protocol

One JSON object per line; the mod is the TCP client, Python is the server on `127.0.0.1:<port>`.

- mod -> python:
  - `{"type":"hello","bot":"Bot1","items":{id:name},"effects":{id:name}}`
  - `{"type":"reset"}` on connect and after `/pvpbot neural <bot> reset`
  - `{"type":"obs","id":N,"p":{...},"inv":{...},"blocks":[...],"water":[...],"lava":[...],"cobweb":[...],"terrain":[...],"near":[...],"ui":{...}}`
- python -> mod: `{"id":N,"a":[10 action indices]}` (movement, jump, sprint, attack, sneak, yaw bin, pitch bin, hotbar slot, right button, inventory move)

The observation is sampled at `END_SERVER_TICK` and the action is applied at `START_SERVER_TICK` of the
next tick. The schema is identical to `pvprecorder` and the 26.3 training bridge, so the Python
`seq.play_bot` side needs no changes.

## Behaviour notes

- **Bot lifecycle**: bots are plain Carpet fake players (`/player <name> spawn ...`). Dead bots and
  bots whose entity has been missing for 5 consecutive checks (every 10 ticks) are forgotten and
  killed.
- **Skin sync** (`BotSkin` + `PlayerManagerMixin` + `PlayerEntityGameProfileMixin`): the first real
  player's `textures` property is copied onto the bot's `GameProfile` before the join packet is
  broadcast, and refreshed every tick.
- **Crit fix**: when the policy attacks while falling legally (off ground, falling, not sprinting,
  no water/climb/vehicle/blindness, attack charge > 0.9), `fallDistance` is raised to 1.0 before
  `attack()` so Carpet fake players land the crit vanilla would give a real client.
- **Shield-break**: if the target is blocking and the policy attacks with a non-axe item, the
  hotbar axe is selected for that click only.
- **Shield fixes** (`ShieldStunMixin`, `ShieldStunFix`, `ShieldAttackerKnockbackMixin`):
  Paper-style skip of the damage tick when a shield fully blocks a hit (works for Carpet fake
  players too), axe shield cooldown still applied even while the attacker uses an item, and the
  vanilla shield recoil on the attacker is removed.

## Layout

```
src/main/java/org/pvpbot/
  PvpBotMod.java            mod entrypoint (commands, tick hooks)
  bot/BotRegistry.java      tracked fake players: spawn, adopt, remove, dead-bot cleanup
  bot/BotTicker.java        end-of-tick maintenance: cleanup, skin sync, neural observation
  bot/BotSkin.java          copies the real player's skin onto bots
  bot/NeuralBridge.java     TCP protocol, observation builder, action application
  bot/GameProfileSetter.java duck interface for the profile-swap mixin
  command/PvpBotCommand.java /pvpbot command tree
  fix/ShieldStunFix.java    axe shield cooldown when the attacker is using an item
  mixin/                    PlayerManager, PlayerEntity, LivingEntity (shield) and Entity accessor mixins
```

## License

Unlicense, same as the upstream project. Original bot by Stepan1411.
