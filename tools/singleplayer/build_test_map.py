"""Generate the singleplayer test-map datapack functions (circular arena, 3 kits, tick reset).

Supports two targets (see TARGETS):
  - 26.3   -> versions/fabric-loader-0.19.5-26.3/saves/Bot  (pack format 121, 26.3 gamerule names)
  - 1.21.11 -> versions/1.21.11-Fabric/saves/Bot            (pack format 94.1; also writes level.dat)
Run:  py -3.13 singleplayer/build_test_map.py [--target 1.21.11]

Arena: flat circular floor radius 30 at y=-61 (stand y=-60), barrier ring just outside, player at the west end
and Bot1 at the east end facing each other (distance 47 blocks, inside the 48-block opponent tracking range).
Three kit command blocks (with buttons and readable signs) behind the player's start; each starts a fresh duel:
  - sword: diamond_sword + iron_sword + diamond armor
  - shield_axe: diamond_axe, diamond_sword, bow, crossbow, arrow x5 (slot 9), shield, diamond armor
  - buhc: UHC kit (water/lava buckets, golden apples, cobweb, cobblestone, planks, pickaxe, ...), shield, armor
Every duel: clears the arena (blocks, water, lava, cobweb, fire, dropped entities), respawns/heals both, gives the
kit, teleports both to opposite ends and calls `pvpbot neural Bot1 reset` so the model's match-tick input is 0.
No mob spawning, no natural regeneration; a tick function stops the duel as soon as either side dies.
"""
import argparse
import gzip
import json
import math
import struct
import time
from pathlib import Path

GAME = Path(r"D:/.minecraft")
TARGETS = {
    "26.3": {
        "save": GAME / "versions/fabric-loader-0.19.5-26.3/saves/Bot",
        "pack_format": 121,
        "write_level": False,
        "build_version": 3,
        "build_on_load": True,
        "build_on_tick": False,
    },
    "1.21.11": {
        "save": GAME / "versions/1.21.11-Fabric/saves/Bot",
        "pack_format": [94, 1],
        "write_level": True,
        "data_version": 4671,
        "version_name": "1.21.11",
        # 1.21.11 runs #minecraft:load before the level exists, so world edits from load fail silently while the
        # scoreboard marker still gets set; build the arena from the tick function once a real player is online.
        # v5: recording lever switch recessed at the spot dug out behind the kit console.
        "build_version": 5,
        "build_on_load": False,
        "build_on_tick": True,
    },
}
PACK = FUNC = TAG = None   # set by select_target()
SAVE_DIR = None
TARGET = "26.3"


def select_target(name):
    global TARGET, SAVE_DIR, PACK, FUNC, TAG, BUILD_VERSION
    TARGET = name
    BUILD_VERSION = TARGETS[name]["build_version"]
    SAVE_DIR = TARGETS[name]["save"]
    PACK = SAVE_DIR / "datapacks/bot_control"
    FUNC = PACK / "data/bot_control/function"
    TAG = PACK / "data/minecraft/tags/function"

R = 30                    # arena radius
FLOOR_Y = -61             # top floor block y (players stand at y=-60)
CLEAR_TOP_Y = -30         # clear everything from y=-60 up to here on every reset
WALL_R = R + 1.5          # barrier ring outer radius
WALL_H = 4
# Arena centre: at the spot the Bot save's player was actually standing at (around -375, 244), not at 0,0.
CX, CZ = -368, 246
PLAYER_START = (CX - 23.5, -60.0, CZ + 0.5)
BOT_START = (CX + 23.5, -60.0, CZ + 0.5)
BUILD_VERSION = 3
# Recording switch: a lever recessed in the floor one block west of the middle kit command block, in the
# spot the player dug out. Flipped ON, pvprecorder auto-records every duel against Bot1; OFF stops it.
SWITCH_POS = (CX - 29, FLOOR_Y, CZ)   # (-397, -61, 246), lever sits on the dirt block below the floor
SWITCH_FACING = "east"


def lever_state(on):
    return f"minecraft:lever[face=floor,facing={SWITCH_FACING},powered={'true' if on else 'false'}]"

# The fake player Bot1 is in @a too, so scheduled functions (which run from the server, not from the player)
# must never use @p: select the real player explicitly.
PSEL = "@a[name=!Bot1]"

ARMOR = [
    ("armor.head", "minecraft:diamond_helmet"),
    ("armor.chest", "minecraft:diamond_chestplate"),
    ("armor.legs", "minecraft:diamond_leggings"),
    ("armor.feet", "minecraft:diamond_boots"),
]
# Crossbows start loaded (one arrow in the charged_projectiles component), matching the 1.21.11 arena kits.
CROSSBOW = 'minecraft:crossbow[minecraft:charged_projectiles=[{id:"minecraft:arrow",count:1}]]'
KITS = {
    "sword": {
        "label": "剑 Sword",
        "hotbar": [(0, "minecraft:diamond_sword", 1), (1, "minecraft:iron_sword", 1)],
        "inv": [], "offhand": None, "armor": True,
    },
    "shield_axe": {
        "label": "盾斧 Shield Axe",
        "hotbar": [(0, "minecraft:diamond_axe", 1), (1, "minecraft:diamond_sword", 1),
                   (2, "minecraft:bow", 1), (3, CROSSBOW, 1), (8, "minecraft:arrow", 5)],
        "inv": [], "offhand": "minecraft:shield", "armor": True,
    },
    "buhc": {
        "label": "BUHC (UHC)",
        "hotbar": [(0, "minecraft:diamond_axe", 1), (1, "minecraft:diamond_sword", 1),
                   (2, "minecraft:bow", 1), (3, CROSSBOW, 1),
                   (4, "minecraft:water_bucket", 1), (5, "minecraft:lava_bucket", 1),
                   (6, "minecraft:golden_apple", 8), (7, "minecraft:cobweb", 8),
                   (8, "minecraft:cobblestone", 64)],
        "inv": [(3, "minecraft:water_bucket", 1), (4, "minecraft:water_bucket", 1),
                (5, "minecraft:water_bucket", 1), (8, "minecraft:arrow", 10),
                (13, "minecraft:lava_bucket", 1), (19, "minecraft:diamond_pickaxe", 1),
                (22, "minecraft:gold_nugget", 2), (26, "minecraft:cherry_planks", 64)],
        "offhand": "minecraft:shield", "armor": True,
    },
}

GAMERULES = [
    "gamerule spawn_mobs false",
    "gamerule spawn_monsters false",
    "gamerule spawn_patrols false",
    "gamerule spawn_wandering_traders false",
    "gamerule spawn_phantoms false",
    "gamerule natural_health_regeneration false",
    "gamerule immediate_respawn true",
]


def give_kit(target, kit):
    lines = []
    for slot, item, cnt in kit["hotbar"]:
        lines.append(f"item replace entity {target} hotbar.{slot} with {item} {cnt}")
    for slot, item, cnt in kit["inv"]:
        lines.append(f"item replace entity {target} inventory.{slot} with {item} {cnt}")
    if kit["offhand"]:
        lines.append(f"item replace entity {target} weapon.offhand with {kit['offhand']}")
    if kit["armor"]:
        for slot, item in ARMOR:
            lines.append(f"item replace entity {target} {slot} with {item}")
    return lines


def circle_rows():
    for dz in range(-R, R + 1):
        w = int(math.floor(math.sqrt(R * R - dz * dz)))
        yield dz, w


def floor_and_clear(clear_top):
    lines = []
    for dz, w in circle_rows():
        z = CZ + dz
        lines.append(f"fill {CX - w} {FLOOR_Y} {z} {CX + w} {FLOOR_Y} {z} minecraft:smooth_stone")
        lines.append(f"fill {CX - w} {FLOOR_Y + 1} {z} {CX + w} {clear_top} {z} minecraft:air")
    return lines


def console_place():
    lines = ["# kit console: command block + east-facing button + readable sign (front/back text, faces east)"]
    console = [("duel_sword", -3, "剑 Sword"), ("duel_shield_axe", 0, "盾斧 Shield Axe"), ("duel_buhc", 3, "BUHC UHC")]
    for fn, dz, label in console:
        z = CZ + dz
        x = CX - 27
        lines.append(f"setblock {x} {FLOOR_Y + 1} {z} minecraft:command_block")
        lines.append(f'data merge block {x} {FLOOR_Y + 1} {z} {{Command:"function bot_control:{fn}"}}')
        lines.append(f"setblock {x + 1} {FLOOR_Y + 1} {z} minecraft:oak_button[face=wall,facing=east]")
        lines.append(f"setblock {x} {FLOOR_Y + 2} {z} minecraft:oak_sign[rotation=12]")
        # build SNBT string list explicitly to avoid quoting mistakes
        m1 = '{"text":"' + label + '"}'
        m2 = '{"text":"右键按钮开始"}'
        m0 = '{"text":""}'
        q = '"'
        color = q + "black" + q
        snbt = ("{front_text:{messages:['" + m1 + "','" + m2 + "','" + m0 + "','" + m0 + "'],color:" + color
                + ",has_glowing_text:0b},back_text:{messages:['" + m1 + "','" + m2 + "','" + m0 + "','" + m0
                + "'],color:" + color + ",has_glowing_text:0b}}")
        lines.append(f"data merge block {x} {FLOOR_Y + 2} {z} {snbt}")
    sx, sy, sz = SWITCH_POS
    lines.append("# recording switch lever in the recessed floor spot; state restored from #lever bot_arena")
    lines.append(f"execute unless score #lever bot_arena matches 1 run setblock {sx} {sy} {sz} {lever_state(False)}")
    lines.append(f"execute if score #lever bot_arena matches 1 run setblock {sx} {sy} {sz} {lever_state(True)}")
    return lines


def build_arena():
    lines = [f"# circular test arena: radius {R}, centre {CX},{CZ}, floor y={FLOOR_Y}, barrier ring, kit console"]
    lines += GAMERULES
    lines += floor_and_clear(FLOOR_Y + 12)
    # border outline (polished andesite)
    for dz, w in circle_rows():
        z = CZ + dz
        lines.append(f"setblock {CX - w} {FLOOR_Y} {z} minecraft:polished_andesite")
        if w > 0:
            lines.append(f"setblock {CX + w} {FLOOR_Y} {z} minecraft:polished_andesite")
    # barrier wall just outside the floor
    for dx in range(-int(WALL_R) - 1, int(WALL_R) + 2):
        for dz in range(-int(WALL_R) - 1, int(WALL_R) + 2):
            if R < math.hypot(dx, dz) <= WALL_R:
                lines.append(f"fill {CX + dx} {FLOOR_Y + 1} {CZ + dz} {CX + dx} {FLOOR_Y + WALL_H} {CZ + dz} minecraft:barrier")
    lines.append("scoreboard objectives add bot_arena dummy")
    lines.append("scoreboard objectives add deaths deathCount")
    lines.append("scoreboard players set #lever bot_arena 0")
    lines += console_place()
    lines.append(f"execute positioned {CX} {FLOOR_Y + 1} {CZ} run kill @e[type=!minecraft:player,distance=..45]")
    px, py, pz = PLAYER_START
    lines.append(f"scoreboard players set #built bot_arena {BUILD_VERSION}")
    lines.append("scoreboard players set #duel bot_arena 0")
    lines.append(f"tp {PSEL} {px} {py} {pz} -90 0")
    lines.append('tellraw @a {"text":"[Arena] 圆形测试场已生成（圆心 -368,246，半径 30，东西两端出生）。身后三个按钮选择 剑 / 盾斧 / BUHC；按钮后凹槽里的拉杆是录制开关，打开后自动录制与 Bot1 的对局。","color":"green"}')
    return lines


def clear_arena():
    sx, sy, sz = SWITCH_POS
    lines = [
        "# reset arena before every duel: restore floor, remove placed blocks/water/lava/cobweb/fire, kill mobs/items",
        "# save the recording lever state first: the floor refill below overwrites its block",
        "scoreboard players set #lever bot_arena 0",
        f"execute if block {sx} {sy} {sz} {lever_state(True)} run scoreboard players set #lever bot_arena 1",
    ]
    lines += floor_and_clear(CLEAR_TOP_Y)
    lines.append("function bot_control:console_place")
    lines.append(f"execute positioned {CX} {FLOOR_Y + 1} {CZ} run kill @e[type=!minecraft:player,distance=..45]")
    return lines


def duel(kit_name):
    kit = KITS[kit_name]
    out = [
        f"# start a fresh duel with kit {kit_name}: stop old duel, make sure Bot1 exists, setup 2t later",
        f'tellraw {PSEL} {{"text":"[Arena] 开始对局：{kit["label"]}","color":"gold"}}',
        "scoreboard players set #duel bot_arena 0",
        "pvpbot neural Bot1 stop",
        f"execute unless entity @a[name=Bot1] at {PSEL} run pvpbot spawn Bot1",
        f"schedule function bot_control:setup_{kit_name} 2t",
    ]
    return out


def setup(kit_name):
    kit = KITS[kit_name]
    px, py, pz = PLAYER_START
    bx, by, bz = BOT_START
    out = [
        f"# setup kit {kit_name}: clean arena, teleport to opposite ends, clear/heal once, give kit, reset model tick",
        "function bot_control:clear_arena",
        f"effect clear {PSEL}",
        "effect clear Bot1",
        f"clear {PSEL}",
        "clear Bot1",
        f"gamemode survival {PSEL}",
        "gamemode survival Bot1",
        f"tp {PSEL} {px} {py} {pz} -90 0",
        f"tp Bot1 {bx} {by} {bz} 90 0",
        f"effect give {PSEL} minecraft:instant_health 1 4 true",
        "effect give Bot1 minecraft:instant_health 1 4 true",
        f"scoreboard players reset {PSEL} deaths",
        "scoreboard players reset Bot1 deaths",
    ]
    out += give_kit(PSEL, kit)
    out += give_kit("Bot1", kit)
    out += [
        "# enable neural control (fresh connection resets the window) and explicitly reset the match-tick input to 0",
        "pvpbot neural Bot1 25598",
        "pvpbot neural Bot1 reset",
        "scoreboard players set #duel bot_arena 1",
        f'tellraw {PSEL} {{"text":"[Arena] {kit["label"]} 就绪：按 1 选中主武器，已重置 tick 输入。一方死亡即停止。","color":"green"}}',
    ]
    return out


def tick():
    out = []
    if TARGETS[TARGET]["build_on_tick"]:
        out += [
            "# 1.21.11: load runs before the level exists, so build the arena on the first tick with a real player online",
            f"execute unless score #built bot_arena matches {BUILD_VERSION} if entity @a[name=!Bot1] run function bot_control:arena_build",
        ]
    out += [
        "# stop the duel as soon as either side dies",
        "execute if score #duel bot_arena matches 1 as @a[name=!Bot1,scores={deaths=1..}] run function bot_control:duel_player_died",
        "execute if score #duel bot_arena matches 1 as @a[name=Bot1,scores={deaths=1..}] run function bot_control:duel_bot_died",
    ]
    return out


def post_death_reset():
    px, py, pz = PLAYER_START
    bx, by, bz = BOT_START
    out = [
        "# after a death: immediately clear the arena and reset both sides to the two ends (no kit until a button is pressed)",
        "function bot_control:clear_arena",
        f"effect clear {PSEL}",
        "effect clear Bot1",
        f"clear {PSEL}",
        "clear Bot1",
        f"gamemode survival {PSEL}",
        "gamemode survival Bot1",
        f"effect give {PSEL} minecraft:instant_health 1 4 true",
        "effect give Bot1 minecraft:instant_health 1 4 true",
        f"tp {PSEL} {px} {py} {pz} -90 0",
        f"tp Bot1 {bx} {by} {bz} 90 0",
        f"scoreboard players reset {PSEL} deaths",
        "scoreboard players reset Bot1 deaths",
        "execute unless entity @a[name=Bot1] at " + PSEL + " run pvpbot spawn Bot1",
        "schedule function bot_control:post_death_bot_place 3t",
        f'tellraw {PSEL} {{"text":"[Arena] 场地已清空重置，按按钮选择 kit 开始下一场。","color":"green"}}',
    ]
    return out


def post_death_bot_place():
    bx, by, bz = BOT_START
    return [
        "# make sure a freshly respawned Bot1 is also clean and standing at the east end",
        "effect clear Bot1",
        "clear Bot1",
        "gamemode survival Bot1",
        "effect give Bot1 minecraft:instant_health 1 4 true",
        f"tp Bot1 {bx} {by} {bz} 90 0",
        "scoreboard players reset Bot1 deaths",
    ]


def load():
    out = [
        "scoreboard objectives add bot_arena dummy",
        "scoreboard objectives add deaths deathCount",
        "scoreboard players set #duel bot_arena 0",
        "scoreboard players set #lever bot_arena 0",
    ] + GAMERULES
    if TARGETS[TARGET]["build_on_load"]:
        out.append(f"execute unless score #built bot_arena matches {BUILD_VERSION} run function bot_control:arena_build")
    return out


# ---------------------------------------------------------------------------- 1.21.11 world bootstrap

class _Tag:
    def __init__(self, tid, value):
        self.tid, self.value = tid, value


def _b(v): return _Tag(1, int(v))
def _i(v): return _Tag(3, int(v))
def _l(v): return _Tag(4, int(v))
def _f(v): return _Tag(5, float(v))
def _ia(v): return _Tag(11, [int(x) for x in v])
def _la(v): return _Tag(12, [int(x) for x in v])
def _str(v): return _Tag(8, str(v))


def _nbt_payload(tag):
    tid, v = tag.tid, tag.value
    if tid == 1: return struct.pack(">b", v)
    if tid == 2: return struct.pack(">h", v)
    if tid == 3: return struct.pack(">i", v)
    if tid == 4: return struct.pack(">q", v)
    if tid == 5: return struct.pack(">f", v)
    if tid == 6: return struct.pack(">d", v)
    if tid == 7: return struct.pack(">i", len(v)) + bytes(v)
    if tid == 8:
        raw = v.encode("utf-8"); return struct.pack(">H", len(raw)) + raw
    if tid == 9:
        et, items = v
        return struct.pack(">bi", et, len(items)) + b"".join(_nbt_payload(x) for x in items)
    if tid == 10:
        out = b""
        for k, val in v.items():
            out += struct.pack(">b", val.tid) + _nbt_payload(_str(k)) + _nbt_payload(val)
        return out + b"\x00"
    if tid == 11: return struct.pack(">i", len(v)) + struct.pack(">%di" % len(v), *v)
    if tid == 12: return struct.pack(">i", len(v)) + struct.pack(">%dq" % len(v), *v)
    raise ValueError(tid)


def _compound(d):
    return _Tag(10, d)


def _list(elem_tid, items):
    return _Tag(9, (elem_tid, items))


def write_level_dat_1211():
    """Create a 1.21.11 superflat world identical in layout to the 26.3 Bot save (bedrock 1 + dirt 2 + grass 1)."""
    dv = TARGETS[TARGET]["data_version"]
    overworld = _compound({
        "type": _str("minecraft:overworld"),
        "generator": _compound({
            "type": _str("minecraft:flat"),
            "settings": _compound({
                "features": _b(0), "lakes": _b(0), "biome": _str("minecraft:plains"),
                "layers": _list(10, [
                    _compound({"block": _str("minecraft:bedrock"), "height": _i(1)}),
                    _compound({"block": _str("minecraft:dirt"), "height": _i(2)}),
                    _compound({"block": _str("minecraft:grass_block"), "height": _i(1)}),
                ]),
                "structure_overrides": _list(8, [_str("minecraft:strongholds"), _str("minecraft:villages")]),
            }),
        }),
    })
    nether = _compound({
        "type": _str("minecraft:the_nether"),
        "generator": _compound({
            "type": _str("minecraft:noise"),
            "biome_source": _compound({"type": _str("minecraft:multi_noise"), "preset": _str("minecraft:nether")}),
            "settings": _str("minecraft:nether"),
        }),
    })
    end = _compound({
        "type": _str("minecraft:the_end"),
        "generator": _compound({
            "type": _str("minecraft:noise"),
            "biome_source": _compound({"type": _str("minecraft:the_end")}),
            "settings": _str("minecraft:end"),
        }),
    })
    data = _compound({
        "LevelName": _str("Bot"),
        "GameType": _i(0),
        "Difficulty": _b(0),
        "DifficultyLocked": _b(0),
        "hardcore": _b(0),
        "allowCommands": _b(1),
        "initialized": _b(1),
        "WasModded": _b(1),
        "version": _i(19133),
        "DataVersion": _i(dv),
        "Time": _l(0),
        "DayTime": _l(0),
        "LastPlayed": _l(int(time.time() * 1000)),
        "raining": _b(0), "thundering": _b(0),
        "rainTime": _i(0), "thunderTime": _i(0), "clearWeatherTime": _i(0),
        "WanderingTraderSpawnDelay": _i(24000), "WanderingTraderSpawnChance": _i(25),
        "spawn": _compound({
            "pos": _ia([CX, FLOOR_Y + 1, CZ]),
            "pitch": _f(0.0), "yaw": _f(0.0), "dimension": _str("minecraft:overworld"),
        }),
        "DragonFight": _compound({
            "DragonKilled": _b(0),
            "PreviouslyKilled": _b(0),
            "NeedsStateScanning": _b(1),
            "ExitPortalLocation": _ia([0, 59, 0]),
            "Gateways": _list(3, []),
        }),
        "WorldGenSettings": _compound({
            "bonus_chest": _b(0), "seed": _l(24039339700659976), "generate_features": _b(0),
            "dimensions": _compound({
                "minecraft:overworld": overworld,
                "minecraft:the_nether": nether,
                "minecraft:the_end": end,
            }),
        }),
        "DataPacks": _compound({
            "Enabled": _list(8, [_str("vanilla"), _str("fabric-convention-tags-v2"), _str("file/bot_control")]),
            "Disabled": _list(8, [_str("minecart_improvements"), _str("redstone_experiments"), _str("trade_rebalance")]),
        }),
        "Version": _compound({
            "Id": _i(dv), "Name": _str(TARGETS[TARGET]["version_name"]),
            "Series": _str("main"), "Snapshot": _b(0),
        }),
        "ServerBrands": _list(8, [_str("fabric")]),
        "game_rules": _compound({
            "minecraft:spawn_mobs": _b(0),
            "minecraft:spawn_monsters": _b(0),
            "minecraft:spawn_patrols": _b(0),
            "minecraft:spawn_wandering_traders": _b(0),
            "minecraft:spawn_phantoms": _b(0),
            "minecraft:natural_health_regeneration": _b(0),
            "minecraft:immediate_respawn": _b(1),
        }),
    })
    root = _compound({"Data": data})
    raw = b"\x0a" + _nbt_payload(_str("")) + _nbt_payload(root)
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    (SAVE_DIR / "level.dat").write_bytes(gzip.compress(raw))
    print("wrote 1.21.11 level.dat to", SAVE_DIR / "level.dat")


def main():
    global PACK
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=sorted(TARGETS), default="26.3")
    args = ap.parse_args()
    select_target(args.target)
    if TARGETS[TARGET]["write_level"]:
        write_level_dat_1211()
    FUNC.mkdir(parents=True, exist_ok=True)
    (FUNC / "arena_build.mcfunction").write_text("\n".join(build_arena()) + "\n", encoding="utf-8")
    (FUNC / "console_place.mcfunction").write_text("\n".join(console_place()) + "\n", encoding="utf-8")
    (FUNC / "clear_arena.mcfunction").write_text("\n".join(clear_arena()) + "\n", encoding="utf-8")
    (FUNC / "load.mcfunction").write_text("\n".join(load()) + "\n", encoding="utf-8")
    (FUNC / "tick.mcfunction").write_text("\n".join(tick()) + "\n", encoding="utf-8")
    (FUNC / "duel_player_died.mcfunction").write_text("\n".join([
        "scoreboard players set #duel bot_arena 0",
        "pvpbot neural Bot1 stop",
        f'tellraw {PSEL} {{"text":"[Arena] 对局结束：你死亡了，Bot1 获胜。正在清场重置...","color":"red"}}',
        "schedule function bot_control:post_death_reset 2t",
    ]) + "\n", encoding="utf-8")
    (FUNC / "duel_bot_died.mcfunction").write_text("\n".join([
        "scoreboard players set #duel bot_arena 0",
        "pvpbot neural Bot1 stop",
        f'tellraw {PSEL} {{"text":"[Arena] 对局结束：Bot1 死亡，你获胜！正在清场重置...","color":"green"}}',
        "schedule function bot_control:post_death_reset 2t",
    ]) + "\n", encoding="utf-8")
    (FUNC / "post_death_reset.mcfunction").write_text("\n".join(post_death_reset()) + "\n", encoding="utf-8")
    (FUNC / "post_death_bot_place.mcfunction").write_text("\n".join(post_death_bot_place()) + "\n", encoding="utf-8")
    TAG.mkdir(parents=True, exist_ok=True)
    (TAG / "load.json").write_text('{"values":["bot_control:load"]}\n', encoding="utf-8")
    (TAG / "tick.json").write_text('{"values":["bot_control:tick"]}\n', encoding="utf-8")
    pf = TARGETS[TARGET]["pack_format"]
    pack_meta = {"pack": {"description": "Bot duel start/pause control"}}
    if isinstance(pf, list):
        pack_meta["pack"]["min_format"] = pf
        pack_meta["pack"]["max_format"] = pf
    else:
        pack_meta["pack"]["min_format"] = pf
        pack_meta["pack"]["max_format"] = pf
    (PACK / "pack.mcmeta").write_text(json.dumps(pack_meta, indent=2) + "\n", encoding="utf-8")
    for name in KITS:
        (FUNC / f"duel_{name}.mcfunction").write_text("\n".join(duel(name)) + "\n", encoding="utf-8")
        (FUNC / f"setup_{name}.mcfunction").write_text("\n".join(setup(name)) + "\n", encoding="utf-8")
    print("wrote arena datapack functions to", FUNC)


if __name__ == "__main__":
    main()
