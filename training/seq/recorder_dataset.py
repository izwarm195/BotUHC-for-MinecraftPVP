"""Convert pvprecorder recordings (1.21.11 client mod, .jsonl.gz) into seq-model matches (.npz).

Each recording is a pvprecorder-v2 (or v1) JSON-lines file: a meta line, tick lines (state after the tick's
action + raw inputs / mouse events of that tick), optional chat lines and an end line.  The converter:

  * classifies the kit from the inventory when `meta.mode` is missing (cntier/cnpvp/gordonhim manual recordings),
  * splits multi-match recordings into ONE MATCH PER OUTPUT FILE (each duel/round is a separate unit) and drops
    pre-round / post-round ticks; every match has its own `tick` array restarting at 0,
  * builds the 536-dim state vector of seq.features.STATE_GROUPS from the recorded client state.  Environment
    blocks (terrain / blocks / water / lava / cobweb = 398 dims) are NOT read for shield-axe data and stay zero
    (the recorder stores them, but shield-axe duels do not need them),
  * packs the 41-slot inventory (36 inventory + offhand + 4 armor) and the visible opponent hand into the 43-slot
    item tokens (ids + numeric attributes),
  * encodes the human inputs into the 10 action heads (9 base heads + inv_move),
  * aligns action labels by one tick: row for state[t] gets the input of tick t+1 (the recording samples state
    after the tick's action, so the same tick's input belongs to the previous state).  Ticks with the inventory /
    chat screen open keep only the inv_move label (movement heads are set to the neutral no-input action), so
    mouse / hotbar-key inventory swaps are kept in the dataset.

Usage (from training/):
  python -m seq.recorder_dataset --records <dir> --out <dir> --mode shield_axe
"""
import argparse
import glob
import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .features import STATE_DIM, STATE_GROUPS, ITEM_SCALAR_DIM, N_EFFECTS
from .vocab import (ItemVocab, EMPTY, UNKNOWN, N_SLOTS, ITEM_NUM_DIM, MODE_UNKNOWN, MODES,
                    encode_inv_move, SLOT_OFFHAND, SLOT_ARMOR, SLOT_OPP_MAIN, SLOT_OPP_OFF)

# Offsets of the STATE_GROUPS blocks inside the 536-dim state vector.
_OFF = {}
_cursor = 0
for _name, _size in STATE_GROUPS:
    _OFF[_name] = _cursor
    _cursor += _size
assert _cursor == STATE_DIM == 536
ENV_GROUPS = ("terrain", "blocks", "water", "lava", "cobweb")
ENV_DIM = sum(n for name, n in STATE_GROUPS if name in ENV_GROUPS)   # 398 dims left zero for shield-axe

# Action bins: same as the old 26.3 policy (features.RUCH / YAW_PROGI / PITCH_PROGI).
YAW_PROGI = np.array([-45, -30, -20, -12, -6, -3, -1, 0, 1, 3, 6, 12, 20, 30, 45], np.float32)
PITCH_PROGI = np.array([-20, -10, -5, -2, 0, 2, 5, 10, 20], np.float32)
MOVES = np.array([(p, b) for p in (-1, 0, 1) for b in (-1, 0, 1)], np.float32)   # (forward, strafe +1 = left)
ZASIEG = 3.0   # player interaction range, same as features.celownik

# EFEKTY order of the old state vector: strength, speed, fire_resistance, regeneration, poison, slowness, weakness
EFFECT_ORDER = ["strength", "speed", "fire_resistance", "regeneration", "poison", "slowness", "weakness"]
EFFECT_INDEX = {name: i for i, name in enumerate(EFFECT_ORDER)}

# Max durability (1.21.x) for the durability fraction feature; unknown damageable items fall back to 1561.
MAX_DURABILITY = {
    "wooden_sword": 59, "wooden_axe": 59, "wooden_pickaxe": 59, "stone_sword": 131, "stone_axe": 131,
    "stone_pickaxe": 131, "iron_sword": 250, "iron_axe": 250, "iron_pickaxe": 250,
    "diamond_sword": 1561, "diamond_axe": 1561, "diamond_pickaxe": 1561,
    "netherite_sword": 2031, "netherite_axe": 2031, "netherite_pickaxe": 2031,
    "golden_sword": 32, "golden_axe": 32, "golden_pickaxe": 32,
    "bow": 384, "crossbow": 465, "shield": 336, "fishing_rod": 64, "trident": 250, "mace": 500,
    "shears": 238, "flint_and_steel": 64, "elytra": 432,
    "leather_helmet": 55, "leather_chestplate": 80, "leather_leggings": 75, "leather_boots": 65,
    "golden_helmet": 77, "golden_chestplate": 112, "golden_leggings": 105, "golden_boots": 91,
    "iron_helmet": 165, "iron_chestplate": 240, "iron_leggings": 225, "iron_boots": 195,
    "diamond_helmet": 363, "diamond_chestplate": 528, "diamond_leggings": 495, "diamond_boots": 429,
    "netherite_helmet": 407, "netherite_chestplate": 592, "netherite_leggings": 555, "netherite_boots": 481,
    "turtle_helmet": 275,
}

BLOCK_ITEMS = {
    "cobblestone", "obsidian", "dirt", "oak_planks", "spruce_planks", "birch_planks", "stone", "end_stone",
    "netherrack", "scaffolding", "oak_log", "sand", "gravel", "glowstone", "slime_block", "honey_block",
}
FOOD_ITEMS = {"golden_apple", "enchanted_golden_apple", "cooked_beef", "cooked_porkchop", "bread",
              "rotten_flesh", "dried_kelp", "suspicious_stew", "honey_bottle"}
ARROW_ITEMS = {"arrow", "spectral_arrow", "tipped_arrow"}


# ----------------------------------------------------------------------------- kit classification (mirrors recorder)

def classify_kit(names):
    """Mirror of recorder KitClassifier: inventory item names -> mode string or None."""
    names = set(names)
    if "mace" in names:
        return "mace"
    if "end_crystal" in names or "respawn_anchor" in names:
        return "crystal"
    if names & {"water_bucket", "lava_bucket", "cobweb", "diamond_pickaxe"}:
        return "buhc"
    if names & {"potion", "splash_potion", "lingering_potion", "elytra", "totem_of_undying",
                "ender_pearl", "enchanted_golden_apple"}:
        return None
    if {"diamond_axe", "shield", "diamond_sword"} <= names:
        return "shield_axe"
    if "diamond_sword" in names:
        return "sword"
    return None


# ----------------------------------------------------------------------------- loading / segments

def load_record(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        lines = [json.loads(line) for line in fh if line.strip()]
    meta = next((o for o in lines if o.get("type") == "meta"), None)
    end = next((o for o in lines if o.get("type") == "end"), None)
    ticks = [o for o in lines if "t" in o]
    return meta or {}, ticks, end or {}


def _chats(tick):
    return tick.get("chat") or []


def _is_end_marker(c):
    return ("[View inventory]" in c) or ("比赛结束" in c) or ("对局结束" in c) or ("下一回合将在" in c) \
        or ("团队决斗结束" in c) or ("团队竞技结束" in c) or ("队内训练结束" in c) or ("训练结束" in c) \
        or ("你获得了胜利" in c) or ("你在这场决斗落败" in c) or ("回合获胜" in c) or ("回合失败" in c) \
        or ("正在传送至大厅" in c) or ("回合将在" in c) or ("比分:" in c) or ("比分：" in c)


def _is_gordonhim_start(c):
    s = c.strip()
    # GordonHim starts a round with a decorated line ("★ ... ★"); numeric round results also use ★,
    # but those contain "回合" and are handled as end markers.
    return s.startswith("★") and s.endswith("★") and "回合" not in s


def _is_start_marker(c):
    return (("starts!" in c and "Round" in c) or ("开始！" in c) or ("比赛开始" in c)
            or ("团队决斗开始" in c) or ("团队竞技开始" in c) or ("队内训练开始" in c) or ("训练开始" in c)
            or _is_gordonhim_start(c))


def _ready_who(c):
    """Player name from a cntier "X is ready" chat line, or None."""
    m = re.search(r"([A-Za-z0-9_]{1,16})\s+is\s+ready", c, re.IGNORECASE)
    return m.group(1) if m else None


def _is_ready_marker(c, self_name):
    return _ready_who(c) is not None and bool(self_name) and self_name.lower() in c.lower()


def find_segments(ticks, self_name, min_len=40):
    """Split a recording into active duel segments [(start, end_half_open), ...].

    Handles mcbi single-match files (比赛开始 -> 比赛结束), mcbi team duels (团队决斗开始 -> 团队决斗结束),
    cntier multi-round files (Round N starts! / both players ready -> Round N [View inventory] / score line),
    cnpvp files (开始！ -> 对局结束 / 击败) and GordonHim rounds (the decorated ★...★ start -> match/round
    result, the next 比分 block, or the lobby teleport).
    Ticks outside a segment (lobby, pre-round, post-round) are dropped.

    cntier has a ready-up wait between entering the arena and the actual round start. Older recordings
    started at "After entering the arena" and therefore contain that wait in round 1; we trim forward to
    the tick when both players are ready (the second ready line). Round 2+ waits after "Round N starts!"
    are trimmed the same way. If only the local player's ready line ever arrives, we fall back to that tick
    after a 30 s timeout (or at the round end).
    """
    n = len(ticks)
    if n == 0:
        return []
    segs = []
    active = 0            # recording normally starts inside a round
    pending = None        # tick of "Round N starts!" waiting for both ready lines
    ready_self = None
    ready_other = None
    saw_arena = False
    initial_wait = True
    for i, t in enumerate(ticks):
        chats = _chats(t)
        if any("After entering the arena" in c for c in chats):
            saw_arena = True
        has_end = any(_is_end_marker(c) for c in chats)
        has_start = any(_is_start_marker(c) for c in chats)
        ready_names = [w for w in (_ready_who(c) for c in chats) if w]

        if has_end:
            start = active
            if pending is not None and ready_self is not None:
                start = ready_self
            elif start == 0 and saw_arena and initial_wait and ready_self is not None:
                start = max(ready_self, ready_other) if ready_other is not None else ready_self
            if start is not None and i > start:
                segs.append((start, i))
            active, pending = None, None
            ready_self = ready_other = None
            continue

        if has_start:
            if active is not None and i > active:
                segs.append((active, i))
            if any(("开始！" in c) or ("比赛开始" in c) or ("团队决斗开始" in c) or ("团队竞技开始" in c)
                   or ("队内训练开始" in c) or ("训练开始" in c) or _is_gordonhim_start(c) for c in chats):
                active, pending = i, None
                initial_wait = False
            else:                      # cntier "Round N starts!": wait until both players are ready
                active, pending = None, i
            ready_self = ready_other = None
            continue

        for w in ready_names:
            if self_name and w.lower() == self_name.lower():
                ready_self = i
            else:
                ready_other = i

        if pending is not None:
            if ready_self is not None and ready_other is not None:
                active, pending = max(ready_self, ready_other), None
                initial_wait = False
            elif i - pending > 600:
                if ready_self is not None:
                    active = ready_self
                elif ready_other is not None:
                    active = ready_other
                else:
                    active = pending
                pending = None
                initial_wait = False
        elif active == 0 and saw_arena and initial_wait:
            # Round 1 of an older cntier recording began at the arena-entry fallback: drop the ready-up wait.
            if ready_self is not None and ready_other is not None:
                active = max(ready_self, ready_other)
                initial_wait = False
            elif ready_self is not None and i - ready_self > 600:
                active = ready_self
                initial_wait = False
            elif ready_other is not None and ready_self is None and i - ready_other > 600:
                active = ready_other
                initial_wait = False

    if active is not None and n > active:
        start = active
        if pending is not None and ready_self is not None:
            start = ready_self
        if n > start:
            segs.append((start, n))
    return [(a, b) for a, b in segs if b - a >= min_len]


# ----------------------------------------------------------------------------- geometry helpers

def _rotate(dx, dz, s, c):
    return -dx * s + dz * c, -dx * c - dz * s


def crosshair_hit(eye, yaw_deg, pitch_deg, target_pos, target_sneak, target_pos2=None):
    """Same slab ray test as features.celownik (player hitbox 0.6 x 1.8/1.5, eye 1.62/1.27, reach 3)."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    d = (-math.sin(y) * math.cos(p), -math.sin(p), math.cos(y) * math.cos(p))
    tx, ty, tz = target_pos
    h = 1.5 if target_sneak else 1.8
    lo = (tx - 0.3, ty, tz - 0.3)
    hi = (tx + 0.3, ty + h, tz + 0.3)
    tmin, tmax = -math.inf, math.inf
    for k in range(3):
        if abs(d[k]) < 1e-9:
            if eye[k] < lo[k] or eye[k] > hi[k]:
                return False
            continue
        t1 = (lo[k] - eye[k]) / d[k]
        t2 = (hi[k] - eye[k]) / d[k]
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return False
    return tmax >= max(tmin, 0.0) and tmin <= ZASIEG


def nearest_bin(v, bins):
    return int(np.argmin(np.abs(bins - float(v))))


# ----------------------------------------------------------------------------- actions

def _detect_swap(prev_inv, cur_inv):
    """Inventory swap between two ticks -> inv_move code (0 = none)."""
    ids_a, ids_b = prev_inv["ids"], cur_inv["ids"]
    cnt_a, cnt_b = prev_inv["cnt"], cur_inv["cnt"]
    if ids_a == ids_b and cnt_a == cnt_b:
        return 0

    def slot(ids, cnt, s):
        return (ids[s], cnt[s])

    for dst in range(9):
        for src in range(36):
            if src == dst:
                continue
            a_src, a_dst = slot(ids_a, cnt_a, src), slot(ids_a, cnt_a, dst)
            b_src, b_dst = slot(ids_b, cnt_b, src), slot(ids_b, cnt_b, dst)
            if a_src == b_dst and a_dst == b_src and a_src != a_dst:
                return encode_inv_move(src, dst)
    # fallback for drag / chain moves: hotbar slot dst now holds what slot src had before (the old dst content
    # was carried off on the cursor / placed elsewhere).  The atomic inv_move swap is the closest macro.
    for dst in range(9):
        a_dst, b_dst = slot(ids_a, cnt_a, dst), slot(ids_b, cnt_b, dst)
        if a_dst == b_dst:
            continue
        for src in range(36):
            if src == dst:
                continue
            a_src, b_src = slot(ids_a, cnt_a, src), slot(ids_b, cnt_b, src)
            if a_src != a_dst and b_dst == a_src and b_src != a_src:
                return encode_inv_move(src, dst)
    return 0


def _cursor_held(ui):
    return int(ui.get("cursor_id", -1) or -1) >= 0 or int(ui.get("cursor_cnt", 0) or 0) > 0


def _same_inv(a, b):
    return a["ids"] == b["ids"] and a["cnt"] == b["cnt"]


def _backfill_pre_swap(ticks, labels, j, code):
    """While the inventory screen stays open with the pre-swap inventory, the human has already decided to
    swap (opened the inventory, hovered the item, about to press the hotbar key).  Label those ticks with the
    same swap too: the bot has no inventory screen, so any tick in that state is the right moment to swap."""
    k = j - 1
    while k >= 0 and labels[k] == 0:
        ui = ticks[k].get("ui", {})
        if ui.get("screen", "none") == "none":
            break
        if not _same_inv(ticks[k]["inv"], ticks[j - 1]["inv"]):
            break
        labels[k] = code
        k -= 1


def inv_move_labels(ticks):
    """Per-tick inv_move label (label[j] = swap performed during tick j, transition tick j-1 -> j).

    Covers both ways humans refill the hotbar in the inventory screen:
      * single-tick exchange (hover item + press the hotbar key, e.g. R = hotbar.5, or fast mouse swap),
      * mouse drags: item picked up onto the cursor, held for several ticks, then dropped into a hotbar slot.
        Ticks while the cursor holds an item are labelled -1 (ignored) and the net exchange of the whole drag
        episode is attached to the tick where the cursor is empty again.
    Ticks of the same inventory-screen visit that still show the pre-swap inventory are backfilled with the
    swap code (the decision was already made; the bot has no UI and acts directly).
    """
    n = len(ticks)
    labels = np.zeros(n, np.int16)
    i = 1
    while i < n:
        ui = ticks[i].get("ui", {})
        if _cursor_held(ui):
            j0 = i
            j = i
            while j < n and _cursor_held(ticks[j].get("ui", {})):
                j += 1
            for k in range(j0, j):
                labels[k] = -1
            if j < n:
                base = ticks[j0 - 1]["inv"]
                end = ticks[j]["inv"]
                code = _detect_swap(base, end)
                if code:
                    labels[j] = code
                    _backfill_pre_swap(ticks, labels, j0, code)
                i = j + 1
            else:
                i = j
            continue
        if not _cursor_held(ticks[i - 1].get("ui", {})):
            code = _detect_swap(ticks[i - 1]["inv"], ticks[i]["inv"])
            if code:
                labels[i] = code
                _backfill_pre_swap(ticks, labels, i, code)
        i += 1
    return labels


# Labels used for ticks where the inventory / chat screen is open: no movement input reaches the game, only
# the inventory-move head is supervised (the state still shows the inventory before the swap).
NEUTRAL_ACTION = np.array([4, 0, 0, 0, 0, 7, 4, 0, 0, 0], np.int16)   # move centre, yaw/pitch bin 0, no buttons


def encode_raw_actions(ticks):
    """Encode the input of every recorded tick into the 10 action heads (action applied during that tick)."""
    n = len(ticks)
    acts = np.zeros((n, 10), np.int16)
    for j, t in enumerate(ticks):
        cur = t["in"]
        fwd = int(bool(cur.get("f"))) - int(bool(cur.get("b")))
        strafe = int(bool(cur.get("l"))) - int(bool(cur.get("r")))      # +1 = left, same as old RUCH / Carpet
        acts[j, 0] = (fwd + 1) * 3 + (strafe + 1)
        acts[j, 1] = int(bool(cur.get("jump")))
        acts[j, 2] = int(bool(cur.get("sprint")))
        mouse = t.get("mouse") or []
        b0_press = any(e[1] == 0 and e[2] == 1 for e in mouse)
        acts[j, 3] = 1 if (cur.get("atk") or cur.get("atk_click") or b0_press) else 0
        acts[j, 4] = int(bool(cur.get("sneak")))
        acts[j, 5] = nearest_bin(cur.get("dyaw", 0.0), YAW_PROGI)
        acts[j, 6] = nearest_bin(cur.get("dpitch", 0.0), PITCH_PROGI)
        if j == 0:
            acts[j, 7] = 0
            acts[j, 8] = 1 if cur.get("use_click") else 0
            continue
        prev = ticks[j - 1]
        prev_sel, cur_sel = prev["inv"]["sel"], t["inv"]["sel"]
        acts[j, 7] = 0 if cur_sel == prev_sel else cur_sel + 1
        prev_use, cur_use = bool(prev["in"].get("use")), bool(cur.get("use"))
        b1 = [e[2] for e in mouse if e[1] == 1]
        if cur.get("use_click") or (cur_use and not prev_use):
            right = 1
        elif prev_use and not cur_use:
            right = 2
        elif (not prev_use) and (not cur_use) and (1 in b1):
            right = 1           # sub-tick click: press and release inside one tick
        else:
            right = 0
        acts[j, 8] = right
        acts[j, 9] = _detect_swap(prev["inv"], t["inv"])
    # a sub-tick right click leaves the key released: emit the release on the next tick if nothing else happens
    for j in range(n - 1):
        if acts[j, 8] == 1 and not ticks[j]["in"].get("use") and acts[j + 1, 8] == 0:
            acts[j + 1, 8] = 2
    return acts


# ----------------------------------------------------------------------------- state features

def _onehot(v, k):
    out = np.zeros((len(v), k), np.float32)
    out[np.arange(len(v)), np.clip(v, 0, k - 1)] = 1.0
    return out


def _hand_category(name):
    """Old RAW main-hand category (TRZYMA 0..12)."""
    if not name:
        return 0
    if name.endswith("_sword"):
        return 1
    if name.endswith("_axe"):
        return 2
    if name in ("bow", "crossbow"):
        return 3
    if name in ("golden_apple", "enchanted_golden_apple"):
        return 4
    if name in FOOD_ITEMS:
        return 5
    if name == "fishing_rod":
        return 6
    if name in BLOCK_ITEMS:
        return 7
    if name == "lava_bucket":
        return 9
    if name == "bucket":
        return 10
    if name == "splash_potion":
        return 11
    if name == "potion":
        return 12
    return 8


def _weapon_code(name):
    if not name:
        return 0
    if name.endswith("_sword"):
        return 1
    if name.endswith("_axe"):
        return 2
    return 0


def _pick_opponent(tick, opp_name):
    near = tick.get("near") or []
    if not near:
        return None
    if opp_name:
        # A known target must be matched by name.  Falling back to near[0] here silently turns
        # another player (e.g. a spectator or the user's second account) into the opponent and
        # makes the policy aim at / attack that player when the real target is out of range.
        for o in near:
            if o.get("name") == opp_name:
                return o
        for o in near:
            if str(o.get("name", "")).lower() == str(opp_name).lower():
                return o
        # mcbi team duels keep a multi-player team name ("X的队伍") as the opponent; those
        # are not individual player names in near, so the nearest player remains the fallback.
        if "的队伍" in str(opp_name):
            return near[0]
        return None
    return near[0]


def _item_name(items_reg, raw_id):
    if raw_id is None or raw_id < 0:
        return None
    name = items_reg.get(str(raw_id))
    if not name:
        return None
    name = name.replace("minecraft:", "")
    return None if name == "air" else name


def build_state(seg_ticks, meta, items_reg, effects_reg, vocab, include_env=False, t_ep0=0, bilans0=0.0,
                origin_pos=None, stun_state=None):
    """Build [N, 536] state features from recorded ticks (env block dims stay zero unless include_env).

    t_ep0 / bilans0 let single-tick online inference continue the round clock and damage balance across ticks;
    origin_pos is the segment-start position used for the relative position features (defaults to the first tick).
    stun_state: optional dict carried across single-tick online calls so the shield-cooldown trackers
    (self / opponent) continue seamlessly; batch conversion keeps the same trackers in local variables.
    """
    n = len(seg_ticks)
    self_name = meta.get("self") or ""
    opp_name = meta.get("opponent")
    if opp_name in (None, "", "unknown"):
        opp_name = None
    # opponent HP is only trusted when the server reports values within the vanilla 0..20 range
    hp_vals = []
    for t in seg_ticks:
        o = _pick_opponent(t, opp_name)
        if o is not None and o.get("hp") is not None:
            hp_vals.append(float(o["hp"]))
    hp_reliable = bool(hp_vals) and max(hp_vals) <= 20.5 and min(hp_vals) >= -0.1

    pos = np.array([t["p"]["pos"] for t in seg_ticks], np.float64)
    vel = np.array([t["p"]["vel"] for t in seg_ticks], np.float64)
    yaw_d = np.array([t["p"]["yaw"] for t in seg_ticks], np.float64)
    pitch_d = np.array([t["p"]["pitch"] for t in seg_ticks], np.float64)
    yaw = np.radians(yaw_d)
    s, c = np.sin(yaw), np.cos(yaw)
    hp = np.array([t["p"]["hp"] for t in seg_ticks], np.float64)
    food = np.array([t["p"]["food"] for t in seg_ticks], np.float64)
    sat = np.array([t["p"]["sat"] for t in seg_ticks], np.float64)
    atkbar = np.array([t["p"]["atkbar"] for t in seg_ticks], np.float64)
    hurt = np.array([t["p"]["hurt"] for t in seg_ticks], np.float64)
    onground = np.array([bool(t["p"]["onground"]) for t in seg_ticks], np.float64)
    sprint = np.array([bool(t["p"]["sprint"]) for t in seg_ticks], np.float64)
    sneak = np.array([bool(t["p"]["sneak"]) for t in seg_ticks], np.float64)
    using = np.array([bool(t["p"]["using"]) for t in seg_ticks], np.float64)
    useticks = np.array([t["p"].get("useticks", 0) for t in seg_ticks], np.float64)
    blocking = np.array([bool(t["p"]["blocking"]) for t in seg_ticks], np.float64)
    absorption = np.array([t["p"].get("abs", 0.0) for t in seg_ticks], np.float64)
    fire_t = np.array([t["p"].get("fire", 0) for t in seg_ticks], np.float64)
    in_lava = np.array([bool(t["p"].get("lava")) for t in seg_ticks], np.float64)
    on_fire = np.array([bool(t["p"].get("onfire")) for t in seg_ticks], np.float64)

    has_opp = np.zeros(n, bool)
    opp_pos = np.zeros((n, 3), np.float64)
    opp_vel = np.zeros((n, 3), np.float64)
    opp_yaw = np.zeros(n, np.float64)
    opp_pitch = np.zeros(n, np.float64)
    opp_hp = np.full(n, 20.0, np.float64)
    opp_hurt = np.zeros(n, np.float64)
    opp_ground = np.zeros(n, np.float64)
    opp_sprint = np.zeros(n, np.float64)
    opp_sneak = np.zeros(n, np.float64)
    opp_using = np.zeros(n, np.float64)
    opp_blocking = np.zeros(n, np.float64)
    opp_main_id = np.zeros(n, np.int64)
    opp_off_id = np.zeros(n, np.int64)
    opp_main_name = [None] * n

    for i, t in enumerate(seg_ticks):
        o = _pick_opponent(t, opp_name)
        if o is None:
            continue
        has_opp[i] = True
        opp_pos[i] = o["pos"]
        opp_vel[i] = o.get("vel", [0.0, 0.0, 0.0])
        opp_yaw[i] = o.get("yaw", 0.0)
        opp_pitch[i] = o.get("pitch", 0.0)
        if o.get("hp") is not None:
            opp_hp[i] = o["hp"]
        opp_hurt[i] = o.get("hurt", 0)
        opp_ground[i] = float(bool(o.get("onground")))
        opp_sprint[i] = float(bool(o.get("sprint")))
        opp_sneak[i] = float(bool(o.get("sneak")))
        opp_using[i] = float(bool(o.get("using")))
        opp_blocking[i] = float(bool(o.get("blocking")))
        opp_main_id[i] = o.get("main", -1) if o.get("main") is not None else -1
        opp_off_id[i] = o.get("off", -1) if o.get("off") is not None else -1
        opp_main_name[i] = _item_name(items_reg, int(opp_main_id[i]))

    h = has_opp.astype(np.float64)
    dx, dy, dz = opp_pos[:, 0] - pos[:, 0], opp_pos[:, 1] - pos[:, 1], opp_pos[:, 2] - pos[:, 2]
    przod, prawo = _rotate(dx, dz, s, c)
    poziom = np.hypot(dx, dz) + 1e-6
    blad_yaw = np.arctan2(prawo, przod)
    chce_pitch = -np.degrees(np.arctan2(dy, poziom))
    v_przod, v_prawo = _rotate(vel[:, 0], vel[:, 2], s, c)
    vo_przod, vo_prawo = _rotate(opp_vel[:, 0], opp_vel[:, 2], s, c)
    so, co = np.sin(np.radians(opp_yaw)), np.cos(np.radians(opp_yaw))
    o_przod, o_prawo = _rotate(-dx, -dz, so, co)
    o_blad = np.arctan2(o_prawo, o_przod)
    dist = np.sqrt(dx * dx + dy * dy + dz * dz)

    # crosshair flags: own view on opponent, opponent view on me (approximates the mod's CELUJE flag)
    celuje = np.zeros(n, np.float64)
    opp_celuje = np.zeros(n, np.float64)
    for i in range(n):
        if not has_opp[i]:
            continue
        eye_h = 1.27 if sneak[i] else 1.62
        eye = (pos[i, 0], pos[i, 1] + eye_h, pos[i, 2])
        celuje[i] = float(crosshair_hit(eye, yaw_d[i], pitch_d[i], opp_pos[i], bool(opp_sneak[i])))
        o_eye_h = 1.27 if opp_sneak[i] else 1.62
        o_eye = (opp_pos[i, 0], opp_pos[i, 1] + o_eye_h, opp_pos[i, 2])
        opp_celuje[i] = float(crosshair_hit(o_eye, opp_yaw[i], opp_pitch[i], pos[i], bool(sneak[i])))

    t_ep = float(t_ep0) + np.arange(n, dtype=np.float64)
    hp_on = (opp_hp / 20.0) if hp_reliable else np.ones(n, np.float64)
    hp_on = np.where(has_opp, hp_on, 0.0)
    origin = pos[0] if origin_pos is None else np.asarray(origin_pos, np.float64)
    tick = np.stack([
        hp / 20, food / 20, sat / 5, atkbar, hurt / 10,
        np.zeros(n), onground, sprint, sneak,
        (pos[:, 0] - origin[0]) / 7, (pos[:, 1] - origin[1]) / 3, (pos[:, 2] - origin[2]) / 7,
        s, c, pitch_d / 90,
        v_przod * 3, v_prawo * 3, vel[:, 1] * 3,
        przod / 7 * h, prawo / 7 * h, dy / 3 * h, dist / 10 * h,
        np.sin(blad_yaw) * h, np.cos(blad_yaw) * h, np.degrees(blad_yaw) / 180 * h,
        (chce_pitch - pitch_d) / 90 * h, celuje,
        hp_on, np.zeros(n), opp_hurt / 10 * h, np.zeros(n),
        opp_ground * h, opp_sprint * h, opp_sneak * h, opp_celuje,
        vo_przod * 3 * h, vo_prawo * 3 * h, opp_vel[:, 1] * 3 * h,
        np.sin(o_blad) * h, np.cos(o_blad) * h, t_ep / 1200,
    ], 1).astype(np.float32)
    assert tick.shape[1] == 41, tick.shape

    # --- weapons (6) ---
    held_ids = np.array([t["inv"]["ids"][t["inv"]["sel"]] if t["inv"]["ids"][t["inv"]["sel"]] is not None else -1
                         for t in seg_ticks], np.int64)
    held_names = [_item_name(items_reg, int(x)) for x in held_ids]
    my_w = np.array([_weapon_code(x) for x in held_names], np.int64)
    opp_w = np.array([_weapon_code(x) for x in opp_main_name], np.int64) * has_opp
    weapons = np.concatenate([_onehot(my_w, 3), _onehot(opp_w, 3)], 1)

    # --- item scalars (67) ---
    trzyma = np.array([_hand_category(x) for x in held_names], np.int64)
    sel = np.array([t["inv"]["sel"] for t in seg_ticks], np.float64)
    item_scalars_parts = []
    # inventory aggregates
    counts = {k: np.zeros(n, np.float64) for k in
              ("arrow", "golden_apple", "food", "blocks", "shield", "bow", "rod", "lava_bucket", "bucket",
               "splash_potion", "potion", "lava_state", "regen")}
    ef_lvl = np.zeros((n, N_EFFECTS), np.float64)
    ef_time = np.zeros((n, N_EFFECTS), np.float64)
    for i, t in enumerate(seg_ticks):
        inv = t["inv"]
        for s_idx in range(41):
            rid = inv["ids"][s_idx]
            if rid is None or rid < 0:
                continue
            name = _item_name(items_reg, int(rid))
            if name is None:
                continue
            cnt = inv["cnt"][s_idx] if inv["cnt"][s_idx] is not None else 0
            if name in ARROW_ITEMS:
                counts["arrow"][i] += cnt
            if name in ("golden_apple", "enchanted_golden_apple"):
                counts["golden_apple"][i] += cnt
            if name in FOOD_ITEMS:
                counts["food"][i] += cnt
            if name in BLOCK_ITEMS:
                counts["blocks"][i] += cnt
            if name == "shield":
                counts["shield"][i] += 1
            if name in ("bow", "crossbow"):
                counts["bow"][i] += 1
            if name == "fishing_rod":
                counts["rod"][i] += 1
            if name == "lava_bucket":
                counts["lava_bucket"][i] += 1
            if name == "bucket":
                counts["bucket"][i] += 1
            if name == "splash_potion":
                counts["splash_potion"][i] += cnt
            if name == "potion":
                counts["potion"][i] += cnt
        for fx in t["p"].get("fx") or []:
            if not isinstance(fx, (list, tuple)) or len(fx) < 3:
                continue
            ename = effects_reg.get(str(fx[0]), "")
            ename = ename.replace("minecraft:", "")
            if ename in EFFECT_INDEX:
                k = EFFECT_INDEX[ename]
                ef_lvl[i, k] = (float(fx[1]) + 1.0) / 2.0
                ef_time[i, k] = min(float(fx[2]) / 60.0, 3.0)
    counts["lava_state"] = np.where(counts["lava_bucket"] > 0, 1.0, np.where(counts["bucket"] > 0, 2.0, 0.0))
    counts["regen"] = (ef_lvl[:, EFFECT_INDEX["regeneration"]] > 0).astype(np.float64)
    zestaw = (np.stack([
        (counts["bow"] > 0), (counts["golden_apple"] + counts["food"] > 0), (counts["shield"] > 0),
        (counts["rod"] > 0), (counts["blocks"] > 0),
    ], 1)).astype(np.float64)

    item_scalars = np.concatenate([
        _onehot(trzyma, 13), (sel / 8)[:, None],
        np.stack([using, np.minimum(useticks / 32.0, 1.5), blocking], 1),
        np.zeros((n, 1)),                                              # shield cooldown (not recorded)
        np.stack([counts["arrow"] / 16, counts["golden_apple"] / 2, counts["food"] / 8, counts["blocks"] / 32], 1),
        zestaw, np.stack([absorption / 4, counts["regen"]], 1),
        _onehot(np.zeros(n, np.int64), 3),                             # fishing hook state (none)
        np.zeros((n, 3)), np.zeros((n, 1)), np.zeros((n, 6)),          # bobber / arrow in flight
        ef_lvl, ef_time,
        np.stack([np.minimum(fire_t / 8, 2), in_lava, on_fire], 1),
        np.stack([counts["lava_state"] / 2, counts["splash_potion"] / 3, counts["potion"] / 2], 1),
        np.stack([has_opp.astype(np.float64), np.zeros(n), np.zeros(n), np.zeros(n)], 1),
        np.zeros((n, 1)),                                              # out of play
    ], 1).astype(np.float32)
    assert item_scalars.shape[1] == ITEM_SCALAR_DIM, item_scalars.shape

    # --- environment blocks (398): not read / zero for shield-axe ---
    env = np.zeros((n, ENV_DIM), np.float32)
    if include_env:
        # only for modes that need world blocks (BUHC); shield-axe skips this entirely
        blocks = np.array([t.get("blocks") or [0] * 75 for t in seg_ticks], np.float32)
        water = np.array([t.get("water") or [0] * 75 for t in seg_ticks], np.float32)
        lava = np.array([t.get("lava") or [0] * 75 for t in seg_ticks], np.float32)
        cobweb = np.array([t.get("cobweb") or [0] * 75 for t in seg_ticks], np.float32)
        terrain = np.array([t.get("terrain") or [0] * 98 for t in seg_ticks], np.float32)
        if terrain.shape[1] == 98:
            terrain[:, :49] = np.clip(terrain[:, :49], -6, 3) / 3
        env = np.concatenate([terrain, blocks, water, lava, cobweb], 1).astype(np.float32)

    # --- lag (18): zeros (real client recording has no server-side action lag view) ---
    lag = np.zeros((n, 18), np.float32)

    # --- round (2): round time + damage balance estimate ---
    bilans = np.zeros(n, np.float64)
    taken = dealt = 0.0
    for i in range(n):
        if i > 0:
            if hp[i] < hp[i - 1] - 1e-6:
                taken += hp[i - 1] - hp[i]
            if hp_reliable and has_opp[i] and has_opp[i - 1] and opp_hp[i] < opp_hp[i - 1] - 1e-6:
                dealt += opp_hp[i - 1] - opp_hp[i]
        bilans[i] = float(bilans0) + dealt - taken
    round_feat = np.stack([t_ep / 1200, bilans / 20], 1).astype(np.float32)

    # --- stun / shield state (4): self shield cooldown, opponent shield cooldown, opponent blocking/using ---
    # An axe hit on a raised shield clears the victim's active item and starts a 5 s (100 tick) cooldown:
    # the victim's blocking flag drops to 0, and their own client may keep "using" true as a prediction while
    # the server refuses the use until the cooldown expires.  The recorder stores the exact self cooldown
    # fraction ("scd") in new recordings; older recordings derive it from that transition signature.  The
    # opponent cooldown is always derived: it starts when our axe attack edge makes the opponent's shield drop.
    prev = dict(blocking=0.0, using=0.0, sel=-1, ui=False, opp_blocking=0.0, opp_using=0.0, atk=False,
                atk_edge=False, held_axe=False, dist=99.0, self_cd=0.0, opp_cd=0.0)
    if stun_state is not None:
        prev.update(stun_state)
    self_cd = np.zeros(n, np.float64)
    opp_cd = np.zeros(n, np.float64)
    atk_held = np.array([bool(t.get("in", {}).get("atk")) for t in seg_ticks], bool)
    atk_click = np.array([bool(t.get("in", {}).get("atk_click")) or
                          any(e[1] == 0 and e[2] == 1 for e in (t.get("mouse") or []))
                          for t in seg_ticks], bool)
    right_held = np.array([bool(t.get("in", {}).get("use")) for t in seg_ticks], bool)
    sel_arr = np.array([int(t["inv"].get("sel", 0)) for t in seg_ticks], np.int64)
    ui_open = np.array([t.get("ui", {}).get("screen", "none") != "none" for t in seg_ticks], bool)
    off_names = []
    for t in seg_ticks:
        rid = t["inv"]["ids"][36] if len(t["inv"]["ids"]) > 36 else None
        off_names.append(_item_name(items_reg, int(rid)) if rid is not None and rid >= 0 else None)
    has_shield = np.array([(h == "shield") or (o == "shield") for h, o in zip(held_names, off_names)], bool)
    is_axe = np.array([h is not None and h.endswith("_axe") for h in held_names], bool)
    opp_axe = np.array([nm is not None and nm.endswith("_axe") for nm in opp_main_name], bool)
    for i, t in enumerate(seg_ticks):
        pb, pu = prev["blocking"], prev["using"]
        p_ob, p_ou = prev["opp_blocking"], prev["opp_using"]
        cur_atk = bool(atk_held[i])
        press = (cur_atk and not prev["atk"]) or bool(atk_click[i])
        scd_raw = t["p"].get("scd")
        if scd_raw is not None:
            cd = float(np.clip(scd_raw, 0.0, 1.0))
        else:
            cd = prev["self_cd"]
            if blocking[i] > 0.5:
                cd = 0.0
            elif (pb > 0.5 and using[i] < 0.5 and right_held[i] and has_shield[i]
                  and sel_arr[i] == prev["sel"] and not ui_open[i]
                  and (opp_axe[i] or (i > 0 and opp_axe[i - 1]))):
                cd = 1.0
            elif cd > 0.0:
                cd = max(0.0, cd - 0.01)
        self_cd[i] = cd
        ocd = prev["opp_cd"]
        if opp_blocking[i] > 0.5:
            ocd = 0.0
        elif ocd <= 0.0 and p_ob > 0.5 and opp_using[i] < 0.5:
            hit = ((prev["atk_edge"] and prev["held_axe"] and prev["dist"] <= 4.5)
                   or (press and is_axe[i] and dist[i] <= 4.5))
            if hit:
                ocd = 1.0
        if ocd > 0.0 and opp_blocking[i] < 0.5:
            opp_cd[i] = ocd
            ocd = max(0.0, ocd - 0.01)
        prev.update(blocking=float(blocking[i]), using=float(using[i]), sel=int(sel_arr[i]),
                    ui=bool(ui_open[i]), opp_blocking=float(opp_blocking[i]), opp_using=float(opp_using[i]),
                    atk=cur_atk, atk_edge=bool(press), held_axe=bool(is_axe[i]), dist=float(dist[i]),
                    self_cd=float(cd), opp_cd=float(ocd))
    if stun_state is not None:
        stun_state.update(prev)
    stun_feat = np.stack([self_cd, opp_cd, opp_blocking, opp_using], 1).astype(np.float32)

    out = np.concatenate([tick, weapons, item_scalars, env, lag, round_feat, stun_feat], 1).astype(np.float32)
    assert out.shape[1] == STATE_DIM, out.shape
    return out


# ----------------------------------------------------------------------------- item tokens

def build_items(seg_ticks, meta, items_reg, vocab):
    """Pack inventory (41 recorded slots) + opponent visible hands into 43-slot item tokens."""
    n = len(seg_ticks)
    ids = np.zeros((n, N_SLOTS), np.int32)
    nums = np.zeros((n, N_SLOTS, ITEM_NUM_DIM), np.float32)
    opp_name = meta.get("opponent")
    if opp_name in (None, "", "unknown"):
        opp_name = None
    for i, t in enumerate(seg_ticks):
        inv = t["inv"]
        sel = inv.get("sel", 0)
        for s_idx in range(41):
            rid = inv["ids"][s_idx]
            if rid is None or rid < 0:
                continue
            name = _item_name(items_reg, int(rid))
            if name is None:
                continue
            vid = vocab.id(name)
            slot = s_idx if s_idx < 36 else (SLOT_OFFHAND if s_idx == 36 else SLOT_ARMOR[s_idx - 37])
            ids[i, slot] = vid
            cnt = inv["cnt"][s_idx] if inv["cnt"][s_idx] is not None else 0
            nums[i, slot, 0] = math.log1p(max(int(cnt), 0)) / 6.0
            if 0 <= s_idx < 9:
                nums[i, slot, 1] = 1.0 if s_idx == sel else 0.0
            dmg = inv["dmg"][s_idx] if inv["dmg"][s_idx] is not None else 0
            if name in MAX_DURABILITY:
                nums[i, slot, 2] = float(np.clip(1.0 - max(int(dmg), 0) / MAX_DURABILITY[name], 0.0, 1.0))
        o = _pick_opponent(t, opp_name)
        if o is not None:
            main_name = _item_name(items_reg, int(o.get("main", -1))) if o.get("main") is not None else None
            off_name = _item_name(items_reg, int(o.get("off", -1))) if o.get("off") is not None else None
            if main_name:
                ids[i, SLOT_OPP_MAIN] = vocab.id(main_name)
                nums[i, SLOT_OPP_MAIN, 0] = math.log1p(1.0) / 6.0
                nums[i, SLOT_OPP_MAIN, 1] = 1.0
            if off_name:
                ids[i, SLOT_OPP_OFF] = vocab.id(off_name)
                nums[i, SLOT_OPP_OFF, 0] = math.log1p(1.0) / 6.0
    return ids, nums


# ----------------------------------------------------------------------------- outcome / file conversion

def outcome_from_record(meta, ticks, end):
    self_name = meta.get("self") or ""
    text = "\n".join(c for t in ticks for c in _chats(t))
    m = re.search(r"胜利者:\s*(\S+)", text)
    if m:
        return 1.0 if m.group(1) == self_name else -1.0
    if "你击败了" in text:
        return 1.0
    if f"{self_name} 获胜" in text or f"（{self_name} 击败" in text:
        return 1.0
    m = re.search(re.escape(self_name) + r"\s+(\d+)\s*[–-]\s*(\d+)", text)
    if m:
        return 1.0 if int(m.group(1)) > int(m.group(2)) else -1.0
    if end.get("winner"):
        return 1.0 if end["winner"] == self_name else -1.0
    return 0.0


def convert_record(path, meta, ticks, end, items_reg, effects_reg, vocab, include_env=False, min_len=40,
                   mode_id=1):
    """Split one recording into per-match dicts (one duel/round per dict, seq npz keys).

    Every returned match is self-contained: `seg` is all zeros (one episode per file) and `tick` restarts at 0
    (0, 1, ..., N-1) for that match, so multi-match recordings are stored as single-match units.
    """
    segs = find_segments(ticks, meta.get("self") or "", min_len=min_len)
    if not segs:
        return []
    raw_actions = encode_raw_actions(ticks)
    inv_labels = inv_move_labels(ticks)
    value = outcome_from_record(meta, ticks, end)
    out = []
    for seg_id, (a, b) in enumerate(segs):
        seg_ticks = ticks[a:b]
        m = b - a
        state = build_state(seg_ticks, meta, items_reg, effects_reg, vocab, include_env=include_env)
        item_ids, item_nums = build_items(seg_ticks, meta, items_reg, vocab)
        # align labels by one tick: state[t] pairs with the input of tick t+1
        actions = np.full((m, 10), -1, np.int16)
        aux = np.zeros((m, 2), np.float32)      # continuous aim target: dyaw/45, dpitch/20 (clipped to +-1)
        for i in range(m - 1):
            j = a + i + 1
            ui_i = seg_ticks[i].get("ui", {}).get("screen", "none") != "none"
            ui_j = ticks[j].get("ui", {}).get("screen", "none") != "none"
            if ui_i or ui_j:
                # inventory / chat screen open: no movement reaches the game, keep only the inventory-move label
                row = NEUTRAL_ACTION.copy()
                row[9] = inv_labels[j]
            else:
                row = raw_actions[j].copy()
                row[9] = inv_labels[j]
                raw_in = ticks[j].get("in", {})
                aux[i, 0] = np.clip(float(raw_in.get("dyaw", 0.0)) / 45.0, -1.0, 1.0)
                aux[i, 1] = np.clip(float(raw_in.get("dpitch", 0.0)) / 20.0, -1.0, 1.0)
            actions[i] = row
        # UI ticks stay valid so the inv_move head is trained on them; mid-drag ticks carry -1 (ignored)
        valid = np.isfinite(state).all(1)
        out.append(dict(
            state=state, item_ids=item_ids, item_nums=item_nums,
            event_ids=np.zeros((m, 4), np.int32), event_ages=np.zeros((m, 4), np.float32),
            actions=actions, aux=aux, seg=np.zeros(m, np.int32), tick=np.arange(m, dtype=np.int32),
            mode=np.full(m, mode_id, np.int8),
            valid=valid, value=np.full(m, value, np.float32),
        ))
    return out


# ----------------------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=r"D:\.minecraft\versions\1.21.11-Fabric\pvprecorder\records",
                    help="recording directory, or comma-separated directories")
    ap.add_argument("--registries", default=r"D:\.minecraft\versions\1.21.11-Fabric\pvprecorder\registries.json")
    ap.add_argument("--out", default="recordings/seq/shield_axe")
    ap.add_argument("--mode", default="shield_axe", help="shield_axe / sword / buhc / all")
    ap.add_argument("--include-env", action="store_true", help="read world blocks into state (needed for BUHC only)")
    ap.add_argument("--min-len", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    reg = json.loads(Path(args.registries).read_text(encoding="utf-8"))
    items_reg, effects_reg = reg.get("items", {}), reg.get("effects", {})
    vocab = ItemVocab()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = []
    for d in (x.strip() for x in args.records.split(",") if x.strip()):
        files.extend(glob.glob(str(Path(d) / "*.jsonl.gz")))
    files = sorted(files)
    if args.limit:
        files = files[:args.limit]
    kept, skipped = [], []
    all_names = set()
    for path in files:
        try:
            meta, ticks, end = load_record(path)
        except Exception as e:  # incomplete gzip while the game is still recording
            skipped.append((path, f"unreadable: {type(e).__name__}"))
            continue
        if not ticks:
            skipped.append((path, "no ticks"))
            continue
        inv_names = {_item_name(items_reg, int(x)) for x in ticks[0]["inv"]["ids"] if x is not None and x >= 0}
        inv_names.discard(None)
        kit = meta.get("mode")
        if kit is None or kit not in MODES:
            kit = classify_kit(inv_names)
        if args.mode != "all" and kit != args.mode:
            skipped.append((path, f"kit={kit}"))
            continue
        for t in ticks:
            for rid in t["inv"]["ids"]:
                if rid is not None and rid >= 0:
                    nm = _item_name(items_reg, int(rid))
                    if nm:
                        all_names.add(nm)
        kept.append((path, meta, ticks, end, kit))

    # extend vocabulary with every item seen in the selected recordings (keeps ids stable and explicit)
    vocab.extend(sorted(all_names))
    vocab.save(out_dir / "vocab.json")

    summary = []
    n_multi = 0
    for path, meta, ticks, end, kit in kept:
        mode_id = MODES.index(kit) if kit in MODES else MODE_UNKNOWN
        matches = convert_record(path, meta, ticks, end, items_reg, effects_reg, vocab,
                                 include_env=args.include_env, min_len=args.min_len, mode_id=mode_id)
        if not matches:
            skipped.append((path, "no usable segment"))
            continue
        stem = Path(path).name[:-len(".jsonl.gz")] if Path(path).name.endswith(".jsonl.gz") else Path(path).stem
        if len(matches) > 1:
            n_multi += 1
        for k, m in enumerate(matches):
            name = f"{stem}.npz" if len(matches) == 1 else f"{stem}_m{k + 1:02d}.npz"
            np.savez_compressed(out_dir / name, **m)
            summary.append(dict(
                file=name, source_record=Path(path).name, source=meta.get("source"), server=meta.get("server"),
                kit=kit, opponent=meta.get("opponent"), format=meta.get("format"),
                match_index=k + 1, matches_in_source=len(matches),
                ticks=int(len(m["seg"])), valid=int(m["valid"].sum()),
                tick_start=int(m["tick"][0]), tick_end=int(m["tick"][-1]),
                value=float(m["value"][0]) if len(m["value"]) else 0.0,
            ))
        print(f"[ok] {stem}: {len(matches)} match(es) -> "
              + ", ".join(f"{s['ticks']}t/{s['valid']}v" for s in summary[-len(matches):]))

    (out_dir / "summary.json").write_text(json.dumps(dict(
        mode=args.mode, include_env=args.include_env, min_len=args.min_len,
        files=len(summary), source_recordings=len(kept), split_recordings=n_multi,
        total_ticks=sum(s["ticks"] for s in summary),
        valid_ticks=sum(s["valid"] for s in summary),
        matches=summary,
    ), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nconverted {len(kept)} recording(s) -> {len(summary)} single-match file(s) "
          f"({n_multi} recording(s) split), {sum(s['ticks'] for s in summary)} ticks "
          f"({sum(s['valid'] for s in summary)} valid) -> {out_dir}")
    if skipped:
        c = Counter(reason.split(":")[0] if reason.startswith("unreadable") else reason for _, reason in skipped)
        print("skipped:", dict(c))


if __name__ == "__main__":
    main()
