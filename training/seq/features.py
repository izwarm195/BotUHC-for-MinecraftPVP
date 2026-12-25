"""State feature schema, RAW-249 compatibility builder and synthetic data generator for the sequence model.

A "tick record" for the sequence model is:
  state      [N, STATE_DIM]   float32   scalar/continuous features of one tick (normalized inside the network)
  item_ids   [N, 43]          int32     item vocabulary ids per slot (0 = empty): 9 hotbar + 27 main inventory
                                        + offhand + 4 armor + 2 opponent visible
  item_nums  [N, 43, 4]       float32   [log1p(count)/6, selected, durability, cooldown]
  event_ids  [N, MAX_EVENTS]  int32     optional recent events (0 = padding)
  event_ages [N, MAX_EVENTS]  float32   event age in ticks / window
  actions    [N, 10]          int16     action indices per head (-1 = ignore / no label); head 9 = inv_move
  seg        [N]              int32     round / segment id (attention never crosses segments)
  tick       [N]              int32     match tick: 0 at duel start, +1 per tick (restarts for every match)
  mode       [N]              int8      optional recording mode metadata (0 sword, 1 shield_axe, 2 buhc, -1 ?)
  valid      [N]              bool      valid tick
  value      [N]              float32   optional return / outcome target

The RAW adapter reproduces the existing mod's 249-number observation into this format (single tick; fair/delayed
opponent view is passed as `on`).  The 1.21.11 recording pipeline will emit the same arrays directly with true
per-slot item ids.
"""
import numpy as np

import bridge as B
from .vocab import (EMPTY, N_SLOTS, N_INVENTORY, ITEM_NUM_DIM, ItemVocab, raw_hand_to_id,
                    SLOT_OFFHAND, SLOT_ARMOR, SLOT_OPP_MAIN, SLOT_OPP_OFF, SLOT_HOTBAR, SLOT_MAIN,
                    MODES, MODE_UNKNOWN)
from .config import GLOWY

# ----------------------------------------------------------------------------- state schema

STATE_GROUPS = [
    ("tick_self_opp", 41),      # same 41 features as the old cechy_ticku
    ("weapons", 6),             # my/opp weapon one-hot (3+3)
    ("item_scalars", 67),       # RAW item columns kept as scalars (hand category, counts, using, effects, ...)
    ("terrain", 98),            # 7x7 height + 7x7 lava
    ("blocks", 75),             # 3x5x5: non-air
    ("water", 75),              # 3x5x5: water mask; non-water/non-lava/non-cobweb blocks are all just "other"
    ("lava", 75),               # 3x5x5: lava mask
    ("cobweb", 75),             # 3x5x5: cobweb mask
    ("lag", 18),                # actions in flight (2x8) + two delays
    ("round", 2),               # round time, damage balance
    ("stun", 4),                # self shield cooldown, opponent shield cooldown, opponent blocking, opponent using
]
ITEM_SCALAR_DIM = 67
STATE_DIM = sum(n for _, n in STATE_GROUPS)      # 536
assert STATE_DIM == 536, STATE_DIM

N_EFFECTS = 7
N_MIKSTUR = 10


def _onehot(v, k):
    v = np.clip(np.asarray(v).astype(np.int64), 0, k - 1)
    return np.eye(k, dtype=np.float32)[v]


def _rotate(dx, dz, s, c):
    """World (dx, dz) -> (forward, right) for yaw with (sin, cos) = (s, c)."""
    return -dx * s + dz * c, -dx * c - dz * s


def state_from_raw(obs, on, t_ep=None, bilans=None, prawy=None, lag=None, hp_on=None,
                   celuje=None, widzi=None, wypadl=None):
    """Build [N, STATE_DIM] single-tick state from the existing RAW 249 observation.

    obs: [N, RAW] own observation; on: [N, RAW] target as seen by the player (delayed by ping in fair mode).
    Optional arrays default to zeros: t_ep [N], bilans [N], prawy [N], lag [N, 18], hp_on [N], celuje [N],
    widzi [N, 4], wypadl [N].
    """
    n = len(obs)
    ja = obs
    z = lambda v: np.zeros(n, np.float32) if v is None else np.asarray(v, np.float32)
    t_ep, bilans, prawy = z(t_ep), z(bilans), z(prawy)
    celuje = ja[:, B.CELUJE] if celuje is None else np.asarray(celuje, np.float32)
    hp_on = on[:, B.HP] if hp_on is None else np.asarray(hp_on, np.float32)
    widzi = np.zeros((n, 4), np.float32) if widzi is None else np.asarray(widzi, np.float32)
    wypadl = z(wypadl)

    # --- 41 tick features (mirrors features.cechy_ticku, single tick) ---
    yaw = np.radians(ja[:, B.YAW])
    s, c = np.sin(yaw), np.cos(yaw)
    dx, dy, dz = on[:, B.X] - ja[:, B.X], on[:, B.Y] - ja[:, B.Y], on[:, B.Z] - ja[:, B.Z]
    przod, prawo = _rotate(dx, dz, s, c)
    poziom = np.hypot(dx, dz) + 1e-6
    blad_yaw = np.arctan2(prawo, przod)
    chce_pitch = -np.degrees(np.arctan2(dy, poziom))
    v_przod, v_prawo = _rotate(ja[:, B.VX], ja[:, B.VZ], s, c)
    vo_przod, vo_prawo = _rotate(on[:, B.VX], on[:, B.VZ], s, c)
    yaw_on = np.radians(on[:, B.YAW])
    so, co = np.sin(yaw_on), np.cos(yaw_on)
    o_przod, o_prawo = _rotate(-dx, -dz, so, co)
    o_blad = np.arctan2(o_prawo, o_przod)
    tick = np.stack([
        ja[:, B.HP] / 20, ja[:, B.JEDZENIE] / 20, ja[:, B.NASYCENIE] / 5, ja[:, B.PASEK], ja[:, B.HURT] / 10,
        ja[:, B.NIETYK] / 20, ja[:, B.ZIEMIA], ja[:, B.SPRINT], ja[:, B.KUCA],
        ja[:, B.X] / 7, ja[:, B.Y] / 3, ja[:, B.Z] / 7, s, c, ja[:, B.PITCH] / 90,
        v_przod * 3, v_prawo * 3, ja[:, B.VY] * 3,
        przod / 7, prawo / 7, dy / 3, np.sqrt(dx * dx + dy * dy + dz * dz) / 10,
        np.sin(blad_yaw), np.cos(blad_yaw), np.degrees(blad_yaw) / 180, (chce_pitch - ja[:, B.PITCH]) / 90,
        celuje,
        hp_on / 20, on[:, B.PASEK], on[:, B.HURT] / 10, on[:, B.NIETYK] / 20, on[:, B.ZIEMIA], on[:, B.SPRINT],
        on[:, B.KUCA], on[:, B.CELUJE], vo_przod * 3, vo_prawo * 3, on[:, B.VY] * 3,
        np.sin(o_blad), np.cos(o_blad),
        t_ep / 1200,
    ], 1).astype(np.float32)

    # --- weapons ---
    bron = _onehot(np.clip(ja[:, B.BRON], 0, 2), 3)
    bron_on = _onehot(np.clip(on[:, B.BRON], 0, 2), 3)

    # --- item scalars (compatibility block; the flexible item path is item_ids/item_nums) ---
    zestaw = ja[:, B.ZESTAW].astype(np.int64)
    mask5 = np.stack([(zestaw >> b) & 1 for b in range(5)], 1).astype(np.float32)
    spl = ja[:, B.HAK] > 0.5
    sp, sb = _rotate(on[:, B.SPLAWIK_X] - ja[:, B.X], on[:, B.SPLAWIK_Z] - ja[:, B.Z], s, c)
    bobber = np.stack([sp / 7, sb / 7, (on[:, B.SPLAWIK_Y] - ja[:, B.Y]) / 3], 1) * spl[:, None]
    jest_s = on[:, B.STRZALA_JEST] > 0.5
    ap, ab = _rotate(on[:, B.STRZALA_X] - ja[:, B.X], on[:, B.STRZALA_Z] - ja[:, B.Z], s, c)
    vp, vb = _rotate(on[:, B.STRZALA_VX], on[:, B.STRZALA_VZ], s, c)
    strz = np.stack([ap / 10, ab / 10, (on[:, B.STRZALA_Y] - ja[:, B.Y]) / 3, vp, vb, on[:, B.STRZALA_VY]], 1) * jest_s[:, None]
    ef_lvl = ja[:, B.EFEKT:B.EFEKT + 2 * N_EFFECTS:2] / 2
    ef_time = np.minimum(ja[:, B.EFEKT + 1:B.EFEKT + 2 * N_EFFECTS:2] / 60, 3)
    fire = np.stack([np.minimum(ja[:, B.OGIEN_T] / 8, 2), ja[:, B.W_LAWIE], ja[:, B.PALI_SIE]], 1)
    extra_items = np.stack([ja[:, B.WIADRO] / 2, ja[:, B.LECZENIE] / 3, ja[:, B.MIKSTURA_ILE] / 2], 1)
    widzi_f = ja[:, B.WIDZI:B.WIDZI + 4].astype(np.float32)
    wypadl_f = ja[:, B.WYPADL:B.WYPADL + 1].astype(np.float32)
    item_scalars = np.concatenate([
        _onehot(ja[:, B.TRZYMA], 13), ja[:, B.SLOT][:, None] / 8,
        np.stack([ja[:, B.UZYWA], np.minimum(ja[:, B.UZYCIE] / 32, 1.5), ja[:, B.BLOKUJE]], 1),
        ja[:, B.TARCZA_CD][:, None],
        np.stack([ja[:, B.STRZALY] / 16, ja[:, B.JABLKA] / 2, ja[:, B.STEKI] / 8, ja[:, B.BLOKI] / 32], 1),
        mask5, np.stack([ja[:, B.ABSORPCJA] / 4, ja[:, B.REGEN]], 1),
        _onehot(ja[:, B.HAK], 3), bobber, jest_s[:, None].astype(np.float32), strz,
        ef_lvl, ef_time, fire, extra_items, widzi_f, wypadl_f,
    ], 1).astype(np.float32)
    assert item_scalars.shape[1] == ITEM_SCALAR_DIM, item_scalars.shape

    terrain = np.concatenate([
        np.clip(ja[:, B.MAPA_H:B.MAPA_H + B.N_MAPA], -6, 3) / 3,
        ja[:, B.MAPA_L:B.MAPA_L + B.N_MAPA],
    ], 1).astype(np.float32)
    blocks = ja[:, B.VOKSELE:B.VOKSELE + 75].astype(np.float32)
    # RAW 249 only knows non-air; pvprecorder-v2 additionally records these masks.
    # Old RAW input therefore leaves them zero, so every non-air cell reads as "other".
    water = np.zeros((n, 75), np.float32)
    lava = np.zeros((n, 75), np.float32)
    cobweb = np.zeros((n, 75), np.float32)
    if lag is None:
        lag = np.zeros((n, 18), np.float32)
    lag = np.asarray(lag, np.float32)
    round_feat = np.stack([t_ep / 1200, bilans / 20], 1).astype(np.float32)
    # stun / shield state: own shield cooldown from the RAW observation, opponent flags from the target view
    stun = np.stack([ja[:, B.TARCZA_CD], np.zeros(n, np.float32), on[:, B.BLOKUJE], on[:, B.UZYWA]],
                    1).astype(np.float32)

    out = np.concatenate([tick, bron, bron_on, item_scalars, terrain, blocks, water, lava, cobweb, lag,
                          round_feat, stun], 1)
    assert out.shape[1] == STATE_DIM, (out.shape, STATE_DIM)
    return out.astype(np.float32)


# ----------------------------------------------------------------------------- item tokens from RAW

def items_from_raw(obs, on, vocab: ItemVocab, shield_cd=None):
    """Build (item_ids [N,16], item_nums [N,16,4]) from RAW 249 observations.

    Uses the stage-5/6 kit layout for slots 1..8 when the round mask says the item exists, and overwrites the
    selected slot with the actual main-hand category (TRZYMA).  Slots that RAW cannot reveal stay EMPTY.
    """
    n = len(obs)
    ids = np.zeros((n, N_SLOTS), np.int32)
    nums = np.zeros((n, N_SLOTS, ITEM_NUM_DIM), np.float32)

    def put(slot, item_id, count=1.0, selected=0.0, dur=0.0, cd=0.0):
        ids[:, slot] = item_id
        nums[:, slot, 0] = np.log1p(np.maximum(count, 0)) / 6.0
        nums[:, slot, 1] = selected
        nums[:, slot, 2] = dur
        nums[:, slot, 3] = cd

    def build_side(o):
        m = o[:, B.ZESTAW].astype(np.int64)
        put(1, np.where((m & 1) > 0, vocab.id("bow"), EMPTY))
        put(2, np.where((m & 2) > 0, vocab.id("golden_apple"), EMPTY), count=o[:, B.JABLKA])
        put(3, np.where((m & 2) > 0, vocab.id("cooked_beef"), EMPTY), count=o[:, B.STEKI])
        put(4, np.where((m & 8) > 0, vocab.id("fishing_rod"), EMPTY))
        put(5, np.where((m & 16) > 0, vocab.id("cobblestone"), EMPTY), count=o[:, B.BLOKI])
        widro = o[:, B.WIADRO]
        w_id = np.where(widro == 1, vocab.id("lava_bucket"), np.where(widro == 2, vocab.id("bucket"), EMPTY))
        w_id = np.where((m & 32) > 0, w_id, EMPTY)
        put(6, w_id)
        put(7, np.where((m & 64) > 0, vocab.id("splash_potion"), EMPTY), count=o[:, B.LECZENIE])
        put(8, np.where((m & 128) > 0, vocab.id("potion"), EMPTY), count=o[:, B.MIKSTURA_ILE])
        # selected slot: overwrite with the true main-hand item category
        sel = np.clip(o[:, B.SLOT].astype(np.int64), 0, 8)
        hand = np.array([raw_hand_to_id(int(c), vocab) for c in o[:, B.TRZYMA]], np.int32)
        for s in range(9):
            w = sel == s
            if w.any():
                ids[w, s] = hand[w]
                nums[w, s, 1] = 1.0
                nums[w, s, 0] = np.log1p(1.0) / 6.0
        # offhand shield from the kit mask
        put(SLOT_OFFHAND, np.where((m & 4) > 0, vocab.id("shield"), EMPTY))
        if shield_cd is not None:
            nums[:, SLOT_OFFHAND, 3] = np.asarray(shield_cd, np.float32)

    build_side(obs)
    # opponent visible slots: main hand category + offhand shield from its own kit mask
    ids[:, SLOT_OPP_MAIN] = np.array([raw_hand_to_id(int(c), vocab) for c in on[:, B.TRZYMA]], np.int32)
    nums[:, SLOT_OPP_MAIN, 0] = np.log1p(1.0) / 6.0
    nums[:, SLOT_OPP_MAIN, 1] = 1.0
    opp_mask = on[:, B.ZESTAW].astype(np.int64)
    ids[:, SLOT_OPP_OFF] = np.where((opp_mask & 4) > 0, vocab.id("shield"), EMPTY)
    nums[:, SLOT_OPP_OFF, 0] = np.log1p(1.0) / 6.0
    return ids, nums


def pack_inventory(inv_ids, inv_counts, selected_slot=0, offhand_id=0, offhand_count=1,
                   armor_ids=None, armor_counts=None, durability=None, cooldowns=None,
                   opp_main_id=0, opp_off_id=0):
    """Pack a full 36-slot inventory (hotbar 0-8 + main 9-35) into the 43-slot item token tensors.

    inv_ids / inv_counts: [N, 36] vocabulary ids and stack counts. selected_slot: [N] or int 0..8.
    durability / cooldowns: optional [N, N_SLOTS] float arrays in 0..1. Returns (ids [N,43], nums [N,43,4]).
    This is the entry point for the 1.21.11 recording pipeline and for synthetic BUHC tests.
    """
    inv_ids = np.asarray(inv_ids, np.int32)
    inv_counts = np.asarray(inv_counts, np.float32)
    n = len(inv_ids)
    assert inv_ids.shape[1] == N_INVENTORY, inv_ids.shape
    ids = np.zeros((n, N_SLOTS), np.int32)
    nums = np.zeros((n, N_SLOTS, ITEM_NUM_DIM), np.float32)
    ids[:, :N_INVENTORY] = inv_ids
    nums[:, :N_INVENTORY, 0] = np.log1p(np.maximum(inv_counts, 0)) / 6.0
    sel = np.asarray(selected_slot, np.int32)
    if sel.ndim == 0:
        sel = np.full(n, int(sel), np.int32)
    nums[np.arange(n), sel, 1] = 1.0
    ids[:, SLOT_OFFHAND] = np.asarray(offhand_id, np.int32)
    nums[:, SLOT_OFFHAND, 0] = np.log1p(np.maximum(np.asarray(offhand_count, np.float32), 0)) / 6.0
    if armor_ids is not None:
        ids[:, SLOT_ARMOR] = np.asarray(armor_ids, np.int32)
        ac = np.ones((n, 4), np.float32) if armor_counts is None else np.asarray(armor_counts, np.float32)
        nums[:, SLOT_ARMOR, 0] = np.log1p(np.maximum(ac, 0)) / 6.0
    ids[:, SLOT_OPP_MAIN] = np.asarray(opp_main_id, np.int32)
    nums[:, SLOT_OPP_MAIN, 0] = np.log1p(1.0) / 6.0
    nums[:, SLOT_OPP_MAIN, 1] = 1.0
    ids[:, SLOT_OPP_OFF] = np.asarray(opp_off_id, np.int32)
    nums[:, SLOT_OPP_OFF, 0] = np.log1p(1.0) / 6.0
    if durability is not None:
        nums[..., 2] = np.asarray(durability, np.float32)
    if cooldowns is not None:
        nums[..., 3] = np.asarray(cooldowns, np.float32)
    return ids, nums


# ----------------------------------------------------------------------------- synthetic data

def synthetic_match(length=512, seed=0, glowy=GLOWY, n_episodes=2,
                    vocab_size=64, n_slots=N_SLOTS, item_num_dim=ITEM_NUM_DIM, state_dim=STATE_DIM,
                    max_events=4, event_vocab=32, with_mode=True):
    """Random match arrays for smoke tests / --synthetic training (same keys as recorded .npz)."""
    rng = np.random.default_rng(seed)
    n = int(length)
    state = rng.standard_normal((n, state_dim)).astype(np.float32) * 0.5
    item_ids = rng.integers(0, min(vocab_size, 8), (n, n_slots)).astype(np.int32)
    item_ids[rng.random((n, n_slots)) < 0.5] = 0
    item_nums = rng.random((n, n_slots, item_num_dim)).astype(np.float32) * 0.5
    item_nums[..., 1] = (item_nums[..., 1] > 0.45).astype(np.float32)
    event_ids = np.zeros((n, max_events), np.int32)
    event_ages = np.zeros((n, max_events), np.float32)
    # episodes: contiguous segments
    seg = np.zeros(n, np.int32)
    cuts = np.sort(rng.choice(np.arange(64, n - 32), size=max(0, n_episodes - 1), replace=False)) if n_episodes > 1 and n > 96 else np.array([], int)
    for c in cuts:
        seg[c:] += 1
    tick = np.zeros(n, np.int32)
    starts = [0] + (np.flatnonzero(seg[1:] != seg[:-1]) + 1).tolist() if n else []
    for i, st_ in enumerate(starts):
        en_ = starts[i + 1] if i + 1 < len(starts) else n
        tick[st_:en_] = np.arange(en_ - st_, dtype=np.int32)
    # actions per head (int16: the inv_move head has 325 choices)
    actions = np.stack([rng.integers(0, g, n) for g in glowy], 1).astype(np.int16)
    # some labels masked out
    actions[rng.random(n) < 0.02] = -1
    valid = np.ones(n, bool)
    value = rng.standard_normal(n).astype(np.float32)
    out = dict(state=state, item_ids=item_ids, item_nums=item_nums, event_ids=event_ids, event_ages=event_ages,
               actions=actions, seg=seg, tick=tick, valid=valid, value=value)
    if with_mode:
        out["mode"] = (np.asarray(seg, np.int32) % len(MODES)).astype(np.int8)
    return out


def prev_actions(actions, seg):
    """a_{t-1} with -1 at segment starts (used as model input; no leakage of a_t)."""
    prev = np.full_like(actions, -1)
    if len(actions) > 1:
        prev[1:] = actions[:-1]
    start = np.ones(len(actions), bool)
    start[1:] = seg[1:] != seg[:-1]
    prev[start] = -1
    return prev
