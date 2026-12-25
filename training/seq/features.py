"""State feature schema, inventory packing and synthetic data generator for the sequence model.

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

The 1.21.11 recording pipeline (seq/recorder_dataset.py) fills these arrays from pvprecorder ticks with true
per-slot item ids; synthetic_match() produces random arrays for tests and --synthetic training.
"""
import numpy as np

from .vocab import (EMPTY, N_SLOTS, N_INVENTORY, ITEM_NUM_DIM, ItemVocab,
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
