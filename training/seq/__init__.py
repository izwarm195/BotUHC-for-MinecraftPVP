"""Sequence policy network package (2 s window, compact causal Transformer, flexible item tokens)."""
from .config import SeqConfig, PRESETS, preset, GLOWY, GLOWY_BASE, N_HEADS, HEAD_NAMES
from .model import SeqPolicyNet, KVCache, build_causal_mask
from .vocab import (ItemVocab, N_SLOTS, ITEM_NUM_DIM, MODES, SLOT_MAIN, SLOT_OFFHAND, SLOT_OPP_MAIN,
                    SLOT_OPP_OFF, encode_inv_move, decode_inv_move, INV_MOVE_CHOICES)
from .features import STATE_DIM, state_from_raw, items_from_raw, pack_inventory, synthetic_match

__all__ = [
    "SeqConfig", "PRESETS", "preset", "GLOWY", "GLOWY_BASE", "N_HEADS", "HEAD_NAMES",
    "SeqPolicyNet", "KVCache", "build_causal_mask",
    "ItemVocab", "N_SLOTS", "ITEM_NUM_DIM", "MODES", "SLOT_MAIN", "SLOT_OFFHAND", "SLOT_OPP_MAIN", "SLOT_OPP_OFF",
    "encode_inv_move", "decode_inv_move", "INV_MOVE_CHOICES",
    "STATE_DIM", "state_from_raw", "items_from_raw", "pack_inventory", "synthetic_match",
]
