"""Item / slot / event vocabularies and action helpers for the sequence model.

Item state is token-based (item id embedding + slot embedding + numeric attributes), so new items (UHC kits,
potions, pearls, cobwebs, totems, ...) only need a vocabulary entry - never a change in network shape.

Full inventory layout (43 slots): 0-8 hotbar, 9-35 main inventory (27), 36 offhand, 37-40 armor,
41-42 opponent visible mainhand / offhand.  This lets the model see items stored in the backpack (BUHC)
and fetch them with the inventory-move action head.
"""
import json
from pathlib import Path

EMPTY = 0
UNKNOWN = 1

# Slot layout for item tokens (43 slots).
SLOT_HOTBAR = list(range(0, 9))
SLOT_MAIN = list(range(9, 36))          # 27 main inventory slots (backpack)
SLOT_OFFHAND = 36
SLOT_ARMOR = [37, 38, 39, 40]           # head, chest, legs, feet
SLOT_OPP_MAIN = 41
SLOT_OPP_OFF = 42

SLOT_NAMES = (
    [f"hotbar{i}" for i in range(9)]
    + [f"inv{i}" for i in range(27)]
    + ["offhand", "armor_head", "armor_chest", "armor_legs", "armor_feet", "opp_mainhand", "opp_offhand"]
)
N_SLOTS = len(SLOT_NAMES)                # 43
N_INVENTORY = 36                         # 9 hotbar + 27 main
N_MAIN = len(SLOT_MAIN)

# Numeric attributes per slot: [log1p(count)/6, selected, durability fraction, cooldown fraction]
ITEM_NUM_DIM = 4

# Inventory-move action head: 0 = none; otherwise 1 + src*9 + dst, src in 0..35 (hotbar+main), dst in 0..8 (hotbar).
# A swap between two hotbar slots is also expressible (src<9). The mod/client executes it as an atomic swap macro.
INV_MOVE_NONE = 0
INV_MOVE_CHOICES = 1 + N_INVENTORY * 9   # 325


def encode_inv_move(src: int, dst: int) -> int:
    """(source slot 0..35, destination hotbar slot 0..8) -> action code 1..324."""
    assert 0 <= src < N_INVENTORY and 0 <= dst < 9
    return 1 + int(src) * 9 + int(dst)


def decode_inv_move(code: int):
    """Action code -> (src, dst) or None for 0."""
    if code <= 0:
        return None
    code -= 1
    return code // 9, code % 9


# Data-collection modes (metadata only; the model infers the mode from the kit in the item tokens).
MODES = ["sword", "shield_axe", "buhc"]
MODE_UNKNOWN = -1

# Default vocabulary: common 26.3 / 1.21.11 PvP, shield-axe and BUHC items. Extend with ItemVocab.extend() or JSON.
DEFAULT_ITEMS = [
    "diamond_sword", "diamond_axe", "iron_sword", "iron_axe", "netherite_sword", "netherite_axe",
    "stone_sword", "stone_axe", "wooden_sword", "wooden_axe", "golden_sword", "golden_axe",
    "diamond_pickaxe", "iron_pickaxe", "stone_pickaxe", "wooden_pickaxe", "netherite_pickaxe", "shears",
    "mace", "trident", "spear", "shield", "bow", "crossbow", "arrow", "spectral_arrow", "tipped_arrow",
    "fishing_rod", "wind_charge", "ender_pearl", "ender_eye",
    "golden_apple", "enchanted_golden_apple", "cooked_beef", "cooked_porkchop", "bread", "rotten_flesh",
    "dried_kelp", "suspicious_stew", "honey_bottle", "milk_bucket",
    "potion", "splash_potion", "lingering_potion", "experience_bottle",
    "water_bucket", "lava_bucket", "bucket", "powder_snow_bucket",
    "cobblestone", "obsidian", "dirt", "oak_planks", "spruce_planks", "birch_planks", "stone", "end_stone",
    "netherrack", "scaffolding", "oak_log", "sand", "gravel",
    "cobweb", "flint_and_steel", "fire_charge", "tnt", "respawn_anchor", "glowstone", "crying_obsidian",
    "totem_of_undying", "snowball", "egg", "anvil", "piston", "slime_block", "honey_block",
    "diamond_helmet", "diamond_chestplate", "diamond_leggings", "diamond_boots",
    "netherite_helmet", "netherite_chestplate", "netherite_leggings", "netherite_boots",
    "iron_helmet", "iron_chestplate", "iron_leggings", "iron_boots",
    "golden_helmet", "golden_chestplate", "golden_leggings", "golden_boots",
    "leather_helmet", "leather_chestplate", "leather_leggings", "leather_boots",
    "elytra", "turtle_helmet",
]

# RAW 249 hand category (mod kategoria(), bridge.TRZYMA 0..12) -> vocabulary name
RAW_HAND_CATEGORY = {
    0: None, 1: "diamond_sword", 2: "diamond_axe", 3: "bow", 4: "golden_apple", 5: "cooked_beef",
    6: "fishing_rod", 7: "cobblestone", 8: "unknown_other", 9: "lava_bucket", 10: "bucket",
    11: "splash_potion", 12: "potion",
}

# Event types for optional event tokens (0 = padding)
EVENT_NAMES = [
    "pad", "hurt_taken", "hurt_dealt", "shield_raise", "shield_break", "shield_block",
    "attack_hit", "attack_miss", "item_use_start", "item_use_end", "slot_change", "block_place",
    "potion_apply", "opponent_jump", "opponent_sprint", "opponent_switch", "death",
    "inv_open", "inv_swap", "inv_close",
]


class ItemVocab:
    """Bidirectional name <-> id map with reserved EMPTY(0) / UNKNOWN(1) rows."""

    def __init__(self, names=None):
        self.names = [None, None]           # index 0 = EMPTY, 1 = UNKNOWN
        self.index = {}
        for n in (DEFAULT_ITEMS if names is None else names):
            self.add(n)

    def add(self, name: str) -> int:
        name = str(name).strip().lower().replace("minecraft:", "")
        if name in self.index:
            return self.index[name]
        self.names.append(name)
        self.index[name] = len(self.names) - 1
        return self.index[name]

    def extend(self, names) -> "ItemVocab":
        for n in names:
            self.add(n)
        return self

    def id(self, name) -> int:
        if name is None:
            return EMPTY
        name = str(name).strip().lower().replace("minecraft:", "")
        return self.index.get(name, UNKNOWN)

    def name(self, i: int):
        return self.names[i] if 0 <= i < len(self.names) else None

    def __len__(self):
        return len(self.names)

    def to_dict(self) -> dict:
        return {"names": [n for n in self.names[2:]]}

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "ItemVocab":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d.get("names", []))

    @classmethod
    def from_minecraft_registry(cls, item_ids) -> "ItemVocab":
        """Build from an iterable of registry ids such as 'minecraft:diamond_sword' (order = embedding rows)."""
        return cls(item_ids)


def raw_hand_to_id(cat: int, vocab: ItemVocab) -> int:
    """Map the mod's RAW hand category (0..12) to a vocabulary id."""
    name = RAW_HAND_CATEGORY.get(int(cat), None)
    if name is None:
        return EMPTY
    return vocab.id(name) if name in vocab.index else UNKNOWN
