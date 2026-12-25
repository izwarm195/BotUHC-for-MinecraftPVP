"""Configuration and presets for the sequence policy network (10 s window, compact causal Transformer)."""
from dataclasses import dataclass, asdict, fields

from .vocab import INV_MOVE_CHOICES, N_SLOTS

# Action heads: the 9 original 26.3 heads (features.GLOWY) plus the BUHC inventory-move head.
#   movement(9), jump, sprint, attack, sneak, yaw(15), pitch(9), slot(10), right button(3), inv_move(325)
GLOWY_BASE = (9, 2, 2, 2, 2, 15, 9, 10, 3)
GLOWY = GLOWY_BASE + (INV_MOVE_CHOICES,)
N_HEADS = len(GLOWY)            # 10
HEAD_NAMES = ["move", "jump", "sprint", "attack", "sneak", "yaw", "pitch", "slot", "right", "inv_move"]


@dataclass
class SeqConfig:
    # ---- per-tick input ----
    state_dim: int = 536            # F_state, must match seq.features.STATE_DIM
    n_slots: int = N_SLOTS          # 43: 9 hotbar + 27 main inventory + offhand + 4 armor + 2 opponent visible
    item_vocab_size: int = 2048     # embedding table rows (>= len(ItemVocab)); 0=EMPTY, 1=UNKNOWN
    item_num_dim: int = 4           # numeric attributes per slot
    item_dim: int = 64              # item token width
    item_queries: int = 4           # attention-pool queries over the slot set
    state_hidden: int = 0           # >0: two-layer MLP state encoder (state_dim -> state_hidden -> d_model)
    event_vocab_size: int = 32
    max_events: int = 4
    event_dim: int = 32
    action_emb_dim: int = 24
    use_tick: bool = True           # explicit match-tick input (ticks since the duel started, reset per match)
    use_latency: bool = False       # extra-latency conditioning: delay id (0..n_delay-1) embedded into the tick token
    n_delay: int = 4                # number of latency bins (0 = standard 1-tick alignment, 1..3 = extra ticks)
    factor_inv_move: bool = False   # factorise the 325-way inv_move head into src(36+none) x dst(9) logits
    # ---- temporal trunk ----
    window: int = 200               # 10 s at 20 Hz: causal sliding-window attention
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 4             # GQA
    qkv_mlp: bool = False           # replace the Q/K/V linear projections with small MLPs
    qkv_mlp_ratio: float = 0.5      # hidden width of the Q/K/V MLPs relative to d_model
    mlp_ratio: float = 8.0 / 3.0
    rope_theta: float = 10000.0
    dropout: float = 0.0
    attn_sink: bool = True
    value_residual: bool = True
    # ---- heads ----
    glowy: tuple = GLOWY
    aux_out: int = 0                # optional auxiliary regression head (pretraining)

    def __post_init__(self):
        self.glowy = tuple(int(g) for g in self.glowy)
        assert len(self.glowy) == N_HEADS, (len(self.glowy), N_HEADS)
        assert self.d_model % self.n_heads == 0
        assert self.n_heads % self.n_kv_heads == 0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_logits(self) -> int:
        return sum(self.glowy)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["glowy"] = list(self.glowy)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SeqConfig":
        names = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in names}
        if "use_tick" not in d:
            d["use_tick"] = False       # old seq-v1 checkpoints had no explicit tick input
        if "qkv_mlp" not in d:
            d["qkv_mlp"] = False        # old seq checkpoints used plain linear Q/K/V projections
        if "glowy" in d:
            d["glowy"] = tuple(d["glowy"])
        return cls(**d)


PRESETS = {
    # name: (d_model, n_layers, n_heads, n_kv_heads, item_dim)
    "S": dict(d_model=256, n_layers=4, n_heads=16, n_kv_heads=2, item_dim=48, qkv_mlp=True),
    "M": dict(d_model=384, n_layers=6, n_heads=16, n_kv_heads=4, item_dim=64, qkv_mlp=True),
    # M2: same trunk as M but 8 item-pool queries (more slot detail) - used by the v11-v15 models
    "M2": dict(d_model=384, n_layers=6, n_heads=16, n_kv_heads=4, item_dim=64, item_queries=8, qkv_mlp=True),
    # M4: wider + deeper trunk (d_model 512, 8 layers, head_dim 32), richer item pooling (12 queries,
    # item_dim 96) and a two-layer state encoder - used by the v16 model (~26M params)
    "M4": dict(d_model=512, n_layers=8, n_heads=16, n_kv_heads=4, item_dim=96, item_queries=12, qkv_mlp=True,
               state_hidden=768),
    "L": dict(d_model=512, n_layers=8, n_heads=32, n_kv_heads=8, item_dim=96, qkv_mlp=True),
}


def preset(name: str = "M", **overrides) -> SeqConfig:
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    kw = dict(PRESETS[name])
    kw.update(overrides)
    return SeqConfig(**kw)
