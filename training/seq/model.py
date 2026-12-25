"""Sequence policy/value network: 10 s of state per decision, compact modern causal Transformer.

Per tick:
  state vector  -> linear projection
  16 item slots -> item-id embedding + slot embedding + numeric attributes -> attention-pooled summary
  events        -> type embedding + age projection -> pooled summary
  prev action   -> per-head embedding
  match tick    -> two-feature projection (tick/1200, log1p(tick)/log1p(1200)), reset at each duel start
  fused         -> one token per tick
Temporal trunk: pre-RMSNorm, QK-Norm, RoPE, GQA, causal sliding window (W ticks), attention sink,
SwiGLU FFN, optional value residual (ResFormer style). Q/K/V projections can be plain linears or small
bottleneck MLPs (`cfg.qkv_mlp`). Outputs 10 action heads (9 original GLOWY heads + BUHC inventory-move head)
and a value. Supports full-chunk causal training and incremental KV-cache decoding.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SeqConfig, N_HEADS


# ----------------------------------------------------------------------------- building blocks

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class RunningNorm(nn.Module):
    """Per-feature running mean/variance (same idea as the old Normalizacja), clipped to +-5."""

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("n", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1]).float()
        if x.numel() == 0:
            return
        b_mean, b_var, b_n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = b_mean - self.mean
        n = self.n + b_n
        self.mean += delta * b_n / n
        self.var = (self.var * self.n + b_var * b_n + delta ** 2 * self.n * b_n / n) / n
        self.n = n

    @torch.no_grad()
    def set_stats(self, mean, var, n=1e7):
        self.mean.copy_(torch.as_tensor(mean, dtype=self.mean.dtype, device=self.mean.device))
        self.var.copy_(torch.as_tensor(var, dtype=self.var.dtype, device=self.var.device))
        self.n.fill_(float(n))

    def forward(self, x):
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -5.0, 5.0)


def rope_freqs(seq_len: int, head_dim: int, theta: float, device, dtype=torch.float32):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)                    # [L, hd/2]
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(x, cos, sin):
    """x: [B, H, T, hd]; cos/sin: [B, 1, T, hd/2]."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


class ItemSetEncoder(nn.Module):
    """16 slot tokens -> attention-pooled summary. Item ids index a growable vocabulary table."""

    def __init__(self, cfg: SeqConfig):
        super().__init__()
        self.vocab_size = cfg.item_vocab_size
        self.item_emb = nn.Embedding(cfg.item_vocab_size, cfg.item_dim)
        self.slot_emb = nn.Embedding(cfg.n_slots, cfg.item_dim)
        self.num_proj = nn.Linear(cfg.item_num_dim, cfg.item_dim)
        self.query = nn.Parameter(torch.randn(cfg.item_queries, cfg.item_dim) * 0.02)
        self.k_proj = nn.Linear(cfg.item_dim, cfg.item_dim, bias=False)
        self.v_proj = nn.Linear(cfg.item_dim, cfg.item_dim, bias=False)
        self.out = nn.Linear(cfg.item_queries * cfg.item_dim, cfg.item_dim)
        self.norm = RMSNorm(cfg.item_dim)
        self.scale = 1.0 / math.sqrt(cfg.item_dim)

    def forward(self, ids, nums):
        # ids [B,T,S], nums [B,T,S,K]
        b, t, s = ids.shape
        ids = ids.clamp(0, self.vocab_size - 1)
        tok = self.item_emb(ids) + self.slot_emb.weight[:s][None, None] + self.num_proj(nums)
        tok = self.norm(tok)
        k, v = self.k_proj(tok), self.v_proj(tok)       # [B,T,S,D]
        q = self.query[None, None].expand(b, t, -1, -1)  # [B,T,Q,D]
        att = torch.einsum("btqd,btsd->btqs", q, k) * self.scale
        att = att.softmax(-1)
        pooled = torch.einsum("btqs,btsd->btqd", att, v)
        return self.out(pooled.flatten(-2))             # [B,T,item_dim]


class EventEncoder(nn.Module):
    def __init__(self, cfg: SeqConfig):
        super().__init__()
        self.vocab_size = cfg.event_vocab_size
        self.type_emb = nn.Embedding(cfg.event_vocab_size, cfg.event_dim)
        self.age_proj = nn.Linear(1, cfg.event_dim)
        self.out = nn.Linear(cfg.event_dim, cfg.event_dim)

    def forward(self, ids, ages):
        ids = ids.clamp(0, self.vocab_size - 1)
        present = (ids > 0).float().unsqueeze(-1)
        tok = self.type_emb(ids) + self.age_proj(ages.unsqueeze(-1))
        s = (tok * present).sum(-2)                     # [B,T,E_dim]
        return F.silu(self.out(s))


class PrevActionEmbed(nn.Module):
    """Previous tick's action per head (-1 = none). Each head has its own table of size glowy[h] + 1."""

    def __init__(self, glowy, dim: int):
        super().__init__()
        self.glowy = list(glowy)
        self.tables = nn.ModuleList([nn.Embedding(g + 1, dim) for g in self.glowy])
        self.out = nn.Linear(dim * len(self.glowy), dim)

    def forward(self, act):
        # act [B,T,H] long, -1 allowed
        parts = []
        for h, (g, tab) in enumerate(zip(self.glowy, self.tables)):
            a = act[..., h]
            idx = torch.where(a >= 0, a + 1, torch.zeros_like(a)).clamp(0, g)
            parts.append(tab(idx))
        return F.silu(self.out(torch.cat(parts, -1)))


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)      # gate
        self.w3 = nn.Linear(d, hidden, bias=False)      # up
        self.w2 = nn.Linear(hidden, d, bias=False)      # down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class QKVMLP(nn.Module):
    """Small bottleneck MLP used in place of a plain linear Q/K/V projection."""

    def __init__(self, d_in: int, hidden: int, d_out: int):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d_out, bias=False)

    def forward(self, x):
        return self.fc2(F.silu(self.fc1(x)))


@dataclass
class KVCache:
    """Incremental decoding state: per-layer (k, v) of the last window-1 positions + absolute position counter."""
    kv: list = None
    pos: int = 0

    def reset(self):
        self.kv, self.pos = None, 0


class SeqBlock(nn.Module):
    def __init__(self, cfg: SeqConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.n_heads, self.n_kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv
        self.n1 = RMSNorm(cfg.d_model)
        if cfg.qkv_mlp:
            hidden = max(64, int(round(cfg.d_model * cfg.qkv_mlp_ratio)))
            hidden = (hidden + 63) // 64 * 64
            self.q_proj = QKVMLP(cfg.d_model, hidden, self.n_heads * self.hd)
            self.k_proj = QKVMLP(cfg.d_model, hidden, self.n_kv * self.hd)
            self.v_proj = QKVMLP(cfg.d_model, hidden, self.n_kv * self.hd)
        else:
            self.q_proj = nn.Linear(cfg.d_model, self.n_heads * self.hd, bias=False)
            self.k_proj = nn.Linear(cfg.d_model, self.n_kv * self.hd, bias=False)
            self.v_proj = nn.Linear(cfg.d_model, self.n_kv * self.hd, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)
        self.sink = nn.Parameter(torch.zeros(self.n_heads)) if cfg.attn_sink else None
        self.n2 = RMSNorm(cfg.d_model)
        hidden = int(cfg.d_model * cfg.mlp_ratio)
        hidden = max(64, (hidden + 63) // 64 * 64)
        self.ffn = SwiGLU(cfg.d_model, hidden)
        self.vr_coef = nn.Parameter(torch.zeros(1)) if (cfg.value_residual and layer_idx > 0) else None
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

    def forward(self, x, cos, sin, mask=None, past_kv=None, v0=None, need_v0=False):
        """
        x: [B,T,D]; cos/sin: [B,1,T,hd/2]; mask: [B,1,T,Tk] bool (True = attend) or None;
        past_kv: (k,v) each [B,n_kv,P,hd] or None. Returns (out, present_kv, v0).
        """
        b, t, _ = x.shape
        h = self.n1(x)
        q = self.q_proj(h).view(b, t, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.n_kv, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_kv, self.hd).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if need_v0:
            v0 = v
        elif self.vr_coef is not None and v0 is not None:
            v = v + self.vr_coef * v0

        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)

        # keep only what the next incremental step can see: last window-1 positions
        keep = self.cfg.window - 1
        present_kv = (k[:, :, -keep:], v[:, :, -keep:]) if keep > 0 else (k[:, :, :0], v[:, :, :0])

        k_rep = k.repeat_interleave(self.n_rep, dim=1)
        v_rep = v.repeat_interleave(self.n_rep, dim=1)
        logits = torch.matmul(q, k_rep.transpose(-2, -1)) / math.sqrt(self.hd)   # [B,H,T,Tk]

        if self.sink is not None:
            sink = self.sink.view(1, self.n_heads, 1, 1).expand(b, -1, t, 1)
            logits = torch.cat([logits, sink], dim=-1)
            if mask is not None:
                ones = torch.ones(b, 1, t, 1, dtype=torch.bool, device=x.device)
                mask = torch.cat([mask, ones], dim=-1)
        if mask is not None:
            logits = logits.masked_fill(~mask, float("-inf"))
        probs = logits.softmax(-1)
        if self.sink is not None:
            probs = probs[..., :-1]
        out = torch.matmul(probs, v_rep)                                         # [B,H,T,hd]
        out = out.transpose(1, 2).reshape(b, t, self.n_heads * self.hd)
        out = self.drop(self.o_proj(out))
        x = x + out
        x = x + self.drop(self.ffn(self.n2(x)))
        return x, present_kv, v0


# ----------------------------------------------------------------------------- masks

def build_causal_mask(t: int, window: int, seg=None, valid=None, device=None) -> torch.Tensor:
    """Sliding-window causal mask.

    Returns bool [B or 1, 1, T, T]: query i may attend to key j iff j <= i, i - j < window,
    same segment (if seg given) and key j is valid (if valid given).
    """
    i = torch.arange(t, device=device)[:, None]
    j = torch.arange(t, device=device)[None, :]
    m = ((j <= i) & (i - j < window))[None, None]          # [1,1,T,T]
    if seg is not None:
        seg = torch.as_tensor(seg, device=device)
        m = m & (seg[:, None, :, None] == seg[:, None, None, :])
    if valid is not None:
        v = torch.as_tensor(valid, device=device).bool()
        m = m & v[:, None, None, :]
    return m


# ----------------------------------------------------------------------------- model

class SeqPolicyNet(nn.Module):
    def __init__(self, cfg: SeqConfig):
        super().__init__()
        self.cfg = cfg
        self.state_norm = RunningNorm(cfg.state_dim)
        if cfg.state_hidden > 0:
            self.state_proj = nn.Sequential(nn.Linear(cfg.state_dim, cfg.state_hidden), nn.SiLU(),
                                            nn.Linear(cfg.state_hidden, cfg.d_model))
        else:
            self.state_proj = nn.Linear(cfg.state_dim, cfg.d_model)
        self.item_enc = ItemSetEncoder(cfg)
        self.event_enc = EventEncoder(cfg)
        self.act_emb = PrevActionEmbed(cfg.glowy, cfg.action_emb_dim)
        self.tick_proj = nn.Linear(2, cfg.d_model) if cfg.use_tick else None
        fuse_in = cfg.d_model + cfg.item_dim + cfg.event_dim + cfg.action_emb_dim + (cfg.d_model if cfg.use_tick else 0)
        self.fuse = nn.Linear(fuse_in, cfg.d_model)
        self.fuse_norm = RMSNorm(cfg.d_model)
        self.blocks = nn.ModuleList([SeqBlock(cfg, i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        # factorised inv_move head: 37 source logits (0 = none, 1..36 = src slot) + 9 destination logits.
        # The combined 325-way logit vector is none_logit for class 0 and src[s] + dst[d] for class 1+s*9+d,
        # i.e. the exact product distribution P(none), (1-P(none)) * softmax(src)[s] * softmax(dst)[d].
        self.factor_inv_move = bool(cfg.factor_inv_move)
        self._base_logits = sum(cfg.glowy[:-1])
        policy_out = self._base_logits + 37 + 9 if self.factor_inv_move else cfg.n_logits
        self.policy = nn.Linear(cfg.d_model, policy_out)
        self.value = nn.Linear(cfg.d_model, 1)
        self.aux = nn.Linear(cfg.d_model, cfg.aux_out) if cfg.aux_out else None
        self.delay_emb = nn.Embedding(cfg.n_delay, cfg.d_model) if cfg.use_latency else None
        self._rope = {}

        # residual output projections scaled by 1/sqrt(2N)
        scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)
        with torch.no_grad():
            for blk in self.blocks:
                blk.o_proj.weight.mul_(scale)
                blk.ffn.w2.weight.mul_(scale)
            nn.init.orthogonal_(self.policy.weight, 0.01)
            nn.init.zeros_(self.policy.bias)

    # ---- rope table (lazily grown, not part of the state dict) ----
    def _rope_cos_sin(self, pos, dtype):
        # pos: [B,T] long
        max_pos = int(pos.max().item()) + 1 if pos.numel() else 1
        key = (self.cfg.head_dim, self.cfg.rope_theta, pos.device.type, str(pos.device))
        if key not in self._rope or self._rope[key][0].shape[0] < max_pos:
            size = max(64, max_pos + 64)
            cos, sin = rope_freqs(size, self.cfg.head_dim, self.cfg.rope_theta, pos.device, torch.float32)
            self._rope[key] = (cos, sin)
        cos, sin = self._rope[key]
        cos = cos[pos].to(dtype)[:, None, :, :]          # [B,1,T,hd/2]
        sin = sin[pos].to(dtype)[:, None, :, :]
        return cos, sin

    # ---- main forward ----
    def forward(self, state, item_ids, item_nums, prev_action, event_ids=None, event_ages=None,
                seg=None, valid=None, attn_mask=None, past_kv=None, pos=None, use_cache=False, tick=None,
                delay=None, return_aux=False):
        """
        state: [B,T,F]; item_ids: [B,T,S]; item_nums: [B,T,S,K]; prev_action: [B,T,H] (-1 = none)
        event_ids/event_ages: [B,T,E] optional; seg/valid: [B,T] optional; pos: [B,T] long optional
        tick: [B,T] match-tick (0 at duel start) optional when cfg.use_tick; past_kv: per-layer (k,v) or None.
        Returns (logits [B,T,P], value [B,T]) or (..., present_kv list) if use_cache.
        """
        b, t, _ = state.shape
        if event_ids is None:
            event_ids = torch.zeros(b, t, self.cfg.max_events, dtype=torch.long, device=state.device)
        if event_ages is None:
            event_ages = torch.zeros(b, t, self.cfg.max_events, dtype=state.dtype, device=state.device)
        if pos is None:
            pos = torch.arange(t, device=state.device).expand(b, t)
        cos, sin = self._rope_cos_sin(pos, state.dtype)

        if attn_mask is None and (past_kv is None) and (t > 1 or seg is not None or valid is not None):
            attn_mask = build_causal_mask(t, self.cfg.window, seg=seg, valid=valid, device=state.device)

        s = self.state_proj(self.state_norm(state))
        it = self.item_enc(item_ids, item_nums)
        ev = self.event_enc(event_ids, event_ages)
        pa = self.act_emb(prev_action)
        parts = [s, it, ev, pa]
        if self.tick_proj is not None:
            if tick is None:
                tick = torch.zeros(b, t, dtype=state.dtype, device=state.device)
            tk = tick.to(dtype=state.dtype).clamp(min=0.0)
            tf = torch.stack([tk / 1200.0, torch.log1p(tk) / math.log1p(1200.0)], dim=-1)
            parts.append(self.tick_proj(tf))
        x = self.fuse_norm(self.fuse(torch.cat(parts, dim=-1)))
        if self.delay_emb is not None:
            if delay is None:
                d_idx = torch.zeros(b, t, dtype=torch.long, device=state.device)
            else:
                d_idx = delay.to(dtype=torch.long).clamp(0, self.cfg.n_delay - 1)
            x = x + self.delay_emb(d_idx)

        present = [] if use_cache else None
        v0 = None
        for i, blk in enumerate(self.blocks):
            pkv = past_kv[i] if past_kv is not None else None
            x, kv, v0 = blk(x, cos, sin, mask=attn_mask, past_kv=pkv, v0=v0, need_v0=(i == 0))
            if use_cache:
                present.append(kv)

        x = self.final_norm(x)
        logits = self.policy(x)
        if self.factor_inv_move:
            base = logits[..., :self._base_logits]
            head = logits[..., self._base_logits:]
            src, dst = head[..., :37], head[..., 37:]
            none = src[..., 0:1]
            comb = (src[..., 1:].unsqueeze(-1) + dst.unsqueeze(-2)).flatten(-2)   # [..., 36*9]
            logits = torch.cat([base, none, comb], dim=-1)
        value = self.value(x).squeeze(-1)
        aux = torch.tanh(self.aux(x)) if (return_aux and self.aux is not None) else None
        if use_cache:
            return logits, value, present
        if return_aux:
            return logits, value, aux
        return logits, value

    # ---- incremental decoding helper ----
    def step(self, state, item_ids, item_nums, prev_action, event_ids=None, event_ages=None, cache: KVCache = None,
             tick=None, delay=None):
        """One tick with KV cache. Tensors are [B,1,...]. Updates cache.pos and cache.kv; returns (logits [B,P], value [B])."""
        if cache is None:
            cache = KVCache()
        b = state.shape[0]
        pos = torch.full((b, 1), cache.pos, dtype=torch.long, device=state.device)
        logits, value, present = self.forward(
            state, item_ids, item_nums, prev_action, event_ids, event_ages,
            past_kv=cache.kv, pos=pos, use_cache=True, tick=tick, delay=delay)
        cache.kv = present
        cache.pos += 1
        return logits[:, -1], value[:, -1]

    # ---- policy utilities (same conventions as the old Siec) ----
    def split_heads(self, logits):
        return torch.split(logits, list(self.cfg.glowy), dim=-1)

    @torch.no_grad()
    def sample(self, logits, temperature=1.0, greedy=False):
        """logits [..., P] -> action indices [..., H]."""
        parts = []
        for l in self.split_heads(logits):
            if greedy:
                parts.append(l.argmax(-1))
            else:
                p = (l.float() / max(temperature, 1e-6)).softmax(-1)
                parts.append(torch.multinomial(p.reshape(-1, p.shape[-1]), 1).reshape(p.shape[:-1]))
        return torch.stack(parts, -1)

    def log_prob_entropy(self, logits, actions, per_head=False):
        """logits [..., P], actions [..., H] -> (logp [...], entropy [...]) summed over heads."""
        logp = 0.0
        ent = []
        for h, l in enumerate(self.split_heads(logits)):
            lp = F.log_softmax(l.float(), -1)
            a = actions[..., h].long()
            logp = logp + lp.gather(-1, a.unsqueeze(-1)).squeeze(-1)
            ent.append(-(lp.exp() * lp).sum(-1))
        ent = torch.stack(ent, -1)
        return (logp, ent) if per_head else (logp, ent.sum(-1))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def checkpoint(self, extra=None):
        d = {"format": "seq-v2", "config": self.cfg.to_dict(), "state_dict": self.state_dict()}
        if extra:
            d.update(extra)
        return d

    @classmethod
    def from_checkpoint(cls, path, map_location="cpu"):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        net = cls(SeqConfig.from_dict(ck["config"]))
        net.load_state_dict(ck["state_dict"])
        return net, ck
