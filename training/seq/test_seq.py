"""Correctness / smoke tests for the sequence model.

Run from training/:  python -m seq.test_seq
"""
import sys
import time

import numpy as np
import torch

from .config import preset, SeqConfig, N_HEADS
from .model import SeqPolicyNet, KVCache, build_causal_mask
from .vocab import (ItemVocab, N_SLOTS, ITEM_NUM_DIM, EMPTY, UNKNOWN, MODES,
                    encode_inv_move, decode_inv_move, INV_MOVE_CHOICES, SLOT_MAIN, SLOT_OFFHAND)
from .features import (STATE_DIM, state_from_raw, items_from_raw, pack_inventory, synthetic_match, prev_actions)
from .sampler import iter_chunks, collate_chunks, episodes_of, concat_matches


def _small_cfg(**kw):
    base = dict(state_dim=STATE_DIM, window=16, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
                item_dim=32, item_queries=2, action_emb_dim=8, event_dim=16, item_vocab_size=128)
    base.update(kw)
    return SeqConfig(**base)


def _rand_inputs(b=2, t=12, cfg=None, seed=0):
    cfg = cfg or _small_cfg()
    g = torch.Generator().manual_seed(seed)
    state = torch.randn(b, t, cfg.state_dim, generator=g)
    item_ids = torch.randint(0, 20, (b, t, cfg.n_slots), generator=g)
    item_nums = torch.rand(b, t, cfg.n_slots, cfg.item_num_dim, generator=g)
    prev_action = torch.randint(-1, 3, (b, t, N_HEADS), generator=g)
    ev_ids = torch.zeros(b, t, cfg.max_events, dtype=torch.long)
    ev_ages = torch.zeros(b, t, cfg.max_events)
    return state, item_ids, item_nums, prev_action, ev_ids, ev_ages


def test_presets():
    counts = {}
    for name in ("S", "M", "L"):
        cfg = preset(name)
        net = SeqPolicyNet(cfg)
        counts[name] = net.n_params()
        assert 2_000_000 < counts[name] < 30_000_000, (name, counts[name])
        assert cfg.window == 200, (name, cfg.window)       # 10 s context at 20 Hz
        assert cfg.use_tick and net.tick_proj is not None
    # attention heads increased again (S 16, M 16, L 32) and Q/K/V are small MLPs
    assert preset("S").n_heads == 16 and preset("M").n_heads == 16 and preset("L").n_heads == 32
    assert preset("S").qkv_mlp and preset("M").qkv_mlp and preset("L").qkv_mlp
    # M4 (v16): wider/deeper trunk + richer item pooling + 2-layer state encoder
    m4 = preset("M4")
    assert m4.d_model == 512 and m4.n_layers == 8 and m4.head_dim == 32 and m4.state_hidden == 768
    n_m4 = SeqPolicyNet(m4).n_params()
    assert 20_000_000 < n_m4 < 30_000_000, n_m4
    counts["M4"] = n_m4
    print("presets params:", {k: f"{v:,}" for k, v in counts.items()})


def test_forward_shapes():
    cfg = _small_cfg()
    net = SeqPolicyNet(cfg).eval()
    state, iid, inum, prev, ev, age = _rand_inputs(cfg=cfg)
    seg = torch.zeros(2, 12, dtype=torch.long)
    seg[:, 6:] = 1
    valid = torch.ones(2, 12, dtype=torch.bool)
    tick = torch.arange(12, dtype=torch.float32).expand(2, 12)
    logits, value = net(state, iid, inum, prev, ev, age, seg=seg, valid=valid, tick=tick)
    assert logits.shape == (2, 12, cfg.n_logits), logits.shape
    # match tick is really an input: changing it changes the output
    logits2, _ = net(state, iid, inum, prev, ev, age, seg=seg, valid=valid, tick=tick + 50)
    assert (logits - logits2).abs().max().item() > 1e-5
    assert value.shape == (2, 12), value.shape
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()
    # sampling + log-prob/entropy
    acts = net.sample(logits)
    assert acts.shape == (2, 12, N_HEADS)
    logp, ent = net.log_prob_entropy(logits, acts)
    assert logp.shape == (2, 12) and ent.shape == (2, 12) and torch.isfinite(logp).all()
    print("forward shapes OK", tuple(logits.shape), tuple(value.shape))


def test_causality_and_window():
    cfg = _small_cfg(window=6)
    torch.manual_seed(0)
    net = SeqPolicyNet(cfg).eval()
    state, iid, inum, prev, ev, age = _rand_inputs(b=1, t=14, cfg=cfg)
    with torch.no_grad():
        base, _ = net(state, iid, inum, prev, ev, age)
        # change the future (t >= 8) -> outputs at t < 8 must be identical
        s2, i2, n2, p2, e2, a2 = [x.clone() for x in (state, iid, inum, prev, ev, age)]
        s2[:, 8:] += 5.0
        i2[:, 8:] = 3
        out2, _ = net(s2, i2, n2, p2, e2, a2)
        diff = (base[:, :8] - out2[:, :8]).abs().max().item()
        assert diff < 1e-5, f"future leaked into past: {diff}"
        # per-layer sliding window: with ONE layer, a token at distance >= W cannot affect a query.
        # (stacked layers propagate information further, so test the window on a 1-layer copy)
        net1 = SeqPolicyNet(_small_cfg(window=6, n_layers=1)).eval()
        net1.load_state_dict({k: v for k, v in net.state_dict().items() if k.startswith(("state_norm", "state_proj", "item_enc", "event_enc", "act_emb", "fuse", "final_norm", "policy", "value")) or k.startswith("blocks.0.")}, strict=False)
        with torch.no_grad():
            b1, _ = net1(state, iid, inum, prev, ev, age)
            s3 = state.clone()
            s3[:, 0] += 5.0
            o1, _ = net1(s3, iid, inum, prev, ev, age)
            d7 = (b1[:, 7] - o1[:, 7]).abs().max().item()
            assert d7 < 1e-5, f"window leaked: {d7}"
            d5 = (b1[:, 5] - o1[:, 5]).abs().max().item()
            assert d5 > 1e-4, "window seems too small / token ignored"
        # segment boundary: seg 0 for t<7, seg 1 for t>=7 -> changing t=0 must not affect t=7
        seg = torch.zeros(1, 14, dtype=torch.long)
        seg[:, 7:] = 1
        b_seg, _ = net(state, iid, inum, prev, ev, age, seg=seg)
        o_seg, _ = net(s3, iid, inum, prev, ev, age, seg=seg)
        dseg = (b_seg[:, 7:] - o_seg[:, 7:]).abs().max().item()
        assert dseg < 1e-5, f"cross-segment leak: {dseg}"
    print(f"causality / window / segment OK (future {diff:.1e}, window {d7:.1e}, seg {dseg:.1e})")


def test_kv_cache_equivalence():
    cfg = _small_cfg(window=8)
    torch.manual_seed(1)
    net = SeqPolicyNet(cfg).eval()
    t = 25
    state, iid, inum, prev, ev, age = _rand_inputs(b=1, t=t, cfg=cfg)
    with torch.no_grad():
        full_logits, full_value = net(state, iid, inum, prev, ev, age)
        cache = KVCache()
        outs_l, outs_v = [], []
        for k in range(t):
            lg, v = net.step(state[:, k:k + 1], iid[:, k:k + 1], inum[:, k:k + 1], prev[:, k:k + 1],
                             ev[:, k:k + 1], age[:, k:k + 1], cache=cache)
            outs_l.append(lg)
            outs_v.append(v)
        inc_l = torch.stack(outs_l, 1)
        inc_v = torch.stack(outs_v, 1)
    dl = (full_logits - inc_l).abs().max().item()
    dv = (full_value - inc_v).abs().max().item()
    assert dl < 2e-4 and dv < 2e-4, (dl, dv)
    assert cache.kv[0][0].shape[2] == cfg.window - 1, cache.kv[0][0].shape
    print(f"KV cache equivalence OK (logits {dl:.2e}, value {dv:.2e}, cache {tuple(cache.kv[0][0].shape)})")


def test_masking_padding():
    m = build_causal_mask(5, 3, seg=torch.tensor([[0, 0, 1, 1, 1]]), valid=torch.tensor([[1, 1, 1, 1, 0]]))
    m = m[0, 0]
    assert m[0].tolist() == [True, False, False, False, False]
    assert m[2].tolist() == [False, False, True, False, False]     # new segment
    assert m[3].tolist() == [False, False, True, True, False]
    assert m[4].tolist() == [False, False, True, True, False]      # window 3: can see 2,3; key 4 invalid
    print("mask semantics OK")


def test_item_vocab_flexible():
    cfg = _small_cfg()
    net = SeqPolicyNet(cfg).eval()
    v = ItemVocab()
    n0 = len(v)
    v.extend(["test_uhc_item", "enchanted_golden_apple"])
    assert len(v) == n0 + 1 and v.id("test_uhc_item") > 1 and v.id("nope_unknown") == UNKNOWN
    state, iid, inum, prev, ev, age = _rand_inputs(b=1, t=4, cfg=cfg)
    iid[..., 0] = v.id("test_uhc_item")
    iid[..., 1] = 10_000                                        # out-of-range -> clamped, no crash
    with torch.no_grad():
        logits, _ = net(state, iid, inum, prev, ev, age)
    assert torch.isfinite(logits).all()
    print(f"item vocab OK ({n0} default items, ids grow without changing shape)")


def test_raw_adapter():
    import bridge as B
    import features as old
    rng = np.random.default_rng(0)
    n = 7
    def mk():
        o = np.zeros((n, B.RAW), np.float32)
        o[:, B.X], o[:, B.Y], o[:, B.Z] = rng.normal(0, 3, n), rng.normal(0, 1, n), rng.normal(0, 3, n)
        o[:, B.VX:B.VZ + 1] = rng.normal(0, 0.2, (n, 3))
        o[:, B.YAW] = rng.uniform(-180, 180, n)
        o[:, B.PITCH] = rng.uniform(-90, 90, n)
        o[:, B.HP] = rng.uniform(1, 20, n)
        o[:, B.JEDZENIE] = rng.uniform(0, 20, n)
        o[:, B.NASYCENIE] = rng.uniform(0, 5, n)
        o[:, B.PASEK] = rng.uniform(0, 1, n)
        o[:, B.HURT] = rng.uniform(0, 10, n)
        o[:, B.NIETYK] = rng.uniform(0, 20, n)
        o[:, B.ZIEMIA] = rng.integers(0, 2, n)
        o[:, B.SPRINT] = rng.integers(0, 2, n)
        o[:, B.CELUJE] = rng.integers(0, 2, n)
        o[:, B.KUCA] = rng.integers(0, 2, n)
        o[:, B.BRON] = rng.integers(0, 3, n)
        o[:, B.ZBROJA] = rng.choice([0, 20], n)
        o[:, B.SLOT] = rng.integers(0, 9, n)
        o[:, B.TRZYMA] = rng.integers(0, 13, n)
        o[:, B.UZYWA] = rng.integers(0, 2, n)
        o[:, B.UZYCIE] = rng.integers(0, 40, n)
        o[:, B.BLOKUJE] = rng.integers(0, 2, n)
        o[:, B.TARCZA_CD] = rng.uniform(0, 1, n)
        o[:, B.STRZALY] = rng.integers(0, 17, n)
        o[:, B.JABLKA] = rng.integers(0, 3, n)
        o[:, B.STEKI] = rng.integers(0, 9, n)
        o[:, B.BLOKI] = rng.integers(0, 33, n)
        o[:, B.ZESTAW] = 255
        o[:, B.HAK] = rng.integers(0, 3, n)
        o[:, B.STRZALA_JEST] = rng.integers(0, 2, n)
        o[:, B.WIADRO] = rng.integers(0, 3, n)
        o[:, B.LECZENIE] = rng.integers(0, 4, n)
        o[:, B.MIKSTURA] = rng.integers(0, 11, n)
        o[:, B.MIKSTURA_ILE] = rng.integers(0, 3, n)
        o[:, B.VOKSELE:B.VOKSELE + 75] = rng.integers(0, 2, (n, 75))
        o[:, B.MAPA_H:B.MAPA_H + B.N_MAPA] = rng.integers(-6, 4, (n, 49))
        o[:, B.MAPA_L:B.MAPA_L + B.N_MAPA] = rng.integers(0, 2, (n, 49))
        o[:, B.WIDZI:B.WIDZI + 4] = rng.integers(0, 2, (n, 4))
        return o
    obs, on = mk(), mk()
    t_ep = rng.integers(0, 1200, n).astype(np.float32)
    bilans = rng.normal(0, 5, n).astype(np.float32)
    prawy = rng.integers(0, 2, n).astype(np.float32)
    lag = rng.normal(0, 0.3, (n, 18)).astype(np.float32)
    st = state_from_raw(obs, on, t_ep=t_ep, bilans=bilans, prawy=prawy, lag=lag)
    assert st.shape == (n, STATE_DIM) and np.isfinite(st).all(), (st.shape, np.isfinite(st).all())
    # first 41 columns must equal the old cechy_ticku
    old_tick = old.cechy_ticku(obs, t_ep, on, celuje=obs[:, B.CELUJE], hp_on=on[:, B.HP])
    d = np.abs(st[:, :41] - old_tick).max()
    assert d < 1e-4, d
    v = ItemVocab()
    ids, nums = items_from_raw(obs, on, v)
    assert ids.shape == (n, N_SLOTS) and nums.shape == (n, N_SLOTS, ITEM_NUM_DIM)
    assert ids.max() < len(v) and np.isfinite(nums).all()
    print(f"RAW adapter OK (state {st.shape}, old tick max diff {d:.1e}, item ids {ids.shape})")


def test_sampler_and_collate():
    data = synthetic_match(length=300, seed=3, n_episodes=3, state_dim=STATE_DIM, vocab_size=128)
    eps = episodes_of(data["seg"])
    assert len(eps) == 3
    chunks = iter_chunks(data, chunk=64, window=16, stride=6, rng=np.random.default_rng(0))
    assert len(chunks) > 10
    for c in chunks:
        assert 0 <= c["sup_hi"] - c["sup_lo"] <= 64
        assert c["sup_lo"] - c["lo"] <= 15
        assert c["lo"] >= 0 and c["hi"] <= len(data["seg"])
        # context and supervised part must stay in the same episode
        assert len(set(data["seg"][c["lo"]:c["hi"]].tolist())) == 1
    batch = collate_chunks(data, chunks[:8])
    assert "tick" in batch and batch["tick"].shape[0] == 8
    # tick restarts at each episode start
    eps_ticks = data["tick"]
    for st_, en_ in eps:
        assert int(eps_ticks[st_]) == 0 and int(eps_ticks[en_ - 1]) == en_ - st_ - 1
    assert batch["state"].shape[0] == 8 and batch["state"].shape[2] == STATE_DIM
    assert batch["item_ids"].shape[2] == N_SLOTS
    assert batch["actions"].shape[2] == N_HEADS
    # loss mask only covers supervised positions (<= chunk) and excludes padding
    assert batch["loss_mask"].sum(1).max().item() <= 64
    assert not (batch["loss_mask"] & ~batch["valid"]).any()
    # all-supervised batch runs through a model
    cfg = _small_cfg(window=16)
    net = SeqPolicyNet(cfg).eval()
    with torch.no_grad():
        logits, value = net(batch["state"], batch["item_ids"], batch["item_nums"], batch["prev_action"],
                            batch["event_ids"], batch["event_ages"], seg=batch["seg"], valid=batch["valid"],
                            tick=batch["tick"])
    assert torch.isfinite(logits).all()
    print(f"sampler/collate OK ({len(chunks)} chunks, batch T={batch['state'].shape[1]}, "
          f"loss positions {int(batch['loss_mask'].sum())})")


def test_prev_action_no_leak():
    data = synthetic_match(length=100, seed=1, n_episodes=2, state_dim=STATE_DIM)
    prev = prev_actions(data["actions"], data["seg"])
    assert prev[0, 0] == -1
    assert (prev[1:] == data["actions"][:-1]).all() or (data["seg"][1:] != data["seg"][:-1]).any()
    starts = np.flatnonzero(np.r_[True, data["seg"][1:] != data["seg"][:-1]])
    assert (prev[starts] == -1).all()
    print("prev_action alignment OK")


def test_inv_move_head():
    assert INV_MOVE_CHOICES == 325
    for src, dst in ((0, 8), (9, 0), (35, 4), (26, 2)):
        code = encode_inv_move(src, dst)
        assert decode_inv_move(code) == (src, dst)
    assert decode_inv_move(0) is None
    cfg = _small_cfg()
    net = SeqPolicyNet(cfg).eval()
    state, iid, inum, prev, ev, age = _rand_inputs(b=1, t=3, cfg=cfg)
    with torch.no_grad():
        logits, _ = net(state, iid, inum, prev, ev, age)
    parts = net.split_heads(logits)
    assert len(parts) == N_HEADS == 10 and parts[-1].shape[-1] == INV_MOVE_CHOICES
    acts = net.sample(logits)
    assert 0 <= int(acts[..., -1].max()) < INV_MOVE_CHOICES
    print(f"inv_move head OK ({N_HEADS} heads, last head {INV_MOVE_CHOICES} choices)")


def test_full_inventory_buhc():
    """Screenshot-like BUHC inventory: items stored in main inventory + hotbar; fetch via inv_move."""
    v = ItemVocab()
    n = 2
    inv = np.zeros((n, 36), np.int32)
    cnt = np.zeros((n, 36), np.float32)
    # main inventory rows (slots 9..35): planks x64 x2, water buckets x3, lava bucket, pickaxe, cobblestone x64
    main = [("oak_planks", 64), ("oak_planks", 64), (None, 0), ("water_bucket", 1), ("water_bucket", 1),
            ("water_bucket", 1), (None, 0), (None, 0), (None, 0),
            (None, 0), (None, 0), (None, 0), ("lava_bucket", 1), (None, 0), (None, 0), (None, 0),
            (None, 0), (None, 0), (None, 0), ("diamond_pickaxe", 1), (None, 0), (None, 0), (None, 0),
            (None, 0), (None, 0), (None, 0), ("cobblestone", 64)]
    for i, (name, c) in enumerate(main):
        if name:
            inv[:, 9 + i] = v.id(name)
            cnt[:, 9 + i] = c
    hotbar = [("diamond_axe", 1), ("diamond_sword", 1), ("bow", 1), ("crossbow", 1), ("water_bucket", 1),
              ("lava_bucket", 1), ("golden_apple", 3), ("cobweb", 3), ("cobblestone", 64)]
    for i, (name, c) in enumerate(hotbar):
        inv[:, i] = v.id(name)
        cnt[:, i] = c
    ids, nums = pack_inventory(inv, cnt, selected_slot=1, offhand_id=v.id("shield"))
    assert ids.shape == (n, N_SLOTS) and ids.shape[1] == 43
    assert ids[0, 0] == v.id("diamond_axe") and ids[0, 9] == v.id("oak_planks") and ids[0, SLOT_MAIN[19]] == v.id("diamond_pickaxe")
    assert abs(nums[0, 9, 0] - np.log1p(64) / 6) < 1e-5 and nums[0, 1, 1] == 1.0 and nums[0, 0, 1] == 0.0
    assert ids[0, SLOT_OFFHAND] == v.id("shield")
    cfg = _small_cfg()
    net = SeqPolicyNet(cfg).eval()
    state, _, _, prev, ev, age = _rand_inputs(b=1, t=3, cfg=cfg)
    with torch.no_grad():
        iid3 = torch.from_numpy(np.repeat(ids[:1], 3, axis=0)[None].astype(np.int64))
        inum3 = torch.from_numpy(np.repeat(nums[:1], 3, axis=0)[None].astype(np.float32))
        logits, _ = net(state, iid3, inum3, prev, ev, age)
    assert torch.isfinite(logits).all()
    # fetch main slot 9 (planks) to hotbar 0 = encode_inv_move(9, 0)
    assert decode_inv_move(encode_inv_move(9, 0)) == (9, 0)
    print(f"full 43-slot BUHC inventory OK (main slot 9 planks count 64, pickaxe at {SLOT_MAIN[19]}, inv_move(9->0))")


def test_synthetic_modes_and_balance():
    data = synthetic_match(length=1200, seed=5, n_episodes=6, state_dim=STATE_DIM, vocab_size=128)
    assert "mode" in data and set(data["mode"].tolist()) == set(range(len(MODES)))
    chunks = iter_chunks(data, chunk=64, window=16, stride=6, rng=np.random.default_rng(0))
    assert {c["mode"] for c in chunks} == set(range(len(MODES)))
    from .train_bc import pick_batch_chunks
    picked = pick_batch_chunks(chunks, 9, np.random.default_rng(0), balance_modes=True)
    counts = {m: sum(c["mode"] == m for c in picked) for m in range(len(MODES))}
    assert counts == {0: 3, 1: 3, 2: 3}, counts
    print(f"mode metadata / balanced batch OK ({counts})")


def test_qkv_mlp():
    # Q/K/V as small MLPs must work in both full-chunk training and incremental KV-cache decoding.
    cfg = _small_cfg(qkv_mlp=True)
    net = SeqPolicyNet(cfg).eval()
    state, iid, inum, prev, ev, age = _rand_inputs(cfg=cfg)
    seg = torch.zeros(1, 12, dtype=torch.long)
    valid = torch.ones(1, 12, dtype=torch.bool)
    tick = torch.arange(12, dtype=torch.float32).expand(1, 12)
    logits, _ = net(state[:1], iid[:1], inum[:1], prev[:1], ev[:1], age[:1], seg=seg, valid=valid, tick=tick)
    assert torch.isfinite(logits).all()
    cache = KVCache()
    for i in range(12):
        sl = slice(i, i + 1)
        l, v = net.step(state[:1, sl], iid[:1, sl], inum[:1, sl], prev[:1, sl], ev[:1, sl], age[:1, sl],
                        cache=cache, tick=tick[:, sl])
        assert torch.isfinite(l).all() and torch.isfinite(v).all()
    # old checkpoints without qkv_mlp in their config still load the plain linear projections
    old = cfg.to_dict()
    old.pop("qkv_mlp")
    assert SeqConfig.from_dict(old).qkv_mlp is False
    print("qkv MLP OK")



def test_latency_conditioning_and_factored_inv_move():
    # factorised inv_move head: combined 325-way distribution must be the product of src x dst (rank-1)
    cfg = _small_cfg(factor_inv_move=True, use_latency=True, n_delay=3, aux_out=2)
    torch.manual_seed(5)
    net = SeqPolicyNet(cfg).eval()
    state, iid, inum, prev, ev, age = _rand_inputs(b=1, t=6, cfg=cfg)
    delay = torch.tensor([[0, 1, 2, 0, 1, 2]])
    with torch.no_grad():
        logits, value, aux = net(state, iid, inum, prev, ev, age, delay=delay, return_aux=True)
        logits0, _ = net(state, iid, inum, prev, ev, age, delay=torch.zeros_like(delay))
    assert logits.shape[-1] == cfg.n_logits and aux.shape == (1, 6, 2)
    assert torch.isfinite(logits).all() and (aux.abs() <= 1).all()
    assert not torch.allclose(logits, logits0), "delay input had no effect"
    parts = net.split_heads(logits)
    assert len(parts) == N_HEADS and parts[-1].shape[-1] == 325
    probs = torch.softmax(parts[-1][0, -1].float(), -1)[1:].reshape(36, 9)
    assert torch.allclose(probs[0, 0] * probs[1, 1], probs[0, 1] * probs[1, 0], atol=1e-5)
    # incremental decoding with delay matches the full forward
    cache = KVCache()
    outs = []
    for i in range(6):
        sl = slice(i, i + 1)
        l, _ = net.step(state[:, sl], iid[:, sl], inum[:, sl], prev[:, sl], ev[:, sl], age[:, sl],
                        cache=cache, delay=delay[:, sl])
        outs.append(l)
    assert (torch.cat(outs, 0) - logits[0]).abs().max().item() < 2e-4
    print("latency conditioning + factored inv_move OK")


def test_delayed_labels_and_aux_loss():
    from .train_bc import bc_loss
    data = synthetic_match(length=120, seed=7, n_episodes=2, state_dim=STATE_DIM, vocab_size=64)
    data["aux"] = np.random.default_rng(0).uniform(-1, 1, (len(data["seg"]), 2)).astype(np.float32)
    eps = episodes_of(data["seg"])
    s0, e0 = eps[0]
    chunks = [dict(lo=s0, hi=e0, sup_lo=s0, sup_hi=e0, mode=0, delay=0),
              dict(lo=s0, hi=e0, sup_lo=s0, sup_hi=e0, mode=0, delay=2)]
    b0 = collate_chunks(data, [chunks[0]])
    b2 = collate_chunks(data, [chunks[1]])
    L = int(b0["loss_mask"].sum())
    # delay 2: label at position i is the standard label at i+2; the last 2 positions are invalid (-1)
    assert (b2["actions"][0, :L - 2, 0] == b0["actions"][0, 2:L, 0]).all()
    assert (b2["actions"][0, L - 2:L, :] == -1).all()
    assert (b2["prev_action"][0, 1:L - 2] == b2["actions"][0, 0:L - 3]).all()
    assert int(b2["delay"][0, 0]) == 2 and int(b0["delay"][0, 0]) == 0
    cfg = _small_cfg(use_latency=True, n_delay=3, aux_out=2)
    net = SeqPolicyNet(cfg)
    loss, stats = bc_loss(net, b2, class_weights=None, label_smoothing=0.05, aux_weight=0.2)
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    print("delayed labels + aux loss OK")

def main():
    t0 = time.time()
    tests = [test_presets, test_forward_shapes, test_causality_and_window, test_kv_cache_equivalence,
             test_masking_padding, test_item_vocab_flexible, test_raw_adapter, test_sampler_and_collate,
             test_prev_action_no_leak, test_inv_move_head, test_full_inventory_buhc, test_synthetic_modes_and_balance,
             test_qkv_mlp, test_latency_conditioning_and_factored_inv_move, test_delayed_labels_and_aux_loss]
    for t in tests:
        t()
    print(f"all {len(tests)} tests passed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
