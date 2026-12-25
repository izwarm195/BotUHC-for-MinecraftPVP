"""Chunk causal sampling with stride 4..8 for the sequence model.

Each training chunk = (window-1) context ticks + `chunk` supervised ticks, sampled inside one episode (segment)
with a given stride and a random phase per epoch.  Padding is masked out of both attention and the loss.
"""
import numpy as np
import torch

from .features import prev_actions


def episodes_of(seg):
    """Contiguous runs of equal seg ids -> list of (start, end) half-open index ranges."""
    seg = np.asarray(seg)
    if len(seg) == 0:
        return []
    change = np.ones(len(seg), bool)
    change[1:] = seg[1:] != seg[:-1]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], len(seg)]
    return list(zip(starts.tolist(), ends.tolist()))


_SHIFT_CACHE = {}


def shifted_labels(data, d):
    """Labels / prev-actions / aux targets shifted by `d` extra ticks of action latency.

    Standard alignment (d=0) supervises state[t] with actions[t+1] (the label stored at index t).
    With d extra ticks of pipeline latency the action chosen from state[t] is applied at tick t+1+d, so the
    target becomes actions[t+1+d] (index t+d in the stored arrays).  Labels past the end of an episode are
    invalid (-1).  prev_action[t] is the shifted label of t-1 (the action actually in effect), -1 at episode start.
    """
    if d <= 0:
        prev = data.get("prev_action")
        if prev is None:
            prev = prev_actions(data["actions"], data["seg"])
        return data["actions"], prev, data.get("aux")
    key = id(data)
    ent = _SHIFT_CACHE.get(key)
    if ent is None or ent[0] is not data:
        ent = (data, {})
        _SHIFT_CACHE[key] = ent
    cache = ent[1]
    if d in cache:
        return cache[d]
    A = np.asarray(data["actions"], np.int16)
    n_total = len(A)
    A_d = np.full(A.shape, -1, np.int16)
    P_d = np.full(A.shape, -1, np.int16)
    has_aux = "aux" in data and data["aux"] is not None
    aux_d = np.zeros((n_total, 2), np.float32) if has_aux else None
    for s0, e0 in episodes_of(data["seg"]):
        n = e0 - s0
        if n <= d:
            continue
        A_d[s0:e0 - d] = A[s0 + d:e0]
        P_d[s0 + 1:e0 - d] = A_d[s0:e0 - d - 1]
        if has_aux:
            aux_d[s0:e0 - d] = np.asarray(data["aux"][s0 + d:e0], np.float32)
    cache[d] = (A_d, P_d, aux_d)
    return cache[d]


def iter_chunks(data, chunk=256, window=40, stride=6, rng=None, episode_ids=None, random_phase=True,
                max_chunks=None, min_sup=1):
    """Return chunk descriptors: dict(lo, hi, sup_lo, sup_hi, mode) as global indices into the concatenated arrays.

    The chunk starts at sup_lo - (window-1) (clamped to the episode start), and supervises [sup_lo, sup_hi).
    `episode_ids`: optional subset of episode indices to sample from.
    """
    seg = np.asarray(data["seg"])
    eps = episodes_of(seg)
    if episode_ids is not None:
        eps = [eps[i] for i in episode_ids if 0 <= i < len(eps)]
    if rng is None:
        rng = np.random.default_rng()
    mode_all = np.asarray(data["mode"]) if "mode" in data else None
    out = []
    for start, end in eps:
        n = end - start
        if n < min_sup:
            continue
        em = int(mode_all[start]) if mode_all is not None else -1
        phase = int(rng.integers(0, stride)) if random_phase else 0
        sup = phase
        while sup < n:
            sup_lo = start + sup
            sup_hi = start + min(n, sup + chunk)
            if sup_hi - sup_lo < min_sup:
                break
            lo = max(start, sup_lo - (window - 1))
            out.append(dict(lo=lo, hi=sup_hi, sup_lo=sup_lo, sup_hi=sup_hi, mode=em))
            sup += stride
    if max_chunks is not None and len(out) > max_chunks:
        idx = rng.choice(len(out), size=max_chunks, replace=False)
        out = [out[i] for i in idx]
    return out


def collate_chunks(data, chunks, pad_value_ids=0, device=None):
    """Slice a batch of chunk descriptors from a match dict and pad to the max length.

    Returns a dict of torch tensors ready for SeqPolicyNet.forward + loss:
      state [B,T,F], item_ids [B,T,S], item_nums [B,T,S,K], prev_action [B,T,H],
      event_ids/event_ages [B,T,E], seg [B,T], tick [B,T], valid [B,T], loss_mask [B,T], actions [B,T,H], value [B,T].
    """
    n = len(chunks)
    lens = [c["hi"] - c["lo"] for c in chunks]
    t_max = max(lens)
    state_dim = data["state"].shape[1]
    n_slots = data["item_ids"].shape[1]
    num_dim = data["item_nums"].shape[2]
    act_dim = data["actions"].shape[1]
    ev_dim = data["event_ids"].shape[1] if "event_ids" in data else 0

    delays = [int(c.get("delay", 0)) for c in chunks]
    has_aux = "aux" in data and data["aux"] is not None
    aux = torch.zeros(n, t_max, 2, dtype=torch.float32) if has_aux else None
    delay_t = torch.zeros(n, t_max, dtype=torch.long)

    state = torch.zeros(n, t_max, state_dim, dtype=torch.float32)
    item_ids = torch.zeros(n, t_max, n_slots, dtype=torch.long)
    item_nums = torch.zeros(n, t_max, n_slots, num_dim, dtype=torch.float32)
    prev_action = torch.full((n, t_max, act_dim), -1, dtype=torch.long)
    event_ids = torch.zeros(n, t_max, ev_dim, dtype=torch.long)
    event_ages = torch.zeros(n, t_max, ev_dim, dtype=torch.float32)
    seg = torch.full((n, t_max), -1, dtype=torch.long)
    valid = torch.zeros(n, t_max, dtype=torch.bool)
    loss_mask = torch.zeros(n, t_max, dtype=torch.bool)
    actions = torch.full((n, t_max, act_dim), -1, dtype=torch.long)
    value = torch.zeros(n, t_max, dtype=torch.float32)
    tick = torch.zeros(n, t_max, dtype=torch.float32)

    seg_all = np.asarray(data["seg"])
    if "tick" in data:
        tick_all = np.asarray(data["tick"], np.float32)
    else:
        tick_all = np.zeros(len(seg_all), np.float32)
        for st_, en_ in episodes_of(seg_all):
            tick_all[st_:en_] = np.arange(en_ - st_, dtype=np.float32)
    valid_all = np.asarray(data.get("valid", np.ones(len(seg_all), bool)))
    for i, c in enumerate(chunks):
        lo, hi = c["lo"], c["hi"]
        L = hi - lo
        sl = slice(lo, hi)
        d = delays[i]
        act_d, prev_d, aux_d = shifted_labels(data, d)
        state[i, :L] = torch.from_numpy(np.asarray(data["state"][sl], np.float32))
        item_ids[i, :L] = torch.from_numpy(np.asarray(data["item_ids"][sl], np.int64))
        item_nums[i, :L] = torch.from_numpy(np.asarray(data["item_nums"][sl], np.float32))
        prev_action[i, :L] = torch.from_numpy(np.asarray(prev_d[sl], np.int64))
        if ev_dim:
            event_ids[i, :L] = torch.from_numpy(np.asarray(data["event_ids"][sl], np.int64))
            event_ages[i, :L] = torch.from_numpy(np.asarray(data["event_ages"][sl], np.float32))
        seg[i, :L] = torch.from_numpy(np.asarray(seg_all[sl], np.int64))
        tick[i, :L] = torch.from_numpy(np.asarray(tick_all[sl], np.float32))
        valid[i, :L] = torch.from_numpy(np.asarray(valid_all[sl], bool))
        actions[i, :L] = torch.from_numpy(np.asarray(act_d[sl], np.int64))
        delay_t[i, :L] = d
        if aux is not None and aux_d is not None:
            aux[i, :L] = torch.from_numpy(np.asarray(aux_d[sl], np.float32))
        if "value" in data:
            value[i, :L] = torch.from_numpy(np.asarray(data["value"][sl], np.float32))
        sup_a = max(c["sup_lo"] - lo, 0)
        sup_b = min(c["sup_hi"] - lo, L)
        loss_mask[i, sup_a:sup_b] = True
    loss_mask &= valid
    out = dict(state=state, item_ids=item_ids, item_nums=item_nums, prev_action=prev_action,
               event_ids=event_ids, event_ages=event_ages, seg=seg, tick=tick, valid=valid,
               loss_mask=loss_mask, actions=actions, value=value, delay=delay_t)
    if aux is not None:
        out["aux"] = aux
    if device is not None:
        out = {k: v.to(device) for k, v in out.items()}
    return out


def concat_matches(matches):
    """Concatenate several match dicts, remapping seg ids so episodes stay distinct."""
    if not matches:
        raise ValueError("no matches")
    keys = matches[0].keys()
    out = {}
    offset = 0
    for k in keys:
        parts = []
        for m in matches:
            if k == "seg":
                parts.append(np.asarray(m[k], np.int64) + offset)
                offset = int(parts[-1].max()) + 1 if len(parts[-1]) else offset
            else:
                parts.append(np.asarray(m[k]))
        out[k] = np.concatenate(parts, 0)
    return out
