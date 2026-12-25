"""Behavior-cloning trainer for the sequence policy network.

Chunk causal training: each sample is (window-1) context ticks + `chunk` supervised ticks, sampled inside an
episode with `stride` 4..8 and a random phase per epoch.  One forward pass supervises all `chunk` positions.

  # smoke test on synthetic random data (no dataset needed):
  python -m seq.train_bc --synthetic 4096 --preset S --steps 30 --batch 8 --chunk 64 --stride 4 --out runs/seq_smoke.pt

  # real recorded data (npz files with keys: state, item_ids, item_nums, actions, seg, valid, ...):
  python -m seq.train_bc --data "recordings/**/*.npz" --preset M --steps 2000 --out runs/seq_bc.pt
"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import preset
from .features import synthetic_match, STATE_DIM
from .model import SeqPolicyNet
from .sampler import iter_chunks, collate_chunks, concat_matches, episodes_of
from .vocab import ItemVocab, N_SLOTS, ITEM_NUM_DIM, MODES, MODE_UNKNOWN

REQUIRED = ["state", "item_ids", "item_nums", "actions", "seg"]


def _read_match(f):
    d = np.load(f, allow_pickle=True)
    m = {k: d[k] for k in d.files}
    missing = [k for k in REQUIRED if k not in m]
    if missing:
        raise KeyError(f"{f}: missing keys {missing}")
    if "valid" not in m:
        m["valid"] = np.ones(len(m["seg"]), bool)
    if "event_ids" not in m:
        m["event_ids"] = np.zeros((len(m["seg"]), 4), np.int32)
        m["event_ages"] = np.zeros((len(m["seg"]), 4), np.float32)
    if "mode" not in m:
        m["mode"] = np.full(len(m["seg"]), MODE_UNKNOWN, np.int8)
    return m


def load_npz_files(files):
    """Load and concatenate match npz files into preallocated arrays (two passes: sizes first, then copy
    file by file so the peak memory stays at one copy of the dataset instead of two)."""
    if not files:
        raise FileNotFoundError("no npz files matched")
    lengths = [len(np.load(f, allow_pickle=True)["seg"]) for f in files]
    n_total = int(sum(lengths))
    first = _read_match(files[0])
    keys = list(first.keys())
    out = {k: np.empty((n_total,) + np.asarray(first[k]).shape[1:], dtype=np.asarray(first[k]).dtype) for k in keys}
    out["seg"] = np.empty(n_total, dtype=np.int64)
    pos = 0
    offset = 0
    for f, n in zip(files, lengths):
        m = first if f == files[0] else _read_match(f)
        sl = slice(pos, pos + n)
        for k in keys:
            if k != "seg":
                out[k][sl] = m[k]
        seg = np.asarray(m["seg"], np.int64) + offset
        out["seg"][sl] = seg
        offset = int(seg.max()) + 1 if n else offset
        pos += n
        m = None
    return out, files


def load_npz(patterns):
    files = []
    for p in patterns.split(","):
        files.extend(sorted(glob.glob(p, recursive=True)))
    return load_npz_files(files)


def load_vocab(files):
    """Merge vocab.json files written next to the match npz files (keeps item ids identical to conversion)."""
    names = set()
    found = False
    for d in sorted({Path(f).parent for f in files}):
        vp = d / "vocab.json"
        if vp.exists():
            try:
                names.update(json.loads(vp.read_text(encoding="utf-8")).get("names", []))
                found = True
            except Exception:
                pass
    vocab = ItemVocab()
    if found:
        vocab.extend(sorted(names))
    return vocab


def episode_slice(data, ep_idx, eps):
    parts = [slice(s, e) for s, e in (eps[i] for i in ep_idx)]
    return {k: np.concatenate([data[k][sl] for sl in parts], 0) for k in data}


def split_episodes(data, val_frac, seed):
    """Hold out whole episodes. Stratified by recording mode when `mode` metadata is present."""
    eps = episodes_of(data["seg"])
    rng = np.random.default_rng(seed)
    mode_all = np.asarray(data["mode"]) if "mode" in data else None
    groups = {}
    for i, (start, _) in enumerate(eps):
        m = int(mode_all[start]) if mode_all is not None else MODE_UNKNOWN
        groups.setdefault(m, []).append(i)
    train_ids, val_ids = [], []
    for m, ids in sorted(groups.items()):
        order = rng.permutation(ids).tolist()
        n_val = max(1, int(round(len(order) * val_frac))) if len(order) >= 2 and val_frac > 0 else 0
        n_val = min(n_val, len(order) - 1)
        val_ids.extend(sorted(order[:n_val]))
        train_ids.extend(sorted(order[n_val:]))
    if not train_ids:
        train_ids = list(range(len(eps)))
    return sorted(train_ids), sorted(val_ids)


def swap_chunks_of(data, eps_ids, window, chunk):
    """Chunk descriptors centred on supervised rows whose inv_move label is non-zero.

    Inventory swaps are ~0.03% of ticks, so random chunk sampling almost never shows them to the model.
    Oversampling these chunks lets the inv_move head actually fit the rare swap classes.
    """
    eps = episodes_of(data["seg"])
    out = []
    a9 = np.asarray(data["actions"][:, 9])
    mode_all = np.asarray(data["mode"]) if "mode" in data else None
    for ei in eps_ids:
        if not (0 <= ei < len(eps)):
            continue
        s, e = eps[ei]
        for j in np.flatnonzero(a9[s:e] > 0):
            g = s + int(j)
            sup_lo = max(s, g - chunk // 2)
            sup_hi = min(e, sup_lo + chunk)
            sup_lo = max(s, sup_hi - chunk)
            lo = max(s, sup_lo - (window - 1))
            out.append(dict(lo=lo, hi=sup_hi, sup_lo=sup_lo, sup_hi=sup_hi,
                            mode=int(mode_all[s]) if mode_all is not None else MODE_UNKNOWN))
    return out


def permute_backpack(batch, b, rng, n_slots=36, inv_start=9):
    """Slot-permutation augmentation for an inv_move chunk (in place).

    Randomly permutes backpack slots inv_start..n_slots-1 in the item tokens and remaps the inv_move label
    (src slot -> its new position, dst hotbar slot unchanged).  Selected slot / held-item features only depend
    on the hotbar, and the aggregate inventory counts in the state are permutation invariant, so this is a
    consistent alternative arrangement of the same moment.  It forces the inv_move head to actually read
    the slot tokens instead of memorising "slot 13 -> slot 4".
    """
    n_inv = n_slots - inv_start
    perm = torch.randperm(n_inv, generator=torch.Generator().manual_seed(int(rng.integers(1 << 30)))).to(batch["item_ids"].device)
    # new slot (inv_start + k) receives old slot (inv_start + perm[k])
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(n_inv, device=perm.device)
    batch["item_ids"][b, :, inv_start:n_slots] = batch["item_ids"][b, :, inv_start:n_slots][:, perm]
    batch["item_nums"][b, :, inv_start:n_slots, :] = batch["item_nums"][b, :, inv_start:n_slots, :][:, perm, :]
    a = batch["actions"][b, :, 9]
    nz = torch.nonzero(a > 0, as_tuple=False).flatten()
    for i in nz.tolist():
        code = int(a[i].item()) - 1
        src, dst = code // 9, code % 9
        if src >= inv_start:
            new_src = inv_start + int(inv_perm[src - inv_start].item())
            batch["actions"][b, i, 9] = 1 + new_src * 9 + dst


def pick_batch_chunks(chunks, batch, rng, balance_modes=True):
    """Random batch; when mode metadata exists, sample round-robin across modes so sword / shield-axe / BUHC
    are balanced inside every batch."""
    if len(chunks) < batch:
        return [chunks[i % len(chunks)] for i in range(batch)]
    if not balance_modes:
        idx = rng.choice(len(chunks), size=batch, replace=False)
        return [chunks[i] for i in idx]
    by_mode = {}
    for c in chunks:
        by_mode.setdefault(c.get("mode", MODE_UNKNOWN), []).append(c)
    modes = sorted(by_mode)
    if len(modes) <= 1:
        idx = rng.choice(len(chunks), size=batch, replace=False)
        return [chunks[i] for i in idx]
    out = []
    for i in range(batch):
        pool = by_mode[modes[i % len(modes)]]
        out.append(pool[int(rng.integers(len(pool)))])
    return out


def compute_class_weights(actions, glowy, alpha=0.5, device=None):
    """Per-head inverse-frequency class weights w_c ~ (1/freq_c)^alpha, normalized to mean 1 over present classes.
    Counteracts the heavy class imbalance of human inputs (no-op, shield hold, slot switch, yaw/pitch centre)."""
    out = []
    for h, g in enumerate(glowy):
        a = np.asarray(actions[:, h], np.int64)
        a = a[a >= 0]
        cnt = np.bincount(a, minlength=g).astype(np.float64)
        freq = cnt / max(cnt.sum(), 1.0)
        present = freq > 0
        w = np.zeros(g, np.float64)
        if alpha > 0 and present.any():
            w[present] = (1.0 / freq[present]) ** alpha
            w[present] /= w[present].mean()
        else:
            w[:] = 1.0
        out.append(torch.tensor(w, dtype=torch.float32, device=device))
    return out


def bc_loss(net, batch, head_weights=None, value_weight=0.0, class_weights=None, label_smoothing=0.0,
            aux_weight=0.0):
    need_aux = aux_weight > 0 and net.aux is not None and "aux" in batch
    out = net(batch["state"], batch["item_ids"], batch["item_nums"], batch["prev_action"],
              batch["event_ids"], batch["event_ages"], seg=batch["seg"], valid=batch["valid"],
              tick=batch.get("tick"), delay=batch.get("delay"), return_aux=need_aux)
    if need_aux:
        logits, value, aux_pred = out
    else:
        logits, value = out
        aux_pred = None
    mask = batch["loss_mask"]
    total = logits.new_zeros(())
    stats = []
    for h, (l, g) in enumerate(zip(net.split_heads(logits), net.cfg.glowy)):
        a = batch["actions"][..., h]
        m = mask & (a >= 0)
        if not m.any():
            stats.append((0.0, 0.0, 0))
            continue
        cw = None if class_weights is None else class_weights[h]
        ce = F.cross_entropy(l[m].float(), a[m].clamp(0, g - 1), weight=cw, reduction="mean",
                             label_smoothing=label_smoothing)
        w = 1.0 if head_weights is None else head_weights[h]
        total = total + w * ce
        acc = (l[m].argmax(-1) == a[m]).float().mean()
        stats.append((float(ce.detach()), float(acc.detach()), int(m.sum())))
    if value_weight > 0 and mask.any():
        total = total + value_weight * F.mse_loss(value[mask], batch["value"][mask])
    if aux_pred is not None:
        # aux aim target is supervised wherever the aim heads are labelled (opponent-perspective ticks label
        # yaw/pitch but leave the attack head at -1, so the attack head cannot be used as the mask here)
        am = mask & (batch["actions"][..., 5] >= 0)
        if am.any():
            total = total + aux_weight * F.mse_loss(aux_pred[am].float(), batch["aux"][am].float())
    return total, stats


@torch.no_grad()
def evaluate(net, data, ep_ids, chunk, window, stride, device, max_chunks=32, class_weights=None):
    net.eval()
    chunks = iter_chunks(data, chunk=chunk, window=window, stride=stride, rng=np.random.default_rng(0),
                         episode_ids=ep_ids, random_phase=False, max_chunks=max_chunks)
    if not chunks:
        return None
    batch = collate_chunks(data, chunks, device=device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        loss, stats = bc_loss(net, batch, class_weights=class_weights)
    net.train()
    accs = [(a if n else float("nan")) for _, a, n in stats]
    return float(loss), accs, len(chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="", help="comma-separated glob patterns of npz matches")
    ap.add_argument("--synthetic", type=int, default=0, help="use N synthetic ticks instead of data (smoke test)")
    ap.add_argument("--preset", default="S", choices=["S", "M", "M2", "M4", "L"])
    ap.add_argument("--layers", type=int, default=0,
                    help="override the transformer layer count (0 = preset default)")
    ap.add_argument("--out", default="runs/seq_bc.pt")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=64, help="supervised ticks per chunk")
    ap.add_argument("--window", type=int, default=200, help="context window in ticks (200 = 10 s at 20 Hz)")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--value-weight", type=float, default=0.0)
    ap.add_argument("--head-weights", default="", help="comma-separated 10 weights for action heads (incl. inv_move)")
    ap.add_argument("--class-weight-alpha", type=float, default=0.0,
                    help="inverse-frequency class weighting per head: w ~ (1/freq)^alpha (0=off, 0.5 recommended)")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=0, help="validate every N steps and keep the best checkpoint (0=off)")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast on CUDA")
    ap.add_argument("--eval-chunks", type=int, default=32)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--inv-move-oversample", type=float, default=0.0,
                    help="probability that one chunk of each batch is replaced by a chunk containing an inv_move swap")
    ap.add_argument("--inv-move-class-alpha", type=float, default=-1.0,
                    help="class-weight exponent for the inv_move head only (default: same as --class-weight-alpha)")
    ap.add_argument("--inv-move-permute", action="store_true",
                    help="randomly permute backpack slots in oversampled inv_move chunks (slot-generalisation)")
    ap.add_argument("--label-smoothing", type=float, default=0.0, help="CE label smoothing for the action heads")
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help="EMA weight averaging decay (e.g. 0.999); validation/best/saved weights use the EMA copy")
    ap.add_argument("--aux-weight", type=float, default=0.0,
                    help="weight of the auxiliary continuous aim regression (dyaw/45, dpitch/20); needs data['aux']")
    ap.add_argument("--delay-probs", default="",
                    help="comma-separated probabilities for extra latency ticks d=0..K-1 (enables delay conditioning); "
                         "e.g. 0.7,0.2,0.07,0.03")
    ap.add_argument("--factor-inv-move", action="store_true",
                    help="factorise the 325-way inv_move head into src(37) x dst(9) logits")
    ap.add_argument("--opponent-data", default="",
                    help="comma-separated glob patterns of opponent-perspective npz (seq.opponent_dataset); "
                         "mixed into the TRAIN split only, never into validation")
    ap.add_argument("--opponent-every", type=int, default=1,
                    help="keep only every Nth matched opponent file (sorted order; 1 = all, 2 = half)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    files = []
    if args.synthetic:
        data = synthetic_match(length=args.synthetic, seed=args.seed, n_episodes=max(6, args.synthetic // 512),
                               state_dim=STATE_DIM)
        print(f"synthetic data: {args.synthetic} ticks, {len(episodes_of(data['seg']))} episodes")
        train_ids, val_ids = split_episodes(data, args.val_frac, args.seed)
        train_data = episode_slice(data, train_ids, episodes_of(data["seg"]))
        if val_ids:
            val_data = episode_slice(data, val_ids, episodes_of(data["seg"]))
            val_ids = list(range(len(val_ids)))
            data = val_data
    else:
        if not args.data:
            raise SystemExit("provide --data or --synthetic")
        for p in args.data.split(","):
            files.extend(sorted(glob.glob(p, recursive=True)))
        if not files:
            raise FileNotFoundError(f"no npz files matched: {args.data}")
        # split by file BEFORE loading so only the train / val slices are ever in memory; each match file is
        # one episode and this reproduces split_episodes(val_frac, seed) exactly (same rng, same grouping)
        info = []
        for f in files:
            d = np.load(f, allow_pickle=True)
            seg = d["seg"]
            n_ep = int(1 + np.sum(seg[1:] != seg[:-1])) if len(seg) else 0
            if n_ep != 1:
                raise SystemExit(f"{f}: expected one episode per match file, got {n_ep}")
            info.append((f, len(seg), int(d["mode"][0]) if "mode" in d.files and len(seg) else MODE_UNKNOWN))
        rng_sp = np.random.default_rng(args.seed)
        groups = {}
        for i, (_, _, m) in enumerate(info):
            groups.setdefault(m, []).append(i)
        train_idx, val_idx = [], []
        for m, ids in sorted(groups.items()):
            order = rng_sp.permutation(ids).tolist()
            n_val = (max(1, int(round(len(order) * args.val_frac))) if len(order) >= 2 and args.val_frac > 0 else 0)
            n_val = min(n_val, len(order) - 1)
            val_idx.extend(sorted(order[:n_val]))
            train_idx.extend(sorted(order[n_val:]))
        train_idx, val_idx = sorted(train_idx), sorted(val_idx)
        train_data, _ = load_npz_files([files[i] for i in train_idx])
        print(f"loaded {len(files)} file(s), {sum(n for _, n, _ in info)} ticks, {len(files)} episodes "
              f"-> train {len(train_idx)} / val {len(val_idx)}", flush=True)
        train_ids = list(range(len(train_idx)))
        if val_idx:
            data, _ = load_npz_files([files[i] for i in val_idx])
            val_ids = list(range(len(val_idx)))
        else:
            data = train_data
            val_ids = []

    delay_probs = [float(x) for x in args.delay_probs.split(",") if x.strip()] if args.delay_probs else []
    if delay_probs:
        delay_probs = [x / sum(delay_probs) for x in delay_probs]
    cfg_kwargs = dict(state_dim=data["state"].shape[1], window=args.window,
                      item_vocab_size=2048, n_slots=data["item_ids"].shape[1],
                      item_num_dim=data["item_nums"].shape[2], max_events=data["event_ids"].shape[1],
                      dropout=args.dropout, factor_inv_move=args.factor_inv_move,
                      use_latency=bool(delay_probs), n_delay=len(delay_probs) if delay_probs else 4,
                      aux_out=2 if (args.aux_weight > 0 and "aux" in data) else 0)
    if args.layers > 0:
        cfg_kwargs["n_layers"] = args.layers
    cfg = preset(args.preset, **cfg_kwargs)
    net = SeqPolicyNet(cfg).to(device)
    net.state_norm.update(torch.from_numpy(train_data["state"]).to(device))
    print(f"SeqPolicyNet[{args.preset}, {cfg.n_layers} layers]: {net.n_params():,} params | window {cfg.window}, "
          f"chunk {args.chunk}, stride {args.stride}, batch {args.batch}")

    head_w = [float(x) for x in args.head_weights.split(",")] if args.head_weights else None
    class_w = None
    if args.class_weight_alpha > 0:
        class_w = compute_class_weights(train_data["actions"], cfg.glowy, args.class_weight_alpha, device=device)
        if args.inv_move_class_alpha > 0 and args.inv_move_class_alpha != args.class_weight_alpha:
            class_w[-1] = compute_class_weights(train_data["actions"][:, 9:10], [cfg.glowy[-1]],
                                                args.inv_move_class_alpha, device=device)[0]
        for name, w in zip(["move", "jump", "sprint", "attack", "sneak", "yaw", "pitch", "slot", "right", "inv_move"], class_w):
            ww = w.detach().cpu().numpy()
            print(f"class weights [{name}]: min {ww.min():.2f} max {ww.max():.2f} nonzero {(ww > 0).sum()}/{len(ww)}")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    ema = ({k: v.detach().float().clone() for k, v in net.state_dict().items()}
           if args.ema_decay > 0 else None)

    def swap_in(params):
        backup = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict({k: v.to(dtype=backup[k].dtype) for k, v in params.items()})
        return backup

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + np.cos(np.pi * min(t, 1.0)))

    rng = np.random.default_rng(args.seed + 1)
    t0 = time.time()
    running = None
    best = None                 # (val_loss, step, state_dict)
    if args.opponent_data:
        # opponent-perspective matches only ever augment the training split; state_norm / class weights above
        # are computed on the human self-perspective data only, and validation stays human-only.
        opp_files = []
        for p in args.opponent_data.split(","):
            opp_files.extend(sorted(glob.glob(p, recursive=True)))
        if args.opponent_every > 1:
            opp_files = opp_files[::args.opponent_every]
        opp_data, opp_files = load_npz_files(opp_files)
        opp_n = len(opp_data["seg"])
        opp_ep = len(episodes_of(opp_data["seg"]))
        opp_valid = int(np.asarray(opp_data["valid"]).sum())
        # append per key in place so the combined copy is never held twice in memory
        n_h = len(train_data["seg"])
        off = int(np.asarray(train_data["seg"]).max()) + 1 if n_h else 0
        for k in list(train_data.keys()):
            if k == "seg":
                train_data[k] = np.concatenate([np.asarray(train_data[k], np.int64),
                                                np.asarray(opp_data[k], np.int64) + off])
            else:
                train_data[k] = np.concatenate([train_data[k], opp_data[k]], 0)
            del opp_data[k]
        del opp_data
        print(f"opponent data (train only): {len(opp_files)} file(s), {opp_ep} episodes, {opp_n} ticks "
              f"({opp_valid} valid) -> train {len(train_data['seg'])} ticks", flush=True)
    swap_chunks = (swap_chunks_of(train_data, train_ids, args.window, args.chunk)
                   if args.inv_move_oversample > 0 else [])
    if args.inv_move_oversample > 0:
        print(f"inv_move oversampling: {len(swap_chunks)} swap chunk(s), p={args.inv_move_oversample}", flush=True)
    # Build the chunk descriptor pool once (random phase) and group it by mode: rebuilding ~300k dicts on
    # every step cost ~0.2 s/step of CPU time and churned ~100 MB of RAM, which caused MemoryError on a
    # 16 GB machine while Minecraft was also running.  Sampling one chunk per mode round-robin reproduces
    # pick_batch_chunks' balanced distribution.
    all_chunks = iter_chunks(train_data, chunk=args.chunk, window=args.window, stride=args.stride, rng=rng,
                             random_phase=True)
    chunks_by_mode = {}
    for c in all_chunks:
        chunks_by_mode.setdefault(c.get("mode", MODE_UNKNOWN), []).append(c)
    chunk_modes = sorted(chunks_by_mode)
    print(f"chunk pool: {len(all_chunks)} chunks, modes {[(m, len(chunks_by_mode[m])) for m in chunk_modes]}",
          flush=True)

    def sample_batch_chunks():
        if len(all_chunks) < args.batch or len(chunk_modes) <= 1:
            idx = rng.choice(len(all_chunks), size=args.batch, replace=(len(all_chunks) < args.batch))
            return [all_chunks[int(i)] for i in idx]
        out = []
        for i in range(args.batch):
            pool = chunks_by_mode[chunk_modes[i % len(chunk_modes)]]
            out.append(pool[int(rng.integers(len(pool)))])
        return out

    def save_checkpoint(path, step, vloss=None):
        tmp = path.with_name(path.name + ".tmp")
        extra = {"vocab": (load_vocab(files) if files else ItemVocab()).to_dict(),
                 "train_args": vars(args), "best_step": step}
        if vloss is not None:
            extra["best_val_loss"] = vloss
        torch.save(net.checkpoint(extra=extra), tmp)
        os.replace(tmp, path)

    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        batch_chunks = sample_batch_chunks()
        swap_idx = -1
        if swap_chunks and rng.random() < args.inv_move_oversample:
            batch_chunks = list(batch_chunks)
            swap_idx = int(rng.integers(len(batch_chunks)))
            batch_chunks[swap_idx] = swap_chunks[int(rng.integers(len(swap_chunks)))]
        if delay_probs:
            batch_chunks = [dict(c, delay=int(rng.choice(len(delay_probs), p=delay_probs))) for c in batch_chunks]
        batch = collate_chunks(train_data, batch_chunks, device=device)
        if swap_idx >= 0 and args.inv_move_permute:
            permute_backpack(batch, swap_idx, rng, n_slots=36)
        net.train()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp and device.type == "cuda"):
            loss, stats = bc_loss(net, batch, head_weights=head_w, value_weight=args.value_weight,
                                  class_weights=class_w, label_smoothing=args.label_smoothing,
                                  aux_weight=args.aux_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
        opt.step()
        if ema is not None:
            decay = min(args.ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for k, v in net.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
                    else:
                        ema[k].copy_(v)
        if running is None:
            running = loss.detach().float()
        else:
            running = 0.95 * running + 0.05 * loss.detach().float()
        if (step + 1) % args.log_every == 0 or step == 0:
            accs = " ".join(f"{a:.2f}" if n else "-" for _, a, n in stats)
            print(f"step {step + 1:4d}/{args.steps} | loss {loss.item():.3f} (ema {running.item():.3f}) | "
                  f"lr {opt.param_groups[0]['lr']:.1e} | acc [{accs}] | {time.time() - t0:.1f}s", flush=True)
        if val_ids and args.eval_every and (step + 1) % args.eval_every == 0:
            backup = swap_in(ema) if ema is not None else None
            res = evaluate(net, data, val_ids, args.chunk, args.window, args.stride, device,
                           max_chunks=args.eval_chunks)
            if backup is not None:
                net.load_state_dict(backup)
            if res is not None:
                vloss, vacc, nch = res
                mark = ""
                if best is None or vloss < best[0]:
                    src_sd = ema if ema is not None else net.state_dict()
                    best = (vloss, step + 1, {k: v.detach().cpu().clone() for k, v in src_sd.items()})
                    mark = " *best*"
                    # persist the best weights right away so a crash / OOM late in training never loses them
                    save_checkpoint(Path(args.out), step + 1, vloss)
                print(f"  val @ {step + 1:4d}: loss {vloss:.3f} | acc [{ ' '.join(f'{a:.2f}' if a == a else '-' for a in vacc) }] "
                      f"({nch} chunks){mark}", flush=True)

    final_step = args.steps
    if best is not None:
        cur = net.state_dict()
        net.load_state_dict({k: v.to(dtype=cur[k].dtype) for k, v in best[2].items()})
        final_step = best[1]
        print(f"restored best val weights from step {final_step} (val loss {best[0]:.3f})")

    if val_ids:
        res = evaluate(net, data, val_ids, args.chunk, args.window, args.stride, device, max_chunks=args.eval_chunks)
        if res is not None:
            vloss, vacc, nch = res
            print(f"val: loss {vloss:.3f} | acc [{ ' '.join(f'{a:.2f}' if a == a else '-' for a in vacc) }] ({nch} chunks)")
        if "mode" in data:
            eps = episodes_of(data["seg"])
            for m in sorted(set(int(data["mode"][s]) for s, _ in eps)):
                sub = [i for i in val_ids if int(data["mode"][eps[i][0]]) == m]
                if not sub:
                    continue
                rm = evaluate(net, data, sub, args.chunk, args.window, args.stride, device, max_chunks=args.eval_chunks)
                if rm is not None:
                    name = MODES[m] if 0 <= m < len(MODES) else str(m)
                    print(f"val[{name}]: loss {rm[0]:.3f} | acc [{ ' '.join(f'{a:.2f}' if a == a else '-' for a in rm[1]) }] ({rm[2]} chunks)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if class_w is not None:
        cw_path = out.with_suffix(".cw.json")
        cw_path.write_text(json.dumps({
            "alpha": args.class_weight_alpha, "glowy": list(cfg.glowy),
            "weights": [w.detach().cpu().tolist() for w in class_w],
        }), encoding="utf-8")
        print(f"saved class weights -> {cw_path}")
    vocab = load_vocab(files) if files else ItemVocab()
    extra = {"vocab": vocab.to_dict(), "train_args": vars(args), "best_step": final_step}
    if best is not None:
        extra["best_val_loss"] = best[0]
    ck = net.checkpoint(extra=extra)
    torch.save(ck, out)
    print(f"saved checkpoint -> {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
