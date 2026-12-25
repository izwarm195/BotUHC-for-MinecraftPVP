"""Compare checkpoints on a shared held-out split, and probe latency-conditioned checkpoints across delays.

  python -m seq.eval_compare --data "recordings/seq/all_20261219/*.npz" \
      --ckpts runs/seq_all_M16_v9.pt,runs/seq_all_M16L8_v10.pt,runs/seq_all_M2_v11.pt

Splits the dataset with train_bc.split_episodes (val_frac 0.15, seed 0) and reports val BC loss + per-head
top-1 / macro-F1 for:
  all   : the whole validation split
  unseen: validation episodes that were NOT in the v9/v10 training split (old-val + newly recorded matches),
          so old checkpoints are not rewarded for memorised episodes
  new   : only matches recorded after the v9/v10 snapshot (2026-12-19 / Bot1)
Use --delays 0,1,2,3 to evaluate one checkpoint under extra action latency (shifted labels).
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from .config import HEAD_NAMES
from .eval_bc import confusion_matrix, prf_from_cm
from .model import SeqPolicyNet
from .sampler import collate_chunks, episodes_of
from .train_bc import load_npz, split_episodes

OLD_SUMMARY = "recordings/seq/all_20261218/summary.json"


def _split_files(summary, data_dir, val_frac=0.15, seed=0):
    ms = summary["matches"]
    kit = {m["file"]: m["kit"] for m in ms}
    # load_npz concatenates matches in sorted glob order - reproduce exactly that episode order
    files = [f.replace("\\", "/").split("/")[-1] for f in sorted(__import__("glob").glob(data_dir + "/*.npz"))]
    modes = [kit[f] for f in files]
    rng = np.random.default_rng(seed)
    groups = {}
    for i, m in enumerate(modes):
        groups.setdefault(m, []).append(i)
    train, val = [], []
    for m, ids in sorted(groups.items()):
        order = rng.permutation(ids).tolist()
        n_val = max(1, int(round(len(order) * val_frac))) if len(order) >= 2 and val_frac > 0 else 0
        n_val = min(n_val, len(order) - 1)
        val += sorted(order[:n_val])
        train += sorted(order[n_val:])
    return {files[i] for i in train}, {files[i] for i in val}


def val_chunks(data, ep_ids, chunk, window, delay=0):
    eps = episodes_of(data["seg"])
    out = []
    for i in ep_ids:
        start, end = eps[i]
        sup = start
        while sup < end:
            sup_hi = min(end, sup + chunk)
            lo = max(start, sup - (window - 1))
            out.append(dict(lo=lo, hi=sup_hi, sup_lo=sup, sup_hi=sup_hi, mode=int(data["mode"][start]), delay=delay))
            sup = sup_hi
    return out


@torch.no_grad()
def run_eval(net, data, ep_ids, device, chunk=256, batch=4, delay=0):
    net.eval()
    cfg = net.cfg
    chunks = val_chunks(data, ep_ids, chunk, cfg.window, delay=delay)
    y_true = [np.zeros(0, np.int64) for _ in cfg.glowy]
    y_pred = [np.zeros(0, np.int64) for _ in cfg.glowy]
    ce_sum = np.zeros(len(cfg.glowy), np.float64)
    n_total = 0
    for i in range(0, len(chunks), batch):
        b = collate_chunks(data, chunks[i:i + batch], device=device)
        # old checkpoints (state_dim 532) can be scored on newer data (state_dim 536): the stun features were
        # appended at the end, so the first cfg.state_dim columns are exactly the old feature vector.
        sd = net.cfg.state_dim
        if b["state"].shape[-1] > sd:
            b["state"] = b["state"][..., :sd]
        elif b["state"].shape[-1] < sd:
            b["state"] = F.pad(b["state"], (0, sd - b["state"].shape[-1]))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = net(b["state"], b["item_ids"], b["item_nums"], b["prev_action"],
                            b["event_ids"], b["event_ages"], seg=b["seg"], valid=b["valid"],
                            tick=b.get("tick"), delay=b.get("delay"))
        mask = b["loss_mask"]
        n_total += int(mask.sum().item())
        m_np = mask.cpu().numpy()
        for h, (l, g) in enumerate(zip(net.split_heads(logits), cfg.glowy)):
            a = b["actions"][..., h]
            m = mask & (a >= 0)
            if not m.any():
                continue
            ce = F.cross_entropy(l[m].float(), a[m].clamp(0, g - 1), reduction="sum")
            ce_sum[h] += float(ce)
            a_np = a.cpu().numpy()
            mm = m_np & (a_np >= 0)
            pred = l.float().argmax(-1).cpu().numpy()
            y_true[h] = np.concatenate([y_true[h], a_np[mm]])
            y_pred[h] = np.concatenate([y_pred[h], pred[mm]])
    rows = []
    for h, (name, g) in enumerate(zip(HEAD_NAMES, cfg.glowy)):
        yt, yp = y_true[h], y_pred[h]
        if len(yt) == 0:
            rows.append((name, 0, float("nan"), float("nan"), float("nan")))
            continue
        cm = confusion_matrix(yt, yp, g)
        _, _, f1 = prf_from_cm(cm)
        present = cm.sum(1) > 0
        rows.append((name, len(yt), float((yt == yp).mean()), float(f1[present].mean())))
    # total loss = sum of per-head CE averaged over all supervised ticks (same convention as train_bc.evaluate)
    total_loss = float(ce_sum.sum() / max(n_total, 1))
    per_head = {HEAD_NAMES[h]: float(ce_sum[h] / max(n_total, 1)) for h in range(len(cfg.glowy))}
    return total_loss, rows, per_head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpts", default="")
    ap.add_argument("--delays", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--exclude-summary", default="",
                    help="summary.json of a previous snapshot; adds subset 'fresh' = val episodes not in it")
    ap.add_argument("--prev-summary", default="",
                    help="summary.json of the snapshot a baseline checkpoint was trained on; adds subset 'prevval' = "
                         "current val episodes that were also in that snapshot's validation split (never trained "
                         "by either checkpoint)")
    ap.add_argument("--prev-data-dir", default="", help="npz directory of --prev-summary")
    args = ap.parse_args()
    device = torch.device(args.device)
    data, files = load_npz(args.data)
    eps = episodes_of(data["seg"])
    _, val_ids = split_episodes(data, 0.15, 0)
    names = [f.split("/")[-1].split("\\")[-1] for f in files]
    old_tr, old_va = _split_files(json.load(open(OLD_SUMMARY, encoding="utf-8")), "recordings/seq/all_20261218")
    unseen_ids = [i for i in val_ids if names[i] not in old_tr]
    new_ids = [i for i in val_ids if names[i] not in old_tr and names[i] not in old_va]
    subsets = {"all": val_ids, "unseen": unseen_ids, "new": new_ids}
    if args.exclude_summary:
        prev = {m["file"] for m in json.load(open(args.exclude_summary, encoding="utf-8"))["matches"]}
        subsets["fresh"] = [i for i in val_ids if names[i] not in prev]
    if args.prev_summary:
        _, prev_val = _split_files(json.load(open(args.prev_summary, encoding="utf-8")), args.prev_data_dir)
        subsets["prevval"] = [i for i in val_ids if names[i] in prev_val]
    print(f"loaded {len(files)} matches / {len(data['seg'])} ticks; val eps {len(val_ids)}, "
          f"unseen {len(unseen_ids)}, new {len(new_ids)}"
          + (f", fresh {len(subsets['fresh'])}" if "fresh" in subsets else ""), flush=True)
    report = {"subsets": {k: len(v) for k, v in subsets.items()}, "results": []}
    if args.ckpts:
        for ck in [c.strip() for c in args.ckpts.split(",") if c.strip()]:
            net, _ = SeqPolicyNet.from_checkpoint(ck, map_location="cpu")
            net.to(device)
            for sname, ids in subsets.items():
                if not ids:
                    continue
                loss, rows, per_head = run_eval(net, data, ids, device, chunk=args.chunk, batch=args.batch)
                print(f"\n[{ck}] subset={sname} eps={len(ids)} val_loss={loss:.4f}")
                print("  " + " ".join(f"{n}:{t:.3f}/{f:.3f}" for n, _, t, f in rows))
                print("  CE: " + " ".join(f"{n}:{v:.3f}" for n, v in per_head.items()))
                report["results"].append({"ckpt": ck, "subset": sname, "val_loss": loss, "ce": per_head,
                                          "heads": {n: {"top1": t, "macroF1": f} for n, _, t, f in rows}})
            del net
            torch.cuda.empty_cache()
    if args.delays:
        ck = [c.strip() for c in args.ckpts.split(",") if c.strip()][-1]
        net, _ = SeqPolicyNet.from_checkpoint(ck, map_location="cpu")
        net.to(device)
        for d in [int(x) for x in args.delays.split(",")]:
            loss, rows, per_head = run_eval(net, data, val_ids, device, chunk=args.chunk, batch=args.batch, delay=d)
            print(f"\n[{ck}] delay={d} val_loss={loss:.4f}")
            print("  " + " ".join(f"{n}:{t:.3f}/{f:.3f}" for n, _, t, f in rows))
            print("  CE: " + " ".join(f"{n}:{v:.3f}" for n, v in per_head.items()))
            report["results"].append({"ckpt": ck, "delay": d, "val_loss": loss, "ce": per_head,
                                      "heads": {n: {"top1": t, "macroF1": f} for n, _, t, f in rows}})
    if args.json_out:
        open(args.json_out, "w", encoding="utf-8").write(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
