"""Detailed behavior-cloning evaluation for a seq checkpoint on the held-out episodes.

  python -m seq.eval_bc --ckpt runs/seq_shield_axe_M.pt --data "recordings/seq/shield_axe/*.npz"

Uses the same episode split as train_bc (val_frac / seed from the checkpoint's train_args).  For every action
head reports top-1 accuracy, majority-class baseline, macro-F1 and per-class recall/precision/F1 for the rare
classes that matter in closed loop (attack / jump / sneak, shield press+release, slot switch).
"""
import argparse

import numpy as np
import torch

from .model import SeqPolicyNet
from .sampler import episodes_of, collate_chunks
from .train_bc import load_npz, split_episodes
from .config import HEAD_NAMES


def non_overlapping_chunks(data, ep_ids, chunk, window):
    eps = episodes_of(data["seg"])
    out = []
    for i in ep_ids:
        start, end = eps[i]
        sup = start
        while sup < end:
            sup_hi = min(end, sup + chunk)
            lo = max(start, sup - (window - 1))
            out.append(dict(lo=lo, hi=sup_hi, sup_lo=sup, sup_hi=sup_hi, mode=int(data["mode"][start])))
            sup = sup_hi
    return out


def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def prf_from_cm(cm):
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return prec, rec, f1


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    net, ck = SeqPolicyNet.from_checkpoint(args.ckpt, map_location="cpu")
    ta = ck.get("train_args", {})
    val_frac = ta.get("val_frac", 0.15) if args.val_frac is None else args.val_frac
    seed = ta.get("seed", 0) if args.seed is None else args.seed
    window = net.cfg.window
    device = torch.device(args.device)
    net.to(device).eval()

    data, files = load_npz(args.data)
    train_ids, val_ids = split_episodes(data, val_frac, seed)
    eps = episodes_of(data["seg"])
    print(f"checkpoint {args.ckpt} | best_step {ck.get('best_step')} | val eps {len(val_ids)} "
          f"(ticks {sum(eps[i][1] - eps[i][0] for i in val_ids)})")
    chunks = non_overlapping_chunks(data, val_ids, args.chunk, window)
    y_true = [np.zeros(0, np.int64) for _ in net.cfg.glowy]
    y_pred = [np.zeros(0, np.int64) for _ in net.cfg.glowy]
    for i in range(0, len(chunks), args.batch):
        batch = collate_chunks(data, chunks[i:i + args.batch], device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = net(batch["state"], batch["item_ids"], batch["item_nums"], batch["prev_action"],
                            batch["event_ids"], batch["event_ages"], seg=batch["seg"], valid=batch["valid"],
                            tick=batch.get("tick"))
        mask = batch["loss_mask"].cpu().numpy()
        for h, (l, g) in enumerate(zip(net.split_heads(logits), net.cfg.glowy)):
            a = batch["actions"][..., h].cpu().numpy()
            m = mask & (a >= 0)
            if not m.any():
                continue
            pred = l.float().argmax(-1).cpu().numpy()
            y_true[h] = np.concatenate([y_true[h], a[m]])
            y_pred[h] = np.concatenate([y_pred[h], pred[m]])

    print(f"\n{'head':9s} {'n':>6s} {'top1':>6s} {'maj':>6s} {'macroF1':>7s}")
    for h, (name, g) in enumerate(zip(HEAD_NAMES, net.cfg.glowy)):
        yt, yp = y_true[h], y_pred[h]
        if len(yt) == 0:
            print(f"{name:9s} (no labels)")
            continue
        cm = confusion_matrix(yt, yp, g)
        prec, rec, f1 = prf_from_cm(cm)
        present = cm.sum(1) > 0
        top1 = float((yt == yp).mean())
        maj = float(cm.sum(1).max() / len(yt))
        macro = float(f1[present].mean())
        print(f"{name:9s} {len(yt):6d} {top1:6.3f} {maj:6.3f} {macro:7.3f}")
        if name in ("slot", "right", "attack", "jump", "sprint", "sneak", "inv_move"):
            for c in range(g):
                if cm[c].sum() == 0:
                    continue
                if name == "inv_move" and c > 0:
                    continue
                print(f"    class {c:3d}: support {int(cm[c].sum()):5d}  P {prec[c]:.3f}  R {rec[c]:.3f}  F1 {f1[c]:.3f}"
                      f"  (predicted {int(cm[:, c].sum())})")
            if name == "inv_move":
                print(f"    predicted nonzero: {int((yp > 0).sum())}")
        if name in ("yaw", "pitch"):
            err = np.abs(yp - yt)
            print(f"    mean |bin error| {err.mean():.2f}  within-1-bin {float((err <= 1).mean()):.3f}")


if __name__ == "__main__":
    main()
