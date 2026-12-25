"""Evaluate all-data vs win-only checkpoints on leakage-free subsets.

The win-only experiment trains on a 15% holdout of the winning matches; v11 trains on a 15% holdout
of all matches.  Their validation splits overlap only partially, so this script reports, on the full
dataset, a few subsets that are clean for both models:

  v11_val   : v11's own validation split (all outcomes)
  wins_val  : the win-only experiment's validation split (all wins)
  clean     : v11_val episodes NOT used to train the win-only model (unseen by both)
  wins_clean: wins_val episodes that are also in v11_val (unseen by both)

Usage:
  python -m seq.eval_wins --ckpts runs/seq_all_M2_v11.pt,runs/seq_wins_M2_20261219.pt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .eval_compare import run_eval
from .model import SeqPolicyNet
from .sampler import episodes_of
from .train_bc import load_npz, split_episodes

ALL_DIR = "recordings/seq/all_20261219"
WINS_DIR = "recordings/seq/wins_20261219"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-data", default=ALL_DIR + "/*.npz")
    ap.add_argument("--win-data", default=WINS_DIR + "/*.npz")
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    device = torch.device(args.device)

    all_data, all_files = load_npz(args.all_data)
    win_data, win_files = load_npz(args.win_data)
    all_names = [Path(f).name for f in all_files]
    win_names = [Path(f).name for f in win_files]
    all_eps = episodes_of(all_data["seg"])
    win_eps = episodes_of(win_data["seg"])

    _, v11_val = split_episodes(all_data, 0.15, 0)
    win_train, win_val = split_episodes(win_data, 0.15, 0)
    name_to_all = {n: i for i, n in enumerate(all_names)}
    win_train_all = {name_to_all[win_names[i]] for i in win_train}
    win_val_all = {name_to_all[win_names[i]] for i in win_val}

    subsets = {
        "v11_val": sorted(v11_val),
        "wins_val": sorted(win_val_all),
        "clean": sorted(set(v11_val) - win_train_all),
        "wins_clean": sorted(set(v11_val) & win_val_all),
    }
    print(f"all: {len(all_files)} eps {len(all_data['seg'])} ticks | wins: {len(win_files)} eps "
          f"{len(win_data['seg'])} ticks", flush=True)
    for k, ids in subsets.items():
        vals = [float(np.asarray(all_data["value"])[all_eps[i][0]]) for i in ids]
        print(f"subset {k}: {len(ids)} eps | value +1/-1/0 = {vals.count(1.0)}/{vals.count(-1.0)}/{vals.count(0.0)}",
              flush=True)

    report = {"subsets": {k: len(v) for k, v in subsets.items()}, "results": []}
    for ck in [c.strip() for c in args.ckpts.split(",") if c.strip()]:
        net, _ = SeqPolicyNet.from_checkpoint(ck, map_location="cpu")
        net.to(device)
        for sname, ids in subsets.items():
            if not ids:
                continue
            loss, rows, per_head = run_eval(net, all_data, ids, device, chunk=args.chunk, batch=args.batch)
            print(f"\n[{ck}] subset={sname} eps={len(ids)} val_loss={loss:.4f}", flush=True)
            print("  " + " ".join(f"{n}:{t:.3f}/{f:.3f}" for n, _, t, f in rows), flush=True)
            print("  CE: " + " ".join(f"{n}:{v:.3f}" for n, v in per_head.items()), flush=True)
            report["results"].append({"ckpt": ck, "subset": sname, "val_loss": loss, "ce": per_head,
                                      "heads": {n: {"top1": t, "macroF1": f} for n, _, t, f in rows}})
        del net
        torch.cuda.empty_cache()
    if args.json_out:
        open(args.json_out, "w", encoding="utf-8").write(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
