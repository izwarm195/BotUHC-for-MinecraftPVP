"""Audit pvprecorder recordings for item-operation fidelity.

Scans raw *.jsonl.gz recordings and reports how well raw client inputs / inventory diffs are captured,
and whether seq.recorder_dataset labels match the raw events (right click, attack, slot, inv_move, drops,
off-hand / backpack edits, UI clicks).

Usage (from training/):
  python -m seq.audit_recorder --records "D:/.../records,D:/.../records_bot1" --limit 0
"""
import argparse
import glob
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .recorder_dataset import (encode_raw_actions, inv_move_labels, _detect_swap, _cursor_held, _same_inv)


def load_raw(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        lines = [json.loads(line) for line in fh if line.strip()]
    meta = next((o for o in lines if o.get("type") == "meta"), {})
    ticks = [o for o in lines if "t" in o]
    return meta, ticks


def classify_inv_change(a, b):
    """Classify an inventory transition a -> b (41-slot dicts) into a coarse category."""
    if _same_inv(a, b):
        return "same"
    ids_a, ids_b = a["ids"], b["ids"]
    cnt_a, cnt_b = a["cnt"], b["cnt"]
    diff = [i for i in range(41) if ids_a[i] != ids_b[i] or cnt_a[i] != cnt_b[i]]
    cats = set()
    # offhand / armor
    if any(i == 36 for i in diff):
        cats.add("offhand_changed")
    if any(37 <= i <= 40 for i in diff):
        cats.add("armor_changed")
    hot = [i for i in diff if i < 9]
    main = [i for i in diff if 9 <= i < 36]
    # exact hotbar <-> (hotbar/main) swap
    swap_exact = False
    for dst in range(9):
        for src in range(36):
            if src == dst:
                continue
            if (ids_a[src], cnt_a[src], ids_a[dst], cnt_a[dst]) == (ids_b[dst], cnt_b[dst], ids_b[src], cnt_b[src]) \
                    and (ids_a[src], cnt_a[src]) != (ids_a[dst], cnt_a[dst]):
                swap_exact = True
    if swap_exact:
        cats.add("swap_exact")
    elif hot:
        cats.add("hotbar_other")
    if main and not swap_exact:
        cats.add("backpack_only" if not hot else "backpack_other")
    if not hot and not main and not any(i == 36 for i in diff) and not any(37 <= i <= 40 for i in diff):
        cats.add("other")
    # count-only changes (same ids, counts differ) on hotbar / backpack
    same_ids = all(ids_a[i] == ids_b[i] for i in diff)
    if same_ids:
        if any(cnt_b[i] < cnt_a[i] for i in diff):
            cats.add("count_down")
        if any(cnt_b[i] > cnt_a[i] for i in diff):
            cats.add("count_up")
    return "+".join(sorted(cats)) or "other"


def audit_file(path):
    st = Counter()
    try:
        meta, ticks = load_raw(path)
    except Exception as e:
        st["unreadable"] = 1
        return st, []
    if len(ticks) < 2:
        st["too_short"] = 1
        return st, []
    acts = encode_raw_actions(ticks)
    invl = inv_move_labels(ticks)
    st["ticks"] += len(ticks)
    prev_ui_open = False
    for j, t in enumerate(ticks):
        ui = t.get("ui", {})
        screen = ui.get("screen", "none")
        ui_open = screen != "none"
        if ui_open:
            st[f"screen:{screen}"] += 1
        if _cursor_held(ui):
            st["cursor_held"] += 1
        inp = t.get("in", {})
        mouse = t.get("mouse") or []
        b0p = sum(1 for e in mouse if e[1] == 0 and e[2] == 1)
        b0r = sum(1 for e in mouse if e[1] == 0 and e[2] == 0)
        b1p = sum(1 for e in mouse if e[1] == 1 and e[2] == 1)
        b1r = sum(1 for e in mouse if e[1] == 1 and e[2] == 0)
        b2p = sum(1 for e in mouse if e[1] == 2 and e[2] == 1)
        st["mouse_b0_press"] += b0p
        st["mouse_b1_press"] += b1p
        st["mouse_b2_press"] += b2p
        st["mouse_other_btn"] += sum(1 for e in mouse if e[1] not in (0, 1, 2))
        if b0p > 1:
            st["multi_b0_press_tick"] += 1
        if b1p > 1:
            st["multi_b1_press_tick"] += 1
        if inp.get("use"):
            st["in_use_held"] += 1
        if inp.get("atk"):
            st["in_atk_held"] += 1
        if inp.get("use_click"):
            st["in_use_click"] += 1
        if inp.get("atk_click"):
            st["in_atk_click"] += 1
        if not ui_open:
            # raw mouse press while the sampled key state is already released (sub-tick click)
            if b1p and not inp.get("use") and not inp.get("use_click"):
                st["sub_tick_right_click"] += 1
            if b0p and not inp.get("atk") and not inp.get("atk_click"):
                st["sub_tick_left_click"] += 1
            # label coverage
            if b1p or inp.get("use_click") or (inp.get("use") and j > 0 and not ticks[j - 1].get("in", {}).get("use")):
                if acts[j, 8] == 0:
                    st["right_press_unlabeled"] += 1
            if b0p or inp.get("atk_click") or (inp.get("atk") and j > 0 and not ticks[j - 1].get("in", {}).get("atk")):
                if acts[j, 3] == 0:
                    st["attack_press_unlabeled"] += 1
        if j == 0:
            prev_ui_open = ui_open
            continue
        prev = ticks[j - 1]
        a, b = prev["inv"], t["inv"]
        cat = classify_inv_change(a, b)
        ui_any = prev_ui_open or ui_open
        if cat != "same":
            tag = "ui" if ui_any else "noworld"
            st[f"inv_changes_{tag}"] += 1
            for c in cat.split("+"):
                st[f"inv_{tag}_{c}"] += 1
            if invl[j] > 0:
                st[f"inv_{tag}_labeled"] += 1
            else:
                st[f"inv_{tag}_unlabeled"] += 1
                if "offhand_changed" in cat:
                    st[f"inv_{tag}_unlabeled_offhand"] += 1
                if "backpack_only" in cat or "backpack_other" in cat:
                    st[f"inv_{tag}_unlabeled_backpack"] += 1
                if "count_down" in cat:
                    st[f"inv_{tag}_unlabeled_count_down"] += 1
        if prev["inv"]["sel"] != t["inv"]["sel"]:
            st["sel_changes"] += 1
            if ui_any:
                st["sel_changes_ui"] += 1
        if not ui_open and acts[j, 7] > 0:
            st["slot_labeled"] += 1
        prev_ui_open = ui_open
    return st, acts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=r"D:\.minecraft\versions\1.21.11-Fabric\pvprecorder\records")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--examples", type=int, default=5)
    args = ap.parse_args()
    files = []
    for d in args.records.split(","):
        files.extend(sorted(glob.glob(str(Path(d.strip()) / "*.jsonl.gz"))))
    if args.limit:
        files = files[: args.limit]
    total = Counter()
    ok = 0
    for f in files:
        st, _ = audit_file(f)
        total.update(st)
        if st.get("ticks"):
            ok += 1
    print(f"files={len(files)} readable={ok} ticks={total['ticks']}")
    keys = sorted(total)
    for k in keys:
        print(f"  {k:28s} {total[k]}")


if __name__ == "__main__":
    main()
