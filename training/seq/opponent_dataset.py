"""Opponent-perspective dataset derived from pvprecorder recordings (ALWAYS kept in a separate folder).

The recorder only records the local client (self): inputs, inventory, effects and world blocks.  The opponent
is observed indirectly through the `near` list (pos/vel/yaw/pitch/onground/sprint/sneak/using/blocking/hurt/hp/
main/off/fire/onfire).  This module builds a second, opponent-as-self trajectory for every match so the same
duel can also supervise the model from the other side, while keeping it strictly separated from the human
self-perspective snapshots (`all_*`): the output goes to its own folder, raw recordings are never modified and
the trainer only mixes it into the TRAIN split (`train_bc --opponent-data ...`), never into validation.

Observable / inferred for the flipped trajectory:
  state : geometry, kinematics, aim, flags (sprint/sneak/using/blocking/hurt/onfire), held items (main/off hand),
          and the original self (now the opponent) with its full recorded state.  NOT observable: full inventory
          (41 slots -> only the 2 hands), food/saturation/attack cooldown/absorption/effects, terrain + block
          grid (398 env dims stay zero), ping.  Ticks where the opponent is not in `near` are valid=False.
  labels: yaw/pitch deltas (blurred by client-side entity interpolation), sneak flag, right-click
          press/release edges from using/blocking.  move/jump/attack/slot/inv_move are NOT inferable from `near`
          and stay -1 (ignored by the loss); sprint stays -1 too, because `near.sprint` is the isSprinting flag
          (true ~48% of ticks, persists after double-tap W) while the human label is the sprint key state (~27%).
          aux aim target comes from the same yaw/pitch deltas.

Usage (from training/):
  python -m seq.opponent_dataset --records <dir> --out recordings/seq/opponent_20261221 --mode all --include-env
"""
import argparse
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .recorder_dataset import (load_record, find_segments, build_state, build_items, _pick_opponent,
                               _item_name, outcome_from_record, nearest_bin, YAW_PROGI, PITCH_PROGI)
from .vocab import ItemVocab, MODES, MODE_UNKNOWN


def _wrap_deg(d):
    return (float(d) + 180.0) % 360.0 - 180.0


def _opp_hp_reliable(seg_ticks, opp_name):
    vals = []
    for t in seg_ticks:
        o = _pick_opponent(t, opp_name)
        if o is not None and o.get("hp") is not None:
            vals.append(float(o["hp"]))
    return bool(vals) and max(vals) <= 20.5 and min(vals) >= -0.1


def _neutral_opp():
    return dict(pos=[0.0, 0.0, 0.0], vel=[0.0, 0.0, 0.0], yaw=0.0, pitch=0.0, hp=20.0, hurt=0, onground=True,
                sprint=False, sneak=False, using=False, blocking=False, useticks=0, fire=0, onfire=False,
                main=-1, off=-1)


def flip_ticks(seg_ticks, meta, hp_reliable):
    """Rewrite ticks so the observed opponent becomes `self` and the recorded self becomes `near[0]`.

    Returns (flipped_ticks, visible).  Invisible ticks keep the last observed opponent snapshot (held) and are
    flagged visible=False; the caller masks them out of the loss.
    """
    self_name = meta.get("self") or ""
    opp_name = meta.get("opponent")
    if opp_name in (None, "", "unknown"):
        opp_name = None
    out = []
    visible = np.zeros(len(seg_ticks), bool)
    last = None
    using_run = 0
    for i, t in enumerate(seg_ticks):
        o = _pick_opponent(t, opp_name)
        p, inv = t["p"], t["inv"]
        if o is not None:
            visible[i] = True
            using_run = using_run + 1 if bool(o.get("using")) else 0
            hp = float(o["hp"]) if (hp_reliable and o.get("hp") is not None) else 20.0
            last = dict(pos=list(o["pos"]), vel=list(o.get("vel", [0.0, 0.0, 0.0])), yaw=float(o.get("yaw", 0.0)),
                        pitch=float(o.get("pitch", 0.0)), hp=hp, hurt=int(o.get("hurt", 0) or 0),
                        onground=bool(o.get("onground")), sprint=bool(o.get("sprint")), sneak=bool(o.get("sneak")),
                        using=bool(o.get("using")), blocking=bool(o.get("blocking")), useticks=using_run,
                        fire=int(o.get("fire", 0) or 0), onfire=bool(o.get("onfire")),
                        main=o.get("main", -1), off=o.get("off", -1))
        snap = last if last is not None else _neutral_opp()
        # opponent inventory is unknown: only the two visible hands are packed (main hand in hotbar slot 0)
        ids, cnt, dmg = [-1] * 41, [0] * 41, [0] * 41
        if snap["main"] is not None and snap["main"] >= 0:
            ids[0] = int(snap["main"])
            cnt[0] = 1
        if snap["off"] is not None and snap["off"] >= 0:
            ids[36] = int(snap["off"])
            cnt[36] = 1
        fp = dict(pos=snap["pos"], vel=snap["vel"], yaw=snap["yaw"], pitch=snap["pitch"], hp=snap["hp"], abs=0.0,
                  food=20, sat=5.0, atkbar=1.0, hurt=snap["hurt"], onground=snap["onground"], sprint=snap["sprint"],
                  sneak=snap["sneak"], using=snap["using"], useticks=snap["useticks"], hand=0,
                  blocking=snap["blocking"], fire=snap["fire"], lava=False, onfire=snap["onfire"], water=False,
                  swim=False, air=300, fx=[])
        held = inv["ids"][inv["sel"]] if inv.get("ids") and inv.get("sel") is not None else None
        off = inv["ids"][36] if inv.get("ids") and len(inv["ids"]) > 36 else None
        near = [dict(name=self_name, pos=list(p["pos"]), vel=list(p.get("vel", [0.0, 0.0, 0.0])),
                     yaw=float(p.get("yaw", 0.0)), pitch=float(p.get("pitch", 0.0)),
                     onground=bool(p.get("onground")), sprint=bool(p.get("sprint")), sneak=bool(p.get("sneak")),
                     using=bool(p.get("using")), blocking=bool(p.get("blocking")), hurt=int(p.get("hurt", 0) or 0),
                     hp=float(p.get("hp", 20.0)), main=held if held is not None else -1,
                     off=off if off is not None else -1, fire=int(p.get("fire", 0) or 0),
                     onfire=bool(p.get("onfire")))]
        out.append(dict(t=t.get("t", i), ts=t.get("ts", 0), ping=0, p=fp,
                        inv=dict(ids=ids, cnt=cnt, dmg=dmg, sel=0),
                        ui=dict(screen="none", cursor_id=-1, cursor_cnt=0), near=near))
    return out, visible


def convert_record_opponent(path, meta, ticks, end, items_reg, effects_reg, vocab, include_env=False, min_len=40,
                            mode_id=1, min_visible=None):
    """Split one recording like convert_record, then emit the opponent-perspective version of every match."""
    self_name = meta.get("self") or ""
    opp_name = meta.get("opponent")
    if opp_name in (None, "", "unknown"):
        opp_name = None
    segs = find_segments(ticks, self_name, min_len=min_len)
    if not segs:
        return []
    if min_visible is None:
        min_visible = min_len
    value = outcome_from_record(meta, ticks, end)
    fmeta = dict(meta)
    fmeta["self"] = opp_name or ""
    fmeta["opponent"] = self_name
    out = []
    for a, b in segs:
        seg_ticks = ticks[a:b]
        m = b - a
        hp_rel = _opp_hp_reliable(seg_ticks, opp_name)
        flipped, visible = flip_ticks(seg_ticks, meta, hp_rel)
        state = build_state(flipped, fmeta, items_reg, effects_reg, vocab, include_env=include_env)
        item_ids, item_nums = build_items(flipped, fmeta, items_reg, vocab)
        actions = np.full((m, 10), -1, np.int16)
        aux = np.zeros((m, 2), np.float32)
        for i in range(m - 1):
            if not (visible[i] and visible[i + 1]):
                continue
            o0 = _pick_opponent(seg_ticks[i], opp_name)
            o1 = _pick_opponent(seg_ticks[i + 1], opp_name)
            dyaw = _wrap_deg(float(o1.get("yaw", 0.0)) - float(o0.get("yaw", 0.0)))
            dpitch = float(o1.get("pitch", 0.0)) - float(o0.get("pitch", 0.0))
            row = actions[i]
            row[4] = int(bool(o1.get("sneak")))                        # sneak flag (key == flag for humans)
            row[5] = nearest_bin(dyaw, YAW_PROGI)
            row[6] = nearest_bin(dpitch, PITCH_PROGI)
            u0 = bool(o0.get("using")) or bool(o0.get("blocking"))
            u1 = bool(o1.get("using")) or bool(o1.get("blocking"))
            row[8] = 1 if (u1 and not u0) else (2 if (u0 and not u1) else 0)
            aux[i, 0] = np.clip(dyaw / 45.0, -1.0, 1.0)
            aux[i, 1] = np.clip(dpitch / 20.0, -1.0, 1.0)
        valid = visible & np.isfinite(state).all(1)
        if int(valid.sum()) < min_visible:
            continue
        out.append(dict(
            state=state, item_ids=item_ids, item_nums=item_nums,
            event_ids=np.zeros((m, 4), np.int32), event_ages=np.zeros((m, 4), np.float32),
            actions=actions, aux=aux, seg=np.zeros(m, np.int32), tick=np.arange(m, dtype=np.int32),
            mode=np.full(m, mode_id, np.int8), valid=valid, value=np.full(m, -value, np.float32),
        ))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=r"D:\.minecraft\versions\1.21.11-Fabric\pvprecorder\records",
                    help="recording directory, or comma-separated directories (human duels only, no records_bot1)")
    ap.add_argument("--registries", default=r"D:\.minecraft\versions\1.21.11-Fabric\pvprecorder\registries.json")
    ap.add_argument("--out", default="recordings/seq/opponent_20261221",
                    help="output folder for opponent-perspective npz (must stay separate from all_* snapshots)")
    ap.add_argument("--vocab", default="recordings/seq/all_20261221b/vocab.json",
                    help="item vocabulary of the matching human snapshot (keeps item ids identical)")
    ap.add_argument("--mode", default="all", help="shield_axe / sword / buhc / all")
    ap.add_argument("--include-env", action="store_true")
    ap.add_argument("--min-len", type=int, default=40)
    ap.add_argument("--min-visible", type=int, default=0, help="min opponent-visible ticks per match (0=min-len)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    if out_dir.name.startswith("all_"):
        raise SystemExit("opponent dataset must live in its own folder, not in an all_* snapshot")
    reg = json.loads(Path(args.registries).read_text(encoding="utf-8"))
    items_reg, effects_reg = reg.get("items", {}), reg.get("effects", {})
    vocab = ItemVocab.load(args.vocab) if args.vocab and Path(args.vocab).exists() else ItemVocab()
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab.save(out_dir / "vocab.json")

    files = []
    for d in (x.strip() for x in args.records.split(",") if x.strip()):
        files.extend(glob.glob(str(Path(d) / "*.jsonl.gz")))
    files = sorted(files)

    from .recorder_dataset import classify_kit
    summary, skipped = [], []
    label_cov = Counter()
    total_ticks = total_valid = n_kept = 0
    for path in files:                               # stream one recording at a time (low memory)
        try:
            meta, ticks, end = load_record(path)
        except Exception as e:
            skipped.append((path, f"unreadable: {type(e).__name__}"))
            continue
        if not ticks:
            skipped.append((path, "no ticks"))
            continue
        inv_names = {_item_name(items_reg, int(x)) for x in ticks[0]["inv"]["ids"] if x is not None and x >= 0}
        inv_names.discard(None)
        kit = meta.get("mode")
        if kit is None or kit not in MODES:
            kit = classify_kit(inv_names)
        if args.mode != "all" and kit != args.mode:
            skipped.append((path, f"kit={kit}"))
            continue
        n_kept += 1
        mode_id = MODES.index(kit) if kit in MODES else MODE_UNKNOWN
        matches = convert_record_opponent(path, meta, ticks, end, items_reg, effects_reg, vocab,
                                          include_env=args.include_env, min_len=args.min_len,
                                          mode_id=mode_id, min_visible=(args.min_visible or None))
        if not matches:
            skipped.append((path, "no usable opponent segment"))
            continue
        stem = Path(path).name[:-len(".jsonl.gz")] if Path(path).name.endswith(".jsonl.gz") else Path(path).stem
        for k, m in enumerate(matches):
            name = f"{stem}.npz" if len(matches) == 1 else f"{stem}_m{k + 1:02d}.npz"
            np.savez_compressed(out_dir / name, **m)
            n = len(m["seg"])
            nv = int(m["valid"].sum())
            total_ticks += n
            total_valid += nv
            for h in range(10):
                label_cov[h] += int((m["actions"][:, h] >= 0).sum())
            summary.append(dict(
                file=name, source_record=Path(path).name, source=meta.get("source"), server=meta.get("server"),
                kit=kit, opponent=meta.get("opponent"), self=meta.get("self"),
                match_index=k + 1, matches_in_source=len(matches),
                ticks=int(n), valid=int(nv), visible_frac=round(nv / max(n, 1), 3),
                value=float(m["value"][0]) if len(m["value"]) else 0.0,
            ))
        print(f"[ok] {stem}: {len(matches)} opponent match(es) -> "
              + ", ".join(f"{s['ticks']}t/{s['valid']}v" for s in summary[-len(matches):]), flush=True)

    heads = ["move", "jump", "sprint", "attack", "sneak", "yaw", "pitch", "slot", "right", "inv_move"]
    (out_dir / "summary.json").write_text(json.dumps(dict(
        perspective="opponent", mode=args.mode, include_env=args.include_env, min_len=args.min_len,
        files=len(summary), source_recordings=n_kept,
        total_ticks=total_ticks, valid_ticks=total_valid,
        labelled_ticks={h: int(label_cov[i]) for i, h in enumerate(heads)},
        matches=summary,
    ), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nconverted {n_kept} recording(s) -> {len(summary)} opponent match file(s), "
          f"{total_ticks} ticks ({total_valid} valid) -> {out_dir}")
    print("labelled ticks per head:", {h: int(label_cov[i]) for i, h in enumerate(heads)})
    if skipped:
        c = Counter(reason.split(":")[0] if reason.startswith("unreadable") else reason for _, reason in skipped)
        print("skipped:", dict(c))


if __name__ == "__main__":
    main()
