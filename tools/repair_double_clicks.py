"""Backfill sub-tick double-click attacks into old pvprecorder recordings.

Old (v1 tick-only) recordings cannot see two clicks that both land inside one 50 ms tick:
`in.atk_click` is a boolean sampled at the end of the tick.  A double-click shield-break
("stun") can be recognized indirectly:

  * an axe attack was processed (recorded atk_click, or an otherwise unexplained attack
    cooldown reset = a hidden click),
  * the opponent was blocking with a shield and the shield breaks within the next ticks,
  * the opponent is launched upward right after the shield break (the "stun" hit).

For each detected attack tick the tick gets a `mouse` event stream compatible with the
new mod: two press/release pairs, 4 ms between presses, 2 ms per click.  The original
timing inside the tick is not recoverable, so those timestamps are explicitly synthetic;
the file and the tick carry a `repair` marker.  Originals are backed up before patching.

Usage:
  python repair_double_clicks.py            # dry run: report only
  python repair_double_clicks.py --apply    # patch files in place (with backup)
"""
import argparse
import datetime
import gzip
import json
import os
import shutil
import sys

sys.stdout.reconfigure(encoding="utf-8")

RECORDS_DIR = r"D:\.minecraft\versions\1.21.11-Fabric\pvprecorder\records"
REGISTRIES = r"D:\.minecraft\versions\1.21.11-Fabric\pvprecorder\registries.json"
BACKUP_DIR = r"D:\.minecraft\versions\1.21.11-Fabric\pvprecorder\records_backup_pre_repair"
REPORT = r"D:\.minecraft\versions\1.21.11-Fabric\pvprecorder\double_click_repairs.json"
TZ = datetime.timezone(datetime.timedelta(hours=8))

# synthetic click layout at the attack tick, microseconds before the tick-end sample
CLICK_LAYOUT = [
    (-6000, 1),
    (-4000, 0),
    (-2000, 1),
    (0, 0),
]


def local_time(ms):
    return datetime.datetime.fromtimestamp(ms / 1000, TZ).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def is_axe(item_id, items):
    return "axe" in items.get(str(item_id), "")


def load(path):
    lines = []
    with gzip.open(path, "rt", encoding="utf-8") as g:
        for line in g:
            if line.strip():
                lines.append(json.loads(line))
    return lines


def detect(lines, items):
    meta = next((o for o in lines if o.get("type") == "meta"), None)
    ticks = [o for o in lines if "t" in o]
    end = next((o for o in lines if o.get("type") == "end"), None)
    if meta is None or end is None or not ticks:
        return None
    if any("mouse" in t for t in ticks) or meta.get("repair_version"):
        return None
    by_tick = {t["t"]: t for t in ticks}
    attack = {}  # tick -> 'click' | 'hidden'
    for i, t in enumerate(ticks):
        if t["in"].get("atk_click"):
            attack[t["t"]] = "click"
        elif i > 0 and t["p"]["atkbar"] <= 0.13 and ticks[i - 1]["p"]["atkbar"] > 0.5:
            attack[t["t"]] = "hidden"

    events = []
    for i in range(1, len(ticks) - 2):
        prev_t, cur_t = ticks[i - 1], ticks[i]
        pn = (prev_t.get("near") or [{}])[0]
        cn = (cur_t.get("near") or [{}])[0]
        if not (pn.get("blocking") is True and cn.get("blocking") is False):
            continue
        if items.get(str(cn.get("off")), "") != "minecraft:shield":
            continue
        y0 = (cn.get("pos") or [0, 0, 0])[1]
        y2 = (((ticks[i + 2].get("near") or [{}])[0].get("pos")) or [0, 0, 0])[1]
        launched = (y2 - y0) >= 0.15
        if not launched:
            continue
        # exclude plain jumps: the victim must be grounded just before the break and then airborne
        before_ground = any(
            (((by_tick.get(x) or {}).get("near") or [{}])[0].get("onground") is True)
            for x in range(cur_t["t"] - 2, cur_t["t"])
        )
        after_air = any(
            (((by_tick.get(x) or {}).get("near") or [{}])[0].get("onground") is False)
            for x in range(cur_t["t"], min(cur_t["t"] + 3, ticks[-1]["t"] + 1))
        )
        if not (before_ground and after_air):
            continue
        # attack tick within [T-2, T] while holding an axe, opponent in reach & blocking.
        # Prefer the latest attack: it is the one closest to the observed break/launch.
        candidates = []
        for a_tick in range(cur_t["t"] - 2, cur_t["t"] + 1):
            at = by_tick.get(a_tick)
            if at is None or a_tick not in attack:
                continue
            an = (at.get("near") or [{}])[0]
            sel = at["inv"]["sel"]
            held_id = at["inv"]["ids"][sel]
            if not is_axe(held_id, items):
                continue
            dist = an.get("dist")
            if dist is None or dist > 4.2:
                continue
            blocking = any(
                (((by_tick.get(x) or {}).get("near") or [{}])[0].get("blocking") is True)
                for x in range(a_tick, cur_t["t"] + 1)
            )
            if not blocking:
                continue
            candidates.append((a_tick, at, held_id, dist))
        if not candidates:
            continue
        a_tick, at, held_id, dist = candidates[-1]
        events.append({
            "attack_tick": a_tick,
            "drop_tick": cur_t["t"],
            "wall": local_time(at["ts"]),
            "attack_source": attack[a_tick],
            "held": items.get(str(held_id), "").replace("minecraft:", ""),
            "distance": dist,
            "y_rise": round(y2 - y0, 3),
        })
    # de-dup by attack tick (one tick can only be repaired once)
    seen = set()
    uniq = []
    for e in events:
        key = e["attack_tick"]
        if key not in seen:
            seen.add(key)
            uniq.append(e)
    return {"meta": meta, "ticks": ticks, "end": end, "events": uniq, "by_tick": by_tick}


def repair_tick(t, meta, event):
    end_us = (t["ts"] - meta["started_at_ms"]) * 1000
    mouse = []
    for off, action in CLICK_LAYOUT:
        mouse.append([max(0, end_us + off), 0, action])
    t["mouse"] = mouse
    t["repair"] = {
        "double_click_shield_break": True,
        "inferred": True,
        "note": "synthetic click timestamps: two 2-6ms clicks, 4ms between presses",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="patch recordings in place (backs up first)")
    args = ap.parse_args()
    with open(REGISTRIES, encoding="utf-8") as f:
        items = json.load(f)["items"]

    files = sorted(f for f in os.listdir(RECORDS_DIR) if f.endswith(".jsonl.gz"))
    total = []
    for name in files:
        path = os.path.join(RECORDS_DIR, name)
        try:
            lines = load(path)
        except Exception as e:
            print(f"[skip] {name}: not a complete gzip ({type(e).__name__})")
            continue
        info = detect(lines, items)
        if info is None:
            continue
        if not info["events"]:
            continue
        for e in info["events"]:
            e["file"] = name
            e["opponent"] = info["meta"].get("opponent")
            e["mode"] = info["meta"].get("mode")
        total.extend(info["events"])
        print(f"{name}: {len(info['events'])} inferred double-click shield-break(s)")
        for e in info["events"]:
            print(f"  {e['wall']} tick={e['attack_tick']} drop={e['drop_tick']} "
                  f"source={e['attack_source']} held={e['held']} dist={e['distance']} y_rise={e['y_rise']}")
        if args.apply:
            os.makedirs(BACKUP_DIR, exist_ok=True)
            backup = os.path.join(BACKUP_DIR, name)
            if not os.path.exists(backup):
                shutil.copy2(path, backup)
            info["meta"]["repair_version"] = 1
            info["meta"]["repair_note"] = (
                "inferred double-click shield-break attacks backfilled as synthetic mouse events; "
                "originals in records_backup_pre_repair"
            )
            for e in info["events"]:
                repair_tick(info["by_tick"][e["attack_tick"]], info["meta"], e)
            tmp = path + ".tmp"
            with gzip.open(tmp, "wt", encoding="utf-8") as g:
                for o in lines:
                    g.write(json.dumps(o, ensure_ascii=False, separators=(",", ":")) + "\n")
            os.replace(tmp, path)

    print(f"\nTOTAL: {len(total)} inferred double-click shield-break event(s)")
    if args.apply:
        report = {
            "generated_at": local_time(datetime.datetime.now(TZ).timestamp() * 1000),
            "criterion": "axe attack + opponent shield drop + upward launch (stun); tick-resolution inference",
            "click_layout_us_rel_tick_end": CLICK_LAYOUT,
            "events": total,
        }
        with open(REPORT, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"report: {REPORT}")
        print(f"backup: {BACKUP_DIR}")


if __name__ == "__main__":
    main()
