"""Audit axe shield-stun observability: raw recordings, converted dataset and policy behaviour.

Shield stun in 1.21.11: an axe hit on a raised shield clears the victim's active item and starts a 5 s
(100 tick) shield cooldown (BlocksAttacksComponent.applyShieldCooldown -> clearActiveItem).  On the victim's
client that shows up as blocking 1 -> 0 and using 1 -> 0 while the right button stays held; the client may
keep "using" true as a prediction while the server refuses the use until the cooldown expires, but blocking
stays 0.  For the attacker, the opponent's synced blocking/using flags drop at the same tick.

  python -m seq.audit_stun --raw
  python -m seq.audit_stun --data recordings/seq/all_20261225
  python -m seq.audit_stun --data recordings/seq/all_20261225 --model runs/seq_all_M4_v17.pt
"""
import argparse
import glob
import gzip
import json
import os
from collections import Counter

import numpy as np

REC_DIRS = [r"D:\.minecraft\versions\1.21.11-Fabric\pvprecorder\records",
            r"D:\.minecraft\versions\1.21.11-Fabric\pvprecorder\records_bot1"]
REGISTRIES = r"D:\.minecraft\versions\1.21.11-Fabric\pvprecorder\registries.json"

# state offsets (see seq.features.STATE_GROUPS / seq.recorder_dataset._OFF)
STUN_OFF = 532          # appended group: self_cd, opp_cd, opp_blocking, opp_using
IDX_ATKBAR, IDX_DIST = 3, 21
IDX_MY_AXE = 42         # weapons block (41..46): my sword/axe/other
IDX_USING, IDX_BLOCKING = 61, 63


def _names():
    reg = json.loads(open(REGISTRIES, encoding="utf-8").read())["items"]
    return reg


def _iname(reg, rid):
    if rid is None or rid < 0:
        return None
    n = reg.get(str(rid))
    return n.replace("minecraft:", "") if n else None


def audit_raw(limit=0):
    reg = _names()
    files = []
    for d in REC_DIRS:
        files.extend(sorted(glob.glob(os.path.join(d, "*shield_axe*.jsonl.gz"))))
    if limit:
        files = files[:limit]
    pkeys, nkeys, ikeys = Counter(), Counter(), Counter()
    st = Counter()
    dur_self, dur_opp, reblock = [], [], []
    ticks_total = 0
    for f in files:
        ticks = []
        try:
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for line in fh:
                    o = json.loads(line)
                    if "t" in o:
                        ticks.append(o)
        except Exception:
            continue
        n = len(ticks)
        if n < 40:
            continue
        for t in ticks:
            pkeys.update(t["p"].keys())
            ikeys.update(t["in"].keys())
            for q in (t.get("near") or [])[:1]:
                nkeys.update(q.keys())
        ticks_total += n
        sb = np.array([bool(t["p"]["blocking"]) for t in ticks])
        su = np.array([bool(t["p"]["using"]) for t in ticks])
        ruse = np.array([bool(t["in"].get("use")) for t in ticks])
        rcl = np.array([bool(t["in"].get("use_click")) for t in ticks])
        atk_click = np.array([bool(t["in"].get("atk_click")) or
                              any(e[1] == 0 and e[2] == 1 for e in (t.get("mouse") or []))
                              for t in ticks])
        atk = np.array([bool(t["in"].get("atk")) for t in ticks])
        edge = (atk & np.r_[False, ~atk[:-1]]) | atk_click
        held = [_iname(reg, t["inv"]["ids"][t["inv"]["sel"]]) for t in ticks]
        off = [_iname(reg, t["inv"]["ids"][36]) for t in ticks]
        axe = np.array([h is not None and h.endswith("_axe") for h in held])
        shield = np.array([h == "shield" or o == "shield" for h, o in zip(held, off)])
        sel = np.array([t["inv"]["sel"] for t in ticks])
        ui = np.array([t.get("ui", {}).get("screen", "none") != "none" for t in ticks])
        ob = np.zeros(n, bool)
        ou = np.zeros(n, bool)
        dist = np.full(n, 99.0)
        for i, t in enumerate(ticks):
            near = t.get("near") or []
            if near:
                ob[i] = bool(near[0].get("blocking"))
                ou[i] = bool(near[0].get("using"))
                dist[i] = float(near[0].get("dist", 99.0))
        st["self_block_ticks"] += int(sb.sum())
        st["opp_block_ticks"] += int(ob.sum())
        st["opp_use_ticks"] += int(ou.sum())
        st["ticks_with_scd"] += sum("scd" in t["p"] for t in ticks)
        st["opp_axe_press_on_block"] += int((edge & axe & ob).sum())
        for i in range(1, n):
            # self stun signature: blocking 1 -> 0, using 0, right button still held, shield in hand, same slot
            if sb[i - 1] and not sb[i] and not su[i] and ruse[i] and shield[i] and sel[i] == sel[i - 1] and not ui[i]:
                st["self_stun_events"] += 1
                k = i
                while k < n and not sb[k] and shield[k] and sel[k] == sel[i]:
                    k += 1
                dur_self.append(k - i)
                if k < n and sb[k]:
                    reblock.append(k - i)
                # fast re-press while the cooldown is still running: the client shows using but never blocks
                j = i
                while j < min(n, i + 80) and not rcl[j]:
                    j += 1
                if j < min(n, i + 80):
                    st["fast_repress"] += 1
                    if not sb[min(n - 1, j + 30)]:
                        st["fast_repress_no_block"] += 1
            # opponent stun: blocking 1 -> 0 with using 0 right after our axe attack edge
            if i > 0 and ob[i - 1] and not ob[i] and not ou[i] and (off[i] == "shield" or held[i] == "shield"):
                hit = any(edge[k] and axe[k] and dist[k] <= 4.5 for k in (i - 1, i) if k >= 0)
                if hit:
                    st["opp_stun_events"] += 1
                    k = i
                    while k < n and not ob[k] and (off[k] == "shield" or held[k] == "shield"):
                        k += 1
                    dur_opp.append(k - i)
        # confirmed stun: blocking drop within 3 ticks of our axe press
        for i in np.flatnonzero(edge & axe & ob):
            w = range(i + 1, min(n, i + 4))
            if any(ob[j - 1] and not ob[j] and not ou[j] for j in w if j > 0):
                st["opp_axe_press_confirmed_stun"] += 1
    out = dict(recordings=len(files), ticks=ticks_total,
               p_keys=sorted(pkeys), near_keys=sorted(nkeys), in_keys=sorted(ikeys),
               counts=dict(st))
    for name, arr in (("self_stun_duration", dur_self), ("opp_stun_duration", dur_opp),
                      ("self_reblock_delay", reblock)):
        a = np.array(arr, float)
        out[name] = dict(n=len(a), median=float(np.median(a)) if len(a) else None,
                         p10=float(np.percentile(a, 10)) if len(a) else None,
                         p90=float(np.percentile(a, 90)) if len(a) else None)
    return out


def audit_data(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
    summary = json.loads(open(os.path.join(data_dir, "summary.json"), encoding="utf-8").read())
    kit = {m["file"]: m["kit"] for m in summary["matches"]}
    n = 0
    stun_rows = []
    opp_block_eps = 0
    self_cd_eps = 0
    for f in files:
        d = np.load(f, allow_pickle=True)
        s = d["state"]
        if s.shape[1] <= STUN_OFF:
            n += len(s)
            continue
        st = s[:, STUN_OFF:STUN_OFF + 4]
        n += len(s)
        stun_rows.append(st)
        if (st[:, 2] > 0.5).any():
            opp_block_eps += 1
        if (st[:, 0] > 0.02).any():
            self_cd_eps += 1
    if not stun_rows:
        return dict(files=len(files), ticks=n, state_dim=int(s.shape[1]), has_stun=False)
    a = np.concatenate(stun_rows, 0)
    return dict(files=len(files), ticks=n, state_dim=int(s.shape[1]), has_stun=True,
                self_cd_ticks=int((a[:, 0] > 0.02).sum()), self_cd_max=float(a[:, 0].max()),
                opp_cd_ticks=int((a[:, 1] > 0.02).sum()), opp_cd_max=float(a[:, 1].max()),
                opp_blocking_ticks=int((a[:, 2] > 0.5).sum()), opp_using_ticks=int((a[:, 3] > 0.5).sum()),
                episodes_with_opp_block=opp_block_eps, episodes_with_self_stun=self_cd_eps)


def eval_model(ckpt, data_dir, device="cuda", max_eps=0, chunk=256, batch=4):
    """Condition action statistics on stun-relevant state masks over shield-axe validation episodes."""
    import torch
    from .model import SeqPolicyNet
    from .sampler import collate_chunks, episodes_of
    from .train_bc import load_npz, split_episodes
    from .eval_compare import val_chunks

    data, files = load_npz(os.path.join(data_dir, "*.npz"))
    device = torch.device(device)
    eps = episodes_of(data["seg"])
    _, val_ids = split_episodes(data, 0.15, 0)
    sa = [i for i in val_ids if int(data["mode"][eps[i][0]]) == 1]
    if max_eps:
        sa = sa[:max_eps]
    net, _ = SeqPolicyNet.from_checkpoint(ckpt, map_location="cpu")
    net.to(device).eval()
    sd = net.cfg.state_dim
    chunks = val_chunks(data, sa, chunk, net.cfg.window)
    rec = []
    with torch.no_grad():
        for i in range(0, len(chunks), batch):
            b = collate_chunks(data, chunks[i:i + batch], device=device)
            x = b["state"]
            if x.shape[-1] > sd:
                x = x[..., :sd]
            elif x.shape[-1] < sd:
                x = torch.nn.functional.pad(x, (0, sd - x.shape[-1]))
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, _ = net(x, b["item_ids"], b["item_nums"], b["prev_action"], b["event_ids"],
                                b["event_ages"], seg=b["seg"], valid=b["valid"], tick=b.get("tick"),
                                delay=b.get("delay"))
            parts = net.split_heads(logits.float())
            m = b["loss_mask"].cpu().numpy()
            state = b["state"].cpu().numpy()
            act = b["actions"].cpu().numpy()
            probs = {h: torch.softmax(parts[h], -1).cpu().numpy() for h in (3, 7, 8)}
            arg = {h: parts[h].argmax(-1).cpu().numpy() for h in (3, 7, 8)}
            for bi in range(m.shape[0]):
                mm = m[bi] & (act[bi, :, 3] >= 0)
                if not mm.any():
                    continue
                rec.append(dict(st=state[bi][mm], act=act[bi][mm],
                                p_atk=probs[3][bi][mm][:, 1], a_atk=arg[3][bi][mm],
                                p_right=probs[8][bi][mm], a_right=arg[8][bi][mm],
                                p_slot=probs[7][bi][mm], a_slot=arg[7][bi][mm]))
    if not rec:
        return dict(episodes=0)
    st = np.concatenate([r["st"] for r in rec], 0)
    act = np.concatenate([r["act"] for r in rec], 0)
    p_atk = np.concatenate([r["p_atk"] for r in rec], 0)
    p_right = np.concatenate([r["p_right"] for r in rec], 0)
    a_slot = np.concatenate([r["a_slot"] for r in rec], 0)
    a_right = np.concatenate([r["a_right"] for r in rec], 0)
    if st.shape[1] <= STUN_OFF:
        return dict(episodes=len(sa), ticks=int(len(st)), has_stun=False)
    s_cd, o_cd, o_blk, o_use = st[:, STUN_OFF], st[:, STUN_OFF + 1], st[:, STUN_OFF + 2], st[:, STUN_OFF + 3]
    axe = st[:, IDX_MY_AXE] > 0.5
    using = st[:, IDX_USING] > 0.5
    atkbar = st[:, IDX_ATKBAR]
    dist = st[:, IDX_DIST] * 10.0
    close = dist <= 3.5
    out = dict(episodes=len(sa), ticks=int(len(st)))
    # 1) stun opportunity: opponent is blocking, we hold the axe, in reach, charged, not using an item
    opp_mask = (o_blk > 0.5) & close & axe & (atkbar >= 0.9) & ~using
    out["stun_opportunity_ticks"] = int(opp_mask.sum())
    if opp_mask.any():
        out["stun_opportunity"] = dict(
            human_attack_rate=float((act[opp_mask, 3] == 1).mean()),
            model_attack_prob=float(p_atk[opp_mask].mean()),
            model_attack_rate=float(np.mean(p_atk[opp_mask] > 0.5)))
    # 2) opponent stunned (free hit window): opp cooldown running, in reach, not using
    ocd_mask = (o_cd > 0.02) & close & ~using
    out["opp_stunned_ticks"] = int(ocd_mask.sum())
    if ocd_mask.any():
        out["opp_stunned"] = dict(
            human_attack_rate=float((act[ocd_mask, 3] == 1).mean()),
            model_attack_prob=float(p_atk[ocd_mask].mean()),
            model_attack_rate=float(np.mean(p_atk[ocd_mask] > 0.5)))
    # 3) self stunned: our shield is on cooldown; a right-button press is wasted until the cooldown ends
    scd_mask = s_cd > 0.05
    out["self_stunned_ticks"] = int(scd_mask.sum())
    if scd_mask.any():
        out["self_stunned"] = dict(
            human_right_press_rate=float((act[scd_mask, 8] == 1).mean()),
            human_right_keep_rate=float((act[scd_mask, 8] == 0).mean()),
            model_right_press_rate=float(np.mean(a_right[scd_mask] == 1)),
            model_p_right_press=float(p_right[scd_mask][:, 1].mean()))
    # 4) normal (no stun) shield-up ticks for reference
    norm = (o_blk > 0.5) & ~(o_cd > 0.02)
    out["opp_blocking_ticks"] = int(norm.sum())
    if norm.any():
        out["opp_blocking_all"] = dict(
            human_attack_rate=float((act[norm, 3] == 1).mean()),
            model_attack_prob=float(p_atk[norm].mean()),
            model_attack_rate=float(np.mean(p_atk[norm] > 0.5)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true", help="audit raw pvprecorder shield-axe recordings")
    ap.add_argument("--raw-limit", type=int, default=0)
    ap.add_argument("--data", default="", help="converted snapshot directory")
    ap.add_argument("--model", default="", help="checkpoint to probe on stun-conditioned states")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-eps", type=int, default=0)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    report = {}
    if args.raw:
        report["raw"] = audit_raw(args.raw_limit)
        print(json.dumps(report["raw"], ensure_ascii=False, indent=1))
    if args.data:
        report["data"] = audit_data(args.data)
        print("data:", json.dumps(report["data"], ensure_ascii=False))
    if args.model and args.data:
        report["model"] = eval_model(args.model, args.data, device=args.device, max_eps=args.max_eps)
        print("model:", json.dumps(report["model"], ensure_ascii=False, indent=1))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
