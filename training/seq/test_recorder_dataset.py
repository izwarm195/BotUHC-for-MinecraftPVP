"""Unit tests for the pvprecorder -> seq dataset converter.

Run from training/:  python -m seq.test_recorder_dataset
"""
import numpy as np

from .features import STATE_DIM, STATE_GROUPS
from .vocab import ItemVocab, N_SLOTS, ITEM_NUM_DIM, MODES, SLOT_OPP_MAIN, SLOT_OPP_OFF, SLOT_OFFHAND
from .recorder_dataset import (classify_kit, find_segments, encode_raw_actions, convert_record,
                               build_state, build_items, inv_move_labels, NEUTRAL_ACTION,
                               YAW_PROGI, PITCH_PROGI, ENV_GROUPS, _OFF, _pick_opponent)
from .vocab import encode_inv_move


def _tick(t, sel=0, hp=20.0, opp=True, ui="none", **inp):
    base_in = dict(f=False, b=False, l=False, r=False, jump=False, sprint=False, sneak=False, atk=False,
                   use=False, atk_click=False, use_click=False, sel=sel, yaw=0.0, pitch=0.0, dyaw=0.0, dpitch=0.0)
    base_in.update(inp)
    inv = dict(ids=[939, 936, 894, 1339, -1, -1, -1, -1, 895] + [-1] * 27 + [1295, 970, 971, 972, 973],
               cnt=[1, 1, 1, 1, 0, 0, 0, 0, 5] + [0] * 27 + [1, 1, 1, 1, 1], dmg=[0] * 41, sel=sel)
    near = []
    if opp:
        near = [dict(name="Foe", pos=[1.0, 0.0, 0.0], vel=[0.0, 0.0, 0.0], yaw=180.0, pitch=0.0, dist=1.0,
                     onground=True, sprint=False, sneak=False, using=False, blocking=False, hurt=0, hp=20.0,
                     main=936, off=1295)]
    return dict(t=0, ts=0, p=dict(pos=[0.0, 0.0, 0.0], vel=[0.0, 0.0, 0.0], yaw=0.0, pitch=0.0, hp=hp, abs=0.0,
                                  food=20, sat=5.0, atkbar=1.0, hurt=0, onground=True, sprint=False, sneak=False,
                                  using=False, useticks=0, hand=0, blocking=False, fire=0, lava=False, onfire=False,
                                  water=False, swim=False, air=300, fx=[]),
                inv=inv, ui=dict(screen=ui, cursor_id=-1, cursor_cnt=0), **{"in": base_in}, near=near)


def test_classify_kit():
    sa = {"diamond_axe", "diamond_sword", "shield", "bow", "arrow"}
    assert classify_kit(sa) == "shield_axe"
    assert classify_kit(sa | {"lava_bucket"}) == "buhc"
    assert classify_kit({"diamond_sword", "bow"}) == "sword"
    assert classify_kit({"diamond_sword", "potion"}) is None
    assert classify_kit({"mace"}) == "mace"
    print("classify_kit ok")


def test_find_segments():
    # mcbi style: 比赛开始 ... 比赛结束 + trailing ticks
    ticks = [_tick(i) for i in range(10)]
    ticks[0]["chat"] = ["−−−−−−   比赛开始!   −−−−−−"]
    ticks[6]["chat"] = ["−−−−−−   比赛结束   −−−−−−"]
    segs = find_segments(ticks, "me", min_len=2)
    assert segs == [(0, 6)], segs
    # mcbi team duel style: 团队决斗开始 ... 团队决斗结束
    ticks = [_tick(i) for i in range(10)]
    ticks[1]["chat"] = ["−−−−−−   团队决斗开始!   −−−−−−"]
    ticks[2]["chat"] = ["队伍1: me的队伍 (1人)"]
    ticks[7]["chat"] = ["−−−−−−   团队决斗结束   −−−−−−"]
    segs = find_segments(ticks, "me", min_len=2)
    assert segs == [(1, 7)], segs
    # cntier style: round starts, self ready, round summary, next round, score
    ticks = [_tick(i) for i in range(20)]
    ticks[2]["chat"] = ["✉ Round 2 starts!"]
    ticks[5]["chat"] = ["✔ Foe is ready"]
    ticks[7]["chat"] = ["✔ me is ready"]
    ticks[12]["chat"] = ["Round 2 [View inventory]"]
    ticks[14]["chat"] = ["✉ Round 3 starts!"]
    ticks[16]["chat"] = ["✔ me is ready"]
    ticks[19]["chat"] = ["me 3 – 0 Foe [View inventory]"]
    segs = find_segments(ticks, "me", min_len=3)
    assert segs == [(7, 12), (16, 19)], segs
    # cntier round 1 (no "Round 1 starts!"): old recordings started at arena entry; trim the ready-up wait
    ticks = [_tick(i) for i in range(20)]
    ticks[0]["chat"] = ["After entering the arena, click to ready up immediately,\nor wait for the countdown to finish."]
    ticks[5]["chat"] = ["✔ Foe is ready"]
    ticks[9]["chat"] = ["✔ me is ready"]
    ticks[15]["chat"] = ["Round 1 [View inventory]"]
    segs = find_segments(ticks, "me", min_len=3)
    assert segs == [(9, 15)], segs
    # self ready first, opponent later: start at the second (opponent) ready line
    ticks = [_tick(i) for i in range(25)]
    ticks[0]["chat"] = ["After entering the arena, click to ready up immediately,\nor wait for the countdown to finish."]
    ticks[4]["chat"] = ["✔ me is ready"]
    ticks[11]["chat"] = ["✔ Foe is ready"]
    ticks[18]["chat"] = ["Round 1 [View inventory]"]
    segs = find_segments(ticks, "me", min_len=3)
    assert segs == [(11, 18)], segs
    # cnpvp style
    ticks = [_tick(i) for i in range(12)]
    ticks[0]["chat"] = ["开始！"]
    ticks[4]["chat"] = ["（me 击败 Foe） 下一回合将在 3 秒后开始"]
    ticks[8]["chat"] = ["开始！"]
    ticks[11]["chat"] = ["对局结束"]
    segs = find_segments(ticks, "me", min_len=2)
    assert segs == [(0, 4), (8, 11)], segs
    # GordonHim: each round is a decorated start line; the next 比分 block, the round result or the
    # lobby teleport ends it.  Text with missing glyphs (?) is kept verbatim.
    ticks = [_tick(i) for i in range(14)]
    ticks[0]["chat"] = ["★ ???????? s???????? ★"]
    ticks[5]["chat"] = ["   比分: 1 - 0"]
    ticks[6]["chat"] = ["★ ???????? s???????? ★"]
    ticks[10]["chat"] = ["?? 你在这场决斗落败"]
    ticks[12]["chat"] = ["§r §r §f§l套装§f: §b§lAxe"]
    segs = find_segments(ticks, "me", min_len=2)
    assert segs == [(0, 5), (6, 10)], segs
    print("find_segments ok")


def test_opponent_strict_target():
    """A named FFA/duel target must never fall back to another nearby player."""
    reg_items = {"939": "minecraft:diamond_axe", "936": "minecraft:diamond_sword", "894": "minecraft:bow",
                 "1339": "minecraft:crossbow", "895": "minecraft:arrow", "1295": "minecraft:shield",
                 "970": "minecraft:diamond_helmet", "971": "minecraft:diamond_chestplate",
                 "972": "minecraft:diamond_leggings", "973": "minecraft:diamond_boots"}
    vocab = ItemVocab()
    tick = _tick(0)  # near contains Foe only
    assert _pick_opponent(tick, "Foe")["name"] == "Foe"
    assert _pick_opponent(tick, "Other") is None
    assert _pick_opponent(tick, None)["name"] == "Foe"
    # mcbi multi-player team names keep the old nearest-player fallback.
    assert _pick_opponent(tick, "Foe的队伍")["name"] == "Foe"
    # The same rule must reach the actual feature/item builders used online.
    tick["near"][0]["name"] = "izwarm"
    meta = {"self": "me", "opponent": "Foe"}
    state = build_state([tick], meta, reg_items, {}, vocab)[0]
    ids, nums = build_items([tick], meta, reg_items, vocab)
    assert ids[0, SLOT_OPP_MAIN] == 0 and ids[0, SLOT_OPP_OFF] == 0
    # 41 tick_self_opp + 6 weapons + item_scalars[62] (has_opp) = state[109]
    assert float(state[109]) == 0.0
    print("opponent strict target ok")


def test_encode_actions():
    ticks = [_tick(0, f=True, l=True, jump=True, atk=True, dyaw=6.5, dpitch=-2.2),
             _tick(1, sel=2, use=True, use_click=True, r=True),
             _tick(2, sel=2, use=True),
             _tick(3, sel=2)]
    acts = encode_raw_actions(ticks)
    assert acts[0, 0] == (1 + 1) * 3 + (1 + 1)      # forward + left -> p=+1, b=+1
    assert acts[0, 1] == 1 and acts[0, 3] == 1 and acts[0, 4] == 0
    assert acts[0, 5] == int(np.argmin(np.abs(YAW_PROGI - 6.5)))
    assert acts[0, 6] == int(np.argmin(np.abs(PITCH_PROGI - (-2.2))))
    assert acts[1, 7] == 3                          # changed to slot 2 -> label 3
    assert acts[1, 8] == 1 and acts[2, 8] == 0 and acts[3, 8] == 2
    # sub-tick left click (atk false at tick end, mouse press in tick)
    t = _tick(0)
    t["mouse"] = [[1000, 0, 1], [2000, 0, 0]]
    acts = encode_raw_actions([t])
    assert acts[0, 3] == 1
    print("encode_actions ok")


def test_convert_record():
    reg_items = {"939": "minecraft:diamond_axe", "936": "minecraft:diamond_sword", "894": "minecraft:bow",
                 "1339": "minecraft:crossbow", "895": "minecraft:arrow", "1295": "minecraft:shield",
                 "970": "minecraft:diamond_helmet", "971": "minecraft:diamond_chestplate",
                 "972": "minecraft:diamond_leggings", "973": "minecraft:diamond_boots"}
    reg_fx = {"17": "minecraft:weakness"}
    vocab = ItemVocab()
    meta = dict(self="me", opponent="Foe", mode="shield_axe")
    ticks = [_tick(0, hp=20.0), _tick(1, hp=20.0, f=True, atk=True), _tick(2, hp=18.0, ui="class_433"),
             _tick(3, hp=18.0, sel=0), _tick(4, hp=18.0, sel=1, f=True), _tick(5, hp=18.0, sel=1, f=True)]
    ms = convert_record("x", meta, ticks, {"winner": "me"}, reg_items, reg_fx, vocab, min_len=2)
    assert len(ms) == 1
    m = ms[0]
    n = len(m["seg"])
    assert n == 6 and m["state"].shape == (6, STATE_DIM) and m["item_ids"].shape == (6, N_SLOTS)
    # single-match unit: seg all zero and tick restarts at 0
    assert (m["seg"] == 0).all() and m["tick"].tolist() == list(range(6))
    assert m["item_nums"].shape == (6, N_SLOTS, ITEM_NUM_DIM) and m["actions"].shape == (6, 10)
    assert (m["mode"] == MODES.index("shield_axe")).all()
    # environment dims are zero for shield-axe (not read)
    env_off = _OFF["terrain"]
    assert float(np.abs(m["state"][:, env_off:env_off + sum(s for n_, s in STATE_GROUPS if n_ in ENV_GROUPS)]).sum()) == 0.0
    # labels are shifted by one tick: row 0 gets tick 1's input (forward + attack)
    assert m["actions"][0, 3] == 1 and m["actions"][0, 0] == (1 + 1) * 3 + (0 + 1)
    # row 1 pairs with tick 2 (UI tick) and row 2 has a UI state -> neutral labels, still valid
    assert m["valid"].all()
    assert (m["actions"][1] == NEUTRAL_ACTION).all() and (m["actions"][2] == NEUTRAL_ACTION).all()
    # last row has no next tick -> all labels ignored
    assert (m["actions"][-1] == -1).all()
    # items: 43 slots, selected slot flag, opponent visible hands
    assert m["item_ids"][0, SLOT_OFFHAND] == vocab.id("shield")
    assert m["item_nums"][0, 0, 1] == 1.0 and m["item_nums"][0, 1, 1] == 0.0
    assert m["item_ids"][0, SLOT_OPP_MAIN] == vocab.id("diamond_sword")
    assert m["item_ids"][0, SLOT_OPP_OFF] == vocab.id("shield")
    assert m["item_nums"][0, 0, 2] == 1.0          # diamond axe undamaged durability fraction
    # action slot label row 3 -> tick 4 switched to slot 1
    assert m["actions"][3, 7] == 2
    assert m["item_nums"][4, 1, 1] == 1.0 and m["item_nums"][4, 0, 1] == 0.0
    assert float(m["value"][0]) == 1.0
    # missing opponent: opponent slots empty, visibility flag 0
    ticks2 = [_tick(i, opp=False) for i in range(4)]
    m2 = convert_record("y", meta, ticks2, {}, reg_items, reg_fx, vocab, min_len=2)[0]
    assert m2["item_ids"][0, SLOT_OPP_MAIN] == 0 and m2["item_ids"][0, SLOT_OPP_OFF] == 0
    # multi-match recording (cnpvp style): two matches -> two separate single-match units, each tick from 0
    ticks3 = [_tick(i) for i in range(12)]
    ticks3[0]["chat"] = ["开始！"]
    ticks3[4]["chat"] = ["（me 击败 Foe） 下一回合将在 3 秒后开始"]
    ticks3[8]["chat"] = ["开始！"]
    ticks3[11]["chat"] = ["对局结束"]
    ms3 = convert_record("z", meta, ticks3, {}, reg_items, reg_fx, vocab, min_len=2)
    assert len(ms3) == 2 and [len(x["tick"]) for x in ms3] == [4, 3], [len(x["tick"]) for x in ms3]
    for x in ms3:
        assert (x["seg"] == 0).all() and x["tick"].tolist() == list(range(len(x["tick"])))
    print("convert_record ok (split per match, tick restarts at 0)")


def test_online_single_tick_context():
    """Single-tick online inference with t_ep0 / bilans0 / origin_pos must reproduce the offline segment row."""
    reg_items = {"939": "minecraft:diamond_axe", "936": "minecraft:diamond_sword", "894": "minecraft:bow",
                 "1339": "minecraft:crossbow", "895": "minecraft:arrow", "1295": "minecraft:shield",
                 "970": "minecraft:diamond_helmet", "971": "minecraft:diamond_chestplate",
                 "972": "minecraft:diamond_leggings", "973": "minecraft:diamond_boots"}
    vocab = ItemVocab()
    meta = dict(self="me", opponent="Foe")
    ticks = []
    for i in range(6):
        t = _tick(i, hp=20.0 if i < 3 else 18.0, f=(i % 2 == 1))
        t["p"]["pos"] = [0.5 + 0.2 * i, 64.0, -1.0 + 0.1 * i]
        t["near"][0]["pos"] = [1.0 + 0.2 * i, 64.0, 0.0 + 0.1 * i]
        # force the opponent-hp sentinel used online (hp unreliable -> constant full hp)
        t["near"][0]["hp"] = 67.0
        ticks.append(t)
    full = build_state(ticks, meta, reg_items, {}, vocab)
    origin = ticks[0]["p"]["pos"]
    taken = 0.0
    prev_hp = None
    for i, t in enumerate(ticks):
        hp = t["p"]["hp"]
        if prev_hp is not None and hp < prev_hp:
            taken += prev_hp - hp
        prev_hp = hp
        one = build_state([t], meta, reg_items, {}, vocab, t_ep0=i, bilans0=-taken, origin_pos=origin)[0]
        assert np.allclose(one, full[i], atol=1e-6), (i, float(np.abs(one - full[i]).max()))
    # without origin_pos the relative position features collapse to zero (the old online bug)
    one_bad = build_state([ticks[3]], meta, reg_items, {}, vocab, t_ep0=3, bilans0=0.0)[0]
    assert abs(float(one_bad[9])) < 1e-9 and abs(float(full[3][9])) > 1e-3
    print("online_single_tick_context ok")


def test_inv_move_labels():
    # slots: hotbar 4 = empty bucket (1012), inventory 13 = water bucket (1013)
    def mk(i, ui="class_490", cursor=(-1, 0), s4=(1012, 1), s13=(1013, 1)):
        t = _tick(i, ui=ui)
        t["inv"]["ids"][4], t["inv"]["cnt"][4] = s4
        t["inv"]["ids"][13], t["inv"]["cnt"][13] = s13
        t["ui"] = dict(screen=ui, cursor_id=cursor[0], cursor_cnt=cursor[1])
        return t
    # 1) single-tick hover + hotbar-key swap inside the inventory screen; earlier ticks of the same
    #    inventory-screen visit with the pre-swap inventory are backfilled with the same swap
    ticks = [mk(0), mk(1, s4=(1013, 1), s13=(1012, 1)), mk(2, s4=(1013, 1), s13=(1012, 1))]
    lab = inv_move_labels(ticks)
    assert lab.tolist() == [encode_inv_move(13, 4), encode_inv_move(13, 4), 0], lab.tolist()
    # 2) mouse drag: pick water from 13 (tick 1), hold on cursor (tick 2), drop into hotbar 4 (tick 3)
    ticks = [mk(0),
             mk(1, cursor=(1013, 1), s13=(-1, 0)),
             mk(2, cursor=(1013, 1), s13=(-1, 0)),
             mk(3, cursor=(-1, 0), s4=(1013, 1), s13=(-1, 0)),
             mk(4, s4=(1013, 1), s13=(-1, 0))]
    lab = inv_move_labels(ticks)
    assert lab.tolist() == [encode_inv_move(13, 4), -1, -1, encode_inv_move(13, 4), 0], lab.tolist()
    # 3) a UI swap is kept in the converted match even though both ticks have the inventory screen open
    reg_items = {"939": "minecraft:diamond_axe", "1012": "minecraft:bucket", "1013": "minecraft:water_bucket"}
    vocab = ItemVocab()
    meta = dict(self="me", opponent="Foe", mode="buhc")
    ticks = [mk(i) for i in range(8)]
    ticks[4]["inv"]["ids"][4], ticks[4]["inv"]["cnt"][4] = (1013, 1)
    ticks[4]["inv"]["ids"][13], ticks[4]["inv"]["cnt"][13] = (1012, 1)
    for i in range(5, 8):
        ticks[i]["inv"]["ids"][4], ticks[i]["inv"]["cnt"][4] = (1013, 1)
        ticks[i]["inv"]["ids"][13], ticks[i]["inv"]["cnt"][13] = (1012, 1)
    m = convert_record("x", meta, ticks, {}, reg_items, {}, vocab, min_len=2)[0]
    # swap happens during tick 4 -> supervised at row 3 (and the pre-swap UI ticks 0..3 as well)
    assert int(m["actions"][3, 9]) == encode_inv_move(13, 4), m["actions"][3].tolist()
    assert int(m["actions"][0, 9]) == encode_inv_move(13, 4)
    assert (m["actions"][3, :9] == NEUTRAL_ACTION[:9]).all()
    assert m["valid"][3] and m["valid"][4]
    # post-swap UI ticks are labelled "no swap"
    assert int(m["actions"][4, 9]) == 0 and int(m["actions"][5, 9]) == 0
    print("inv_move_labels ok (UI hover-key swap + multi-tick mouse drag)")


def test_online_env_and_fire():
    """Online single tick must carry world blocks (incl. flowing water mask) and self fire state like offline."""
    reg_items = {"939": "minecraft:diamond_axe", "936": "minecraft:diamond_sword", "894": "minecraft:bow",
                 "1339": "minecraft:crossbow", "895": "minecraft:arrow", "1295": "minecraft:shield",
                 "970": "minecraft:diamond_helmet", "971": "minecraft:diamond_chestplate",
                 "972": "minecraft:diamond_leggings", "973": "minecraft:diamond_boots"}
    vocab = ItemVocab()
    meta = dict(self="me", opponent="Foe")
    t = _tick(0)
    t["blocks"] = [0] * 75
    t["blocks"][37] = 1
    t["water"] = [0] * 75
    t["water"][37] = 1          # flowing water cell in the 3x5x5 grid
    t["lava"] = [0] * 75
    t["cobweb"] = [0] * 75
    t["terrain"] = [0] * 49 + [0] * 49
    t["terrain"][24] = 1
    t["p"].update(fire=300, lava=True, onfire=True)
    full = build_state([t], meta, reg_items, {}, vocab, include_env=True)[0]
    one = build_state([t], meta, reg_items, {}, vocab, include_env=True, t_ep0=0, origin_pos=t["p"]["pos"])[0]
    assert np.allclose(full, one, atol=1e-6)
    assert float(full[_OFF["blocks"] + 37]) == 1.0
    assert float(full[_OFF["water"] + 37]) == 1.0
    assert abs(float(full[_OFF["terrain"] + 24]) - 1.0 / 3.0) < 1e-6
    # self fire state: item_scalars [min(fire/8,2), lava, onfire] at global dims 103..105
    assert full[103:106].tolist() == [2.0, 1.0, 1.0], full[103:106].tolist()
    # without env keys the online tick falls back to zeros instead of crashing (old jar)
    t2 = dict(t)
    for k in ("blocks", "water", "lava", "cobweb", "terrain"):
        t2.pop(k)
    z = build_state([t2], meta, reg_items, {}, vocab, include_env=True)[0]
    assert float(np.abs(z[_OFF["terrain"]:_OFF["terrain"] + 398]).sum()) == 0.0
    print("online_env_and_fire ok")


def test_stun_features():
    """Shield-stun observability: self/opponent shield cooldown, opponent blocking/using, online continuity."""
    reg_items = {"939": "minecraft:diamond_axe", "936": "minecraft:diamond_sword", "894": "minecraft:bow",
                 "1339": "minecraft:crossbow", "895": "minecraft:arrow", "1295": "minecraft:shield",
                 "970": "minecraft:diamond_helmet", "971": "minecraft:diamond_chestplate",
                 "972": "minecraft:diamond_leggings", "973": "minecraft:diamond_boots"}
    vocab = ItemVocab()
    meta = dict(self="me", opponent="Foe")
    off = _OFF["stun"]
    assert STATE_GROUPS[-1] == ("stun", 4)

    # 1) opponent flags are now in the state vector (they used to be dropped in build_state)
    t = _tick(0)
    t["near"][0]["blocking"] = True
    t["near"][0]["using"] = True
    st = build_state([t], meta, reg_items, {}, vocab)[0]
    assert st[off + 2] == 1.0 and st[off + 3] == 1.0, st[off:off + 4].tolist()
    assert st[off] == 0.0 and st[off + 1] == 0.0

    # 2) exact self cooldown from the recorder ("scd") is copied straight into the state
    t = _tick(0)
    t["p"]["scd"] = 0.42
    assert abs(float(build_state([t], meta, reg_items, {}, vocab)[0][off]) - 0.42) < 1e-6

    # 3) derived self cooldown (old recordings without "scd"): blocking 1 -> 0, using 0, right button still
    #    held, shield in offhand -> timer starts at 1.0 and decays 0.01/tick; a new block resets it to 0
    ticks = []
    for i in range(6):
        ti = _tick(i, use=True)
        ti["p"]["using"] = i < 2
        ti["p"]["blocking"] = i < 2
        ti["near"][0]["main"] = 939        # opponent holds the axe that stuns us
        ticks.append(ti)
    ticks[2]["in"]["use"] = True          # right button still held when the shield drops
    st = build_state(ticks, meta, reg_items, {}, vocab)
    self_cd = st[:, off]
    assert self_cd[0] == 0.0 and self_cd[1] == 0.0
    assert abs(float(self_cd[2]) - 1.0) < 1e-6, self_cd.tolist()
    assert abs(float(self_cd[3]) - 0.99) < 1e-6 and abs(float(self_cd[5]) - 0.97) < 1e-6, self_cd.tolist()
    # single-tick online calls with a carried stun_state reproduce the offline rows exactly
    tracker = {}
    origin = ticks[0]["p"]["pos"]
    for i, ti in enumerate(ticks):
        one = build_state([ti], meta, reg_items, {}, vocab, t_ep0=i, origin_pos=origin, stun_state=tracker)[0]
        assert np.allclose(one, st[i], atol=1e-6), (i, one[off:off + 4], st[i][off:off + 4])
    # blocking again clears the timer
    ticks2 = ticks + [_tick(6, use=True)]
    ticks2[6]["p"]["using"] = True
    ticks2[6]["p"]["blocking"] = True
    assert float(build_state(ticks2, meta, reg_items, {}, vocab)[-1][off]) == 0.0

    # 4) opponent cooldown: our axe press makes a blocking opponent drop the shield (blocking 1 -> 0, using 0)
    ticks = []
    for i in range(5):
        ti = _tick(i)
        ti["near"][0]["blocking"] = i < 1
        ti["near"][0]["using"] = i < 1
        if i == 0:
            ti["in"]["atk"] = True
            ti["in"]["atk_click"] = True
        ticks.append(ti)
    st = build_state(ticks, meta, reg_items, {}, vocab)
    opp_cd = st[:, off + 1]
    assert opp_cd[0] == 0.0 and abs(float(opp_cd[1]) - 1.0) < 1e-6, opp_cd.tolist()
    assert abs(float(opp_cd[2]) - 0.99) < 1e-6 and abs(float(opp_cd[4]) - 0.97) < 1e-6, opp_cd.tolist()
    # a sword hit or an out-of-range press must not start the timer
    ticks_s = [dict(ti) for ti in ticks]
    ticks_s[0] = _tick(0)
    ticks_s[0]["in"]["atk"] = True
    ticks_s[0]["in"]["atk_click"] = True
    ticks_s[0]["inv"]["sel"] = 1          # diamond sword selected
    ticks_s[0]["near"][0]["blocking"] = True
    ticks_s[0]["near"][0]["using"] = True
    assert float(build_state(ticks_s, meta, reg_items, {}, vocab)[1][off + 1]) == 0.0
    # opponent blocking again resets the timer
    ticks3 = ticks + [_tick(5)]
    ticks3[5]["near"][0]["blocking"] = True
    ticks3[5]["near"][0]["using"] = True
    assert float(build_state(ticks3, meta, reg_items, {}, vocab)[-1][off + 1]) == 0.0
    print("stun_features ok")


if __name__ == "__main__":
    test_classify_kit()
    test_find_segments()
    test_opponent_strict_target()
    test_encode_actions()
    test_convert_record()
    test_online_single_tick_context()
    test_inv_move_labels()
    test_online_env_and_fire()
    test_stun_features()
    print("all recorder_dataset tests passed")
