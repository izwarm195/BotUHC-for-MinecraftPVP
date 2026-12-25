"""Unit tests for the opponent-perspective dataset converter.

Run from training/:  python -m seq.test_opponent_dataset
"""
import numpy as np

from .vocab import ItemVocab, SLOT_OFFHAND, SLOT_OPP_MAIN, SLOT_OPP_OFF
from .recorder_dataset import YAW_PROGI, PITCH_PROGI, nearest_bin
from .opponent_dataset import convert_record_opponent, flip_ticks, _opp_hp_reliable

REG = {"939": "minecraft:diamond_axe", "936": "minecraft:diamond_sword", "894": "minecraft:bow",
       "1339": "minecraft:crossbow", "895": "minecraft:arrow", "1295": "minecraft:shield",
       "970": "minecraft:diamond_helmet", "971": "minecraft:diamond_chestplate",
       "972": "minecraft:diamond_leggings", "973": "minecraft:diamond_boots"}


def _tick(t, opp=None, chat=None):
    base_in = dict(f=False, b=False, l=False, r=False, jump=False, sprint=False, sneak=False, atk=False,
                   use=False, atk_click=False, use_click=False, sel=0, yaw=0.0, pitch=0.0, dyaw=0.0, dpitch=0.0)
    inv = dict(ids=[939, 936, 894, 1339, -1, -1, -1, -1, 895] + [-1] * 27 + [1295, 970, 971, 972, 973],
               cnt=[1, 1, 1, 1, 0, 0, 0, 0, 5] + [0] * 27 + [1, 1, 1, 1, 1], dmg=[0] * 41, sel=0)
    near = []
    if opp is not None:
        o = dict(name="Foe", pos=[1.0, 0.0, 0.0], vel=[0.0, 0.0, 0.0], yaw=0.0, pitch=0.0, dist=1.0,
                 onground=True, sprint=False, sneak=False, using=False, blocking=False, hurt=0, hp=20.0,
                 main=936, off=1295, fire=0, onfire=False)
        o.update(opp)
        near = [o]
    d = dict(t=t, ts=t, p=dict(pos=[0.0, 0.0, 0.0], vel=[0.0, 0.0, 0.0], yaw=0.0, pitch=0.0, hp=20.0, abs=0.0,
                               food=20, sat=5.0, atkbar=1.0, hurt=0, onground=True, sprint=False, sneak=False,
                               using=False, useticks=0, hand=0, blocking=False, fire=0, lava=False, onfire=False,
                               water=False, swim=False, air=300, fx=[]),
             inv=inv, ui=dict(screen="none", cursor_id=-1, cursor_cnt=0), **{"in": base_in}, near=near)
    if chat:
        d["chat"] = chat
    return d


def _rec():
    ticks = [
        _tick(0, opp=dict(), chat=["−−−−−−   比赛开始!   −−−−−−"]),
        _tick(1, opp=dict(pos=[1.5, 0.0, 0.0], yaw=10.0, pitch=2.0, sprint=True, using=True, blocking=True,
                          main=939)),
        _tick(2, opp=dict(pos=[1.5, 0.0, 0.0], yaw=10.0, pitch=2.0, sprint=True, using=False, blocking=False,
                          main=939), chat=["你击败了 Foe"]),
        _tick(3, opp=dict(), chat=["−−−−−−   比赛结束   −−−−−−"]),
    ]
    meta = dict(self="me", opponent="Foe", mode="shield_axe", server="mcbi.top")
    return meta, ticks, {"winner": "me"}


def test_flip_ticks():
    meta, ticks, end = _rec()
    flipped, vis = flip_ticks(ticks[:3], meta, hp_reliable=True)
    assert list(vis) == [True, True, True]
    assert flipped[0]["p"]["pos"] == [1.0, 0.0, 0.0]
    assert flipped[0]["near"][0]["name"] == "me" and flipped[0]["near"][0]["pos"] == [0.0, 0.0, 0.0]
    assert flipped[0]["inv"]["ids"][0] == 936 and flipped[0]["inv"]["ids"][36] == 1295
    assert flipped[1]["p"]["yaw"] == 10.0 and flipped[1]["p"]["sprint"] and flipped[1]["p"]["blocking"]
    assert flipped[1]["p"]["useticks"] == 1 and flipped[2]["p"]["useticks"] == 0
    assert _opp_hp_reliable(ticks[:3], "Foe")
    print("flip_ticks ok")


def test_convert_opponent_labels_and_items():
    meta, ticks, end = _rec()
    vocab = ItemVocab()
    vocab.extend(sorted(REG.values()))
    matches = convert_record_opponent("x.jsonl.gz", meta, ticks, end, REG, {}, vocab, include_env=True,
                                      min_len=2, mode_id=1)
    assert len(matches) == 1
    m = matches[0]
    assert len(m["seg"]) == 3 and m["valid"].all()
    a = m["actions"]
    assert (a[:, [0, 1, 2, 3, 7, 9]] == -1).all()                  # not inferable / wrong semantics from `near`
    assert a[0, 4] == 0 and a[1, 4] == 0                            # sneak flag
    assert a[0, 5] == nearest_bin(10.0, YAW_PROGI) and a[1, 5] == nearest_bin(0.0, YAW_PROGI)
    assert a[0, 6] == nearest_bin(2.0, PITCH_PROGI) and a[1, 6] == nearest_bin(0.0, PITCH_PROGI)
    assert a[0, 8] == 1 and a[1, 8] == 2                            # using/blocking rising then falling edge
    assert (a[2] == -1).all()                                       # last row has no label
    assert abs(m["aux"][0, 0] - 10.0 / 45.0) < 1e-5 and abs(m["aux"][0, 1] - 2.0 / 20.0) < 1e-5
    # item tokens: opponent hands in the self slots, original self hands in the opponent slots
    ids = m["item_ids"]
    assert ids[0, 0] == vocab.id("diamond_sword") and ids[0, SLOT_OFFHAND] == vocab.id("shield")
    assert ids[1, 0] == vocab.id("diamond_axe")
    assert ids[0, SLOT_OPP_MAIN] == vocab.id("diamond_axe") and ids[0, SLOT_OPP_OFF] == vocab.id("shield")
    # flipped outcome: self won -> opponent lost
    assert float(m["value"][0]) == -1.0
    # env dims are zero (world around the opponent is not recorded)
    from .recorder_dataset import _OFF, STATE_GROUPS
    env_off = _OFF["terrain"]
    assert np.abs(m["state"][:, env_off:env_off + 398]).sum() == 0.0
    print("convert_opponent labels/items ok")


def test_invisible_ticks_masked():
    ticks = [
        _tick(0, opp=dict(), chat=["−−−−−−   比赛开始!   −−−−−−"]),
        _tick(1, opp=dict(pos=[2.0, 0.0, 0.0], yaw=5.0)),
        _tick(2, opp=None),                                             # opponent left `near` (out of 48 blocks)
        _tick(3, opp=dict(pos=[2.5, 0.0, 0.0], yaw=5.0)),
        _tick(4, opp=dict(pos=[2.5, 0.0, 0.0], yaw=5.0, using=True)),
        _tick(5, opp=None, chat=["−−−−−−   比赛结束   −−−−−−"]),
    ]
    meta = dict(self="me", opponent="Foe", mode="shield_axe", server="mcbi.top")
    vocab = ItemVocab()
    vocab.extend(sorted(REG.values()))
    matches = convert_record_opponent("x.jsonl.gz", meta, ticks, {"winner": ""}, REG, {}, vocab, min_len=2,
                                      mode_id=1, min_visible=2)
    assert len(matches) == 1
    m = matches[0]
    assert len(m["seg"]) == 5
    assert list(m["valid"]) == [True, True, False, True, True]
    assert (m["actions"][1] == -1).all() and (m["actions"][2] == -1).all()   # labels need both ticks visible
    assert (m["actions"][4] == -1).all()                                      # last row has no label
    assert m["actions"][0, 5] == nearest_bin(5.0, YAW_PROGI)
    assert m["actions"][3, 5] == nearest_bin(0.0, YAW_PROGI) and m["actions"][3, 8] == 1
    # held snapshot through the invisible tick
    assert m["item_ids"][2, 0] == m["item_ids"][1, 0]
    # a match with fewer visible ticks than min_visible is skipped
    assert convert_record_opponent("x.jsonl.gz", meta, ticks, {"winner": ""}, REG, {}, vocab, min_len=2,
                                   mode_id=1, min_visible=5) == []
    print("invisible ticks ok")


def main():
    test_flip_ticks()
    test_convert_opponent_labels_and_items()
    test_invisible_ticks_masked()
    print("all opponent dataset tests passed")


if __name__ == "__main__":
    main()
