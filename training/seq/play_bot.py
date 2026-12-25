"""Closed-loop driver for the trained sequence policy (shield-axe bot).

Listens on 127.0.0.1:<port> for the Minecraft mod's NeuralBridge (mods/bot pvpbot, or pvprecorder auto-battle):
  mod -> python: hello (registry maps), reset, obs (pvprecorder tick schema: p / inv 41 / near / ui;
                 the 1.21.11 auto-battle client also adds "opponent", the chat-detected duel opponent name)
  python -> mod: {"a": [10 action head indices]}   applied by the mod on the next tick

Each observation is converted with the exact same seq.recorder_dataset.build_state / build_items code used
for training, pushed into a rolling window of cfg.window ticks (200 = 10 s), together with the match tick
(0 at duel start, reset whenever the mod sends {"type":"reset"}), and the checkpoint is queried for the next
action (sampled per head; greedy would never press shield/switch slots).

  python -m seq.play_bot --ckpt runs/seq_all_M4_v17.pt --class-weights runs/seq_all_M4_v17.cw.json --port 25598
"""
import argparse
import json
import socket
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .model import SeqPolicyNet, KVCache
from .vocab import ItemVocab, N_SLOTS
from .recorder_dataset import build_state, build_items


class OnlinePolicy:
    def __init__(self, ckpt, device="cuda", temperature=1.0, greedy=False, verbose=False,
                 class_weights=None, delay=0):
        self.net, self.ck = SeqPolicyNet.from_checkpoint(ckpt, map_location="cpu")
        self.device = torch.device(device)
        self.net.to(self.device).eval()
        self.window = self.net.cfg.window
        ck_vocab = (self.ck.get("vocab") or {}).get("names")
        self.vocab = ItemVocab(ck_vocab if ck_vocab else None)
        self.temperature = temperature
        self.greedy = greedy
        self.verbose = verbose
        # extra latency bin fed to the latency-conditioned model (0 = standard 1-tick alignment)
        self.delay = int(delay) if getattr(self.net.cfg, "use_latency", False) else 0
        # Class-weighted BC makes the raw softmax over-represent rare actions (jump/attack/shield toggles).
        # Dividing probabilities by the training class weights restores the human action distribution.
        self.class_weights = None
        if class_weights:
            cw_path = Path(class_weights)
            if cw_path.exists():
                cw = json.loads(cw_path.read_text(encoding="utf-8"))["weights"]
                # calibration sampling runs on the CPU (10 tiny distributions; avoids per-head GPU syncs)
                self.class_weights = [torch.tensor(w, dtype=torch.float32) for w in cw]
            else:
                print(f"warning: class weights file not found: {cw_path} (using raw sampling)", flush=True)
        self.items_reg = {}
        self.effects_reg = {}
        self.bot_name = "Bot1"
        self.reset()
        self._warmup()

    @torch.inference_mode()
    def _warmup(self):
        # compile kernels / upload weights once so the first real tick does not stall the game server
        t = min(self.window, 8)
        st = torch.zeros(1, t, self.net.cfg.state_dim, device=self.device)
        iid = torch.zeros(1, t, self.net.cfg.n_slots, dtype=torch.long, device=self.device)
        inum = torch.zeros(1, t, self.net.cfg.n_slots, self.net.cfg.item_num_dim, device=self.device)
        prev = torch.full((1, t, 10), -1, dtype=torch.long, device=self.device)
        tick = torch.zeros(1, t, device=self.device)
        self.net(st, iid, inum, prev, tick=tick)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def reset(self):
        self.states = deque(maxlen=self.window)
        self.ids = deque(maxlen=self.window)
        self.nums = deque(maxlen=self.window)
        self.prevs = deque(maxlen=self.window)
        self.prev_action_row = [-1] * 10
        self.tick_idx = 0
        self.cum_taken = 0.0
        self.prev_hp = None
        self.origin_pos = None
        self.stun_state = {}
        self.cache = KVCache()

    def set_registries(self, items, effects, bot_name):
        self.items_reg = items
        self.effects_reg = effects
        self.bot_name = bot_name or self.bot_name
        self.reset()

    @torch.inference_mode()
    def step(self, obs):
        p = obs["p"]
        inv = obs["inv"]
        near = obs.get("near") or []
        # training data: opponent hp was unreliable on mcbi/cntier, converter fell back to constant 1.0 (20 hp);
        # keep the same sentinel here so the hp_on feature distribution matches training
        near = [dict(o, hp=67.0) for o in near]
        tick = {"p": p, "inv": inv, "near": near, "ui": obs.get("ui", {"screen": "none"}),
                "terrain": obs.get("terrain"), "blocks": obs.get("blocks"), "water": obs.get("water"),
                "lava": obs.get("lava"), "cobweb": obs.get("cobweb")}
        # The duel/FFA target is known by the detecting mod (chat name or middle-click name).  When
        # that name is absent from near, build_state now treats the opponent as invisible instead
        # of substituting near[0]; only sessions without a known opponent use the nearest player.
        opp_name = obs.get("opponent") or (near[0].get("name") if near else "izwarm")
        meta = {"self": self.bot_name, "opponent": opp_name}

        hp = float(p.get("hp", 20.0))
        if self.prev_hp is not None and hp < self.prev_hp:
            self.cum_taken += self.prev_hp - hp
        self.prev_hp = hp
        if self.origin_pos is None:
            self.origin_pos = list(p["pos"])

        # environment blocks (terrain / blocks / water / lava / cobweb = 398 dims) must match training:
        # all-mode data was converted with --include-env from pvprecorder-v2 recordings
        state = build_state([tick], meta, self.items_reg, self.effects_reg, self.vocab,
                            include_env=True, t_ep0=self.tick_idx, bilans0=-self.cum_taken,
                            origin_pos=self.origin_pos, stun_state=self.stun_state)[0]
        ids, nums = build_items([tick], meta, self.items_reg, self.vocab)
        self.states.append(state)
        self.ids.append(ids[0])
        self.nums.append(nums[0])
        self.prevs.append(list(self.prev_action_row))

        # Incremental decoding: only the new tick goes through the network; the KV cache holds the previous
        # window-1 ticks.  Numerically equivalent to re-running the whole 200-tick window every tick (see
        # test_seq.test_kv_cache_equivalence) but avoids ~200x redundant compute and a 0.5 MB H2D copy per tick.
        st = torch.from_numpy(state[None, None, :]).to(self.device)
        iid = torch.from_numpy(ids[None].astype(np.int64)).to(self.device)
        inum = torch.from_numpy(nums[None]).to(self.device)
        prev = torch.tensor([[self.prev_action_row]], dtype=torch.long, device=self.device)
        tick_t = torch.tensor([[float(self.tick_idx)]], dtype=torch.float32, device=self.device)
        delay_t = torch.tensor([[self.delay]], dtype=torch.long, device=self.device)
        logits, value = self.net.step(st, iid, inum, prev, cache=self.cache, tick=tick_t, delay=delay_t)
        action = self._sample_calibrated(logits[0])
        self.prev_action_row = action
        self.tick_idx += 1
        if self.verbose and (self.tick_idx <= 3 or self.tick_idx % 20 == 0):
            print(f"tick {self.tick_idx:4d} hp {hp:4.1f} dist {near[0]['dist'] if near else -1:5.2f} "
                  f"value {float(value[0]):+.2f} act {action}", flush=True)
        return action

    def _sample_calibrated(self, last):
        """Sample one action per head from p_model / class_weight (classes with weight 0 are excluded).

        Runs on the CPU: the logits vector is only a few hundred floats, so one D2H copy plus ten tiny
        softmax/multinomial calls is much cheaper than ten synchronising GPU multinomials per tick.
        """
        last = last.detach().float().cpu()
        parts = self.net.split_heads(last)
        out = []
        for h, l in enumerate(parts):
            probs = torch.softmax(l / max(self.temperature, 1e-6), dim=-1)
            if self.class_weights is not None:
                w = self.class_weights[h]
                valid = w > 0
                pc = torch.where(valid, probs / w.clamp(min=1e-6), torch.zeros_like(probs))
                s = pc.sum()
                if s > 0:
                    probs = pc / s
            if self.greedy:
                out.append(int(probs.argmax().item()))
            else:
                out.append(int(torch.multinomial(probs, 1).item()))
        return out


def serve(args):
    policy = OnlinePolicy(args.ckpt, device=args.device, temperature=args.temperature,
                          greedy=args.greedy, verbose=args.verbose, class_weights=args.class_weights,
                          delay=args.delay)
    print(f"model loaded: {args.ckpt} | window {policy.window} | device {policy.device} | temp {args.temperature} "
          f"| greedy {args.greedy} | calibrated {policy.class_weights is not None}", flush=True)
    log_f = open(args.log_obs, "a", encoding="utf-8") if args.log_obs else None
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(1)
    print(f"listening on 127.0.0.1:{args.port} ...", flush=True)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"mod connected from {addr}", flush=True)
        rf = conn.makefile("r", encoding="utf-8", newline="\n")
        wf = conn.makefile("w", encoding="utf-8", newline="\n")
        try:
            while True:
                line = rf.readline()
                if not line:
                    break
                msg = json.loads(line)
                typ = msg.get("type")
                if typ == "hello":
                    policy.set_registries(msg.get("items", {}), msg.get("effects", {}), msg.get("bot", "Bot1"))
                    print(f"hello: bot={policy.bot_name} items={len(policy.items_reg)} effects={len(policy.effects_reg)}", flush=True)
                elif typ == "reset":
                    policy.reset()
                    print("episode reset (match tick input -> 0)", flush=True)
                elif typ == "obs":
                    t_step = time.perf_counter()
                    action = policy.step(msg)
                    lat_ms = (time.perf_counter() - t_step) * 1000.0
                    wf.write(json.dumps({"id": msg.get("id"), "a": action}) + "\n")
                    wf.flush()
                    if log_f is not None:
                        p = msg.get("p", {})
                        near = msg.get("near") or []
                        rec = {
                            "ts": round(time.time(), 4),
                            "id": msg.get("id"),
                            "pos": p.get("pos"), "vel": p.get("vel"),
                            "yaw": p.get("yaw"), "pitch": p.get("pitch"),
                            "onground": p.get("onground"), "sprint": p.get("sprint"),
                            "sneak": p.get("sneak"), "using": p.get("using"),
                            "hp": p.get("hp"), "food": p.get("food"),
                            "fire": p.get("fire"), "onfire": p.get("onfire"),
                            "lava": p.get("lava"), "water": p.get("water"),
                            "env_water": sum(msg.get("water") or []),
                            "env_lava": sum(msg.get("lava") or []),
                            "dist": near[0].get("dist") if near else None,
                            "blocking": p.get("blocking"), "scd": p.get("scd"),
                            "opp_blocking": (near[0].get("blocking") if near else None),
                            "opp_using": (near[0].get("using") if near else None),
                            "a": action,
                            "lat_ms": round(lat_ms, 2),
                        }
                        log_f.write(json.dumps(rec) + "\n")
                        log_f.flush()
        except Exception as e:
            print(f"connection error: {type(e).__name__}: {e}", flush=True)
        finally:
            try:
                rf.close(); wf.close(); conn.close()
            except Exception:
                pass
            print("mod disconnected; waiting for next connection", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/seq_all_M4_v17.pt")
    ap.add_argument("--port", type=int, default=25598)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--log-obs", default=None, help="append per-tick obs/action JSONL for closed-loop debugging")
    ap.add_argument("--class-weights", default="runs/seq_all_M4_v17.cw.json",
                    help="per-head class weights JSON for probability calibration (empty string = raw sampling)")
    ap.add_argument("--delay", type=int, default=0,
                    help="extra-latency bin for latency-conditioned checkpoints (0 = standard next-tick action)")
    args = ap.parse_args()
    serve(args)


if __name__ == "__main__":
    main()
