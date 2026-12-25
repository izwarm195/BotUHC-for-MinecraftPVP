"""Measure per-tick inference latency of the sequence policy: full-window forward vs KV-cache step."""
import sys, time, json
from pathlib import Path
import numpy as np
import torch
from seq.model import SeqPolicyNet, KVCache


def bench(ckpt, device, iters=60, window=None):
    net, ck = SeqPolicyNet.from_checkpoint(ckpt, map_location="cpu")
    net.to(device).eval()
    cfg = net.cfg
    W = window or cfg.window
    torch.manual_seed(0)
    st = torch.randn(1, W, cfg.state_dim, device=device)
    iid = torch.randint(0, 50, (1, W, cfg.n_slots), device=device)
    inum = torch.rand(1, W, cfg.n_slots, cfg.item_num_dim, device=device)
    prev = torch.zeros(1, W, 10, dtype=torch.long, device=device)
    tick = torch.arange(W, device=device, dtype=torch.float32).unsqueeze(0)
    # warmup
    with torch.inference_mode():
        for _ in range(3):
            net(st, iid, inum, prev, tick=tick)
        if device.type == "cuda":
            torch.cuda.synchronize()
        # full window forward (what play_bot currently does each tick)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            net(st, iid, inum, prev, tick=tick)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
        full = np.array(ts)
        # KV-cache incremental step: prefill W-1 then measure 1-tick steps
        ts = []
        for _ in range(iters):
            cache = KVCache()
            # prefill warm cache (not timed)
            _, _, present = net(st[:, :W - 1], iid[:, :W - 1], inum[:, :W - 1], prev[:, :W - 1],
                                tick=tick[:, :W - 1], use_cache=True)
            cache.kv = present
            cache.pos = W - 1
            s1, i1, n1, p1 = st[:, -1:], iid[:, -1:], inum[:, -1:], prev[:, -1:]
            t1 = tick[:, -1:]
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            net.step(s1, i1, n1, p1, cache=cache, tick=t1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
        inc = np.array(ts)
        # sustained incremental: 200 consecutive steps reusing one cache
        cache = KVCache()
        with torch.inference_mode():
            _, _, present = net(st[:, :1], iid[:, :1], inum[:, :1], prev[:, :1], tick=tick[:, :1], use_cache=True)
            cache.kv = present
            cache.pos = 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            for i in range(200):
                net.step(st[:, -1:], iid[:, -1:], inum[:, -1:], prev[:, -1:], cache=cache, tick=tick[:, -1:])
            if device.type == "cuda":
                torch.cuda.synchronize()
        sust = (time.perf_counter() - t0) * 1000 / 200
    return dict(ckpt=Path(ckpt).name, params=net.n_params(), layers=cfg.n_layers, d_model=cfg.d_model, window=W,
                full_ms_med=float(np.median(full)), full_ms_p90=float(np.percentile(full, 90)),
                inc_ms_med=float(np.median(inc)), inc_ms_p90=float(np.percentile(inc, 90)), inc_sustained_ms=float(sust))


if __name__ == "__main__":
    ckpts = sys.argv[1:] or ["runs/seq_all_M16L8_v10.pt"]
    out = []
    for dev in ["cuda", "cpu"]:
        for c in ckpts:
            r = bench(c, torch.device(dev), iters=40 if dev == "cuda" else 15)
            r["device"] = dev
            out.append(r)
            print(json.dumps(r), flush=True)
    Path("runs/latency_bench.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
