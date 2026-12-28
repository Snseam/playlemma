"""Distill ReLU FastPolicy and Belief11 directly from trained V11 CoreNet self-play."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .build import CACHE, INT, PTR, V10 as V10_BENCH, build, v9_prior, v10_weights
from .train_cf import CoreSettingsCT
from .train_fast import BELIEF_ALTS, BF, DA, DS, MAX_M, BeliefTorchNet, FastTorchNet


def _gen_fast(args):
    seed, deals, fast_in, core_dir, cfg_vals = args
    lib = build("distill_core")
    lib.generate_fast_from_core.argtypes = [
        PTR, PTR, PTR, PTR, PTR, PTR, ct.c_uint64, INT, INT,
        PTR, PTR, PTR, PTR, PTR, PTR,
    ]
    prior, v10w = v9_prior(), v10_weights()
    v10cfg = (ct.c_float * 4)(*json.loads((V10_BENCH / "settings.json").read_text())["parameters"])
    fast_b = Path(fast_in).read_bytes()
    d = Path(core_dir)
    core_b = (d / "core1.bin").read_bytes() + (d / "core2.bin").read_bytes()
    ccfg = CoreSettingsCT(*cfg_vals)
    max_rows = deals * 60
    s = np.empty((max_rows, DS), dtype=np.float32)
    a = np.empty((max_rows, MAX_M, DA), dtype=np.float32)
    sc = np.empty((max_rows, MAX_M), dtype=np.float32)
    cnt = np.empty(max_rows, dtype=np.int32)
    ch = np.empty(max_rows, dtype=np.int32)
    out = np.empty(max_rows, dtype=np.float32)
    n = lib.generate_fast_from_core(
        prior, v10w, v10cfg, fast_b, core_b, ct.byref(ccfg),
        seed, deals, max_rows,
        s.ctypes.data, a.ctypes.data, sc.ctypes.data,
        cnt.ctypes.data, ch.ctypes.data, out.ctypes.data,
    )
    return (s[:n].astype(np.float16), a[:n].astype(np.float16), sc[:n].astype(np.float16),
            cnt[:n].copy(), ch[:n].copy(), out[:n].copy())


def _gen_belief(args):
    seed, deals, fast_in, core_dir, cfg_vals = args
    lib = build("distill_core")
    lib.generate_belief_from_core.argtypes = [
        PTR, PTR, PTR, PTR, PTR, PTR, ct.c_uint64, INT, INT, PTR,
    ]
    prior, v10w = v9_prior(), v10_weights()
    v10cfg = (ct.c_float * 4)(*json.loads((V10_BENCH / "settings.json").read_text())["parameters"])
    fast_b = Path(fast_in).read_bytes()
    d = Path(core_dir)
    core_b = (d / "core1.bin").read_bytes() + (d / "core2.bin").read_bytes()
    ccfg = CoreSettingsCT(*cfg_vals)
    max_groups = deals * 10
    buf = np.empty((max_groups, BELIEF_ALTS, 3, BF), dtype=np.float32)
    n = lib.generate_belief_from_core(
        prior, v10w, v10cfg, fast_b, core_b, ct.byref(ccfg),
        seed, deals, max_groups, buf.ctypes.data,
    )
    return buf[:n].astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("core_dir", type=Path)
    ap.add_argument("--fast-in", type=Path, default=CACHE / "fast-v1.bin")
    ap.add_argument("--fast-deals", type=int, default=8000)
    ap.add_argument("--belief-deals", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11800001)
    ap.add_argument("--anchor", type=float, default=0.35)
    args = ap.parse_args()

    build("distill_core")
    cfg_vals = (args.anchor, 2.0, 0.14, 0.01)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # 1. Distill FastPolicy (ReLU) from CoreNet
    t0 = time.monotonic()
    chunk = (args.fast_deals + args.workers - 1) // args.workers
    tasks = [(args.seed + 100000 * i, min(chunk, args.fast_deals - i * chunk),
              str(args.fast_in), str(args.core_dir), cfg_vals)
             for i in range(args.workers) if i * chunk < args.fast_deals]
    v_tasks = [(args.seed + 9000000 + 100000 * i, 160,
                str(args.fast_in), str(args.core_dir), cfg_vals) for i in range(4)]
    print(f"[FastCore] Generating {args.fast_deals} train + 640 valid deals from {args.core_dir}...", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        tr = list(ex.map(_gen_fast, tasks))
        va = list(ex.map(_gen_fast, v_tasks))
    cat = lambda cs: tuple(np.concatenate([c[i] for c in cs], axis=0) for i in range(6))
    tr_s, tr_a, tr_sc, tr_cnt, tr_ch, tr_out = cat(tr)
    va_s, va_a, va_sc, va_cnt, va_ch, va_out = cat(va)
    del tr, va
    print(f"[FastCore] Generated train={len(tr_s)} valid={len(va_s)} in {time.monotonic()-t0:.1f}s", flush=True)

    torch.manual_seed(args.seed)
    net = FastTorchNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3.5e-3, weight_decay=2e-3)
    epochs = 20
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1.5e-4)
    arange_m = torch.arange(MAX_M, device=device)

    @torch.no_grad()
    def eval_f():
        net.eval()
        tl = t1 = t3 = n = 0.0
        for i in range(0, len(va_s), 2048):
            s = torch.from_numpy(va_s[i:i+2048]).to(device, dtype=torch.float32)
            a = torch.from_numpy(va_a[i:i+2048]).to(device, dtype=torch.float32)
            sc = torch.from_numpy(va_sc[i:i+2048]).to(device, dtype=torch.float32)
            cnt = torch.from_numpy(va_cnt[i:i+2048]).to(device)
            ch = torch.from_numpy(va_ch[i:i+2048]).to(device, dtype=torch.long)
            o = torch.from_numpy(va_out[i:i+2048]).to(device, dtype=torch.float32)
            mask = arange_m.unsqueeze(0) < cnt.unsqueeze(1)
            logits, sv = net(s, a)
            logits = logits.masked_fill(~mask, -1e9)
            tp = F.softmax((sc / 0.35).masked_fill(~mask, -1e9), dim=-1)
            kl = -(tp * F.log_softmax(logits, dim=-1)).sum(-1).mean()
            ce = F.cross_entropy(logits, ch)
            loss = 0.65 * kl + 0.35 * ce + 0.04 * F.mse_loss(sv, o)
            b = len(s)
            tl += loss.item() * b
            t1 += (logits.argmax(-1) == ch).float().sum().item()
            t3 += (logits.topk(3, dim=-1).indices == ch.unsqueeze(1)).any(-1).float().sum().item()
            n += b
        return tl / n, t1 / n, t3 / n

    best_l, best_arr = 1e9, None
    rng = np.random.default_rng(args.seed)
    for ep in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(len(tr_s))
        for i in range(0, len(tr_s), 1024):
            idx = perm[i:i+1024]
            s = torch.from_numpy(tr_s[idx]).to(device, dtype=torch.float32)
            a = torch.from_numpy(tr_a[idx]).to(device, dtype=torch.float32)
            sc = torch.from_numpy(tr_sc[idx]).to(device, dtype=torch.float32)
            cnt = torch.from_numpy(tr_cnt[idx]).to(device)
            ch = torch.from_numpy(tr_ch[idx]).to(device, dtype=torch.long)
            o = torch.from_numpy(tr_out[idx]).to(device, dtype=torch.float32)
            mask = arange_m.unsqueeze(0) < cnt.unsqueeze(1)
            logits, sv = net(s, a)
            logits = logits.masked_fill(~mask, -1e9)
            tp = F.softmax((sc / 0.35).masked_fill(~mask, -1e9), dim=-1)
            loss = 0.65 * (-(tp * F.log_softmax(logits, dim=-1)).sum(-1).mean()) + 0.35 * F.cross_entropy(logits, ch) + 0.04 * F.mse_loss(sv, o)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        vl, t1, t3 = eval_f()
        if vl < best_l: best_l = vl; best_arr = net.export_bytes()
        if ep in (1, 5, 10, 15, epochs) or vl == best_l:
            print(f"[FastCore] ep={ep:2d} {time.monotonic()-t0:5.1f}s vloss={vl:.4f} top1={100*t1:.2f}% top3={100*t3:.2f}%", flush=True)
    (args.core_dir / "fast.bin").write_bytes(best_arr.tobytes())
    print(f"[FastCore] Saved {args.core_dir / 'fast.bin'}", flush=True)
    del tr_s, tr_a, tr_sc, tr_cnt, tr_ch, tr_out, va_s, va_a, va_sc, va_cnt, va_ch, va_out

    # 2. Fit Belief11 (ReLU) on CoreNet self-play
    t1 = time.monotonic()
    chunk = (args.belief_deals + args.workers - 1) // args.workers
    tasks = [(args.seed + 500000 + 100000 * i, min(chunk, args.belief_deals - i * chunk),
              str(args.core_dir / "fast.bin"), str(args.core_dir), cfg_vals)
             for i in range(args.workers) if i * chunk < args.belief_deals]
    v_tasks = [(args.seed + 8500000 + 100000 * i, 260,
                str(args.core_dir / "fast.bin"), str(args.core_dir), cfg_vals) for i in range(4)]
    print(f"[BeliefCore] Generating {args.belief_deals} train + 1040 valid deals...", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        tr_b = np.concatenate(list(ex.map(_gen_belief, tasks)), axis=0)
        va_b = np.concatenate(list(ex.map(_gen_belief, v_tasks)), axis=0)
    print(f"[BeliefCore] Generated train={len(tr_b)} valid={len(va_b)} in {time.monotonic()-t1:.1f}s", flush=True)

    torch.manual_seed(args.seed + 77)
    bnet = BeliefTorchNet().to(device)
    bopt = torch.optim.AdamW(bnet.parameters(), lr=6e-3, weight_decay=3e-3)
    bepochs = 18
    bsched = torch.optim.lr_scheduler.CosineAnnealingLR(bopt, bepochs, eta_min=2e-4)

    @torch.no_grad()
    def eval_b():
        bnet.eval()
        tl = a16 = a8 = n = 0.0
        for i in range(0, len(va_b), 1024):
            x = torch.from_numpy(va_b[i:i+1024]).to(device, dtype=torch.float32)
            logits = bnet(x)
            y = torch.zeros(len(x), dtype=torch.long, device=device)
            tl += F.cross_entropy(logits, y).item() * len(x)
            a16 += (logits.argmax(-1) == 0).float().sum().item()
            a8 += (logits[:, :8].argmax(-1) == 0).float().sum().item()
            n += len(x)
        return tl / n, a16 / n, a8 / n

    best_l, best_arr = 1e9, None
    for ep in range(1, bepochs + 1):
        bnet.train()
        perm = rng.permutation(len(tr_b))
        for i in range(0, len(tr_b), 512):
            idx = perm[i:i+512]
            x = torch.from_numpy(tr_b[idx]).to(device, dtype=torch.float32)
            y = torch.zeros(len(x), dtype=torch.long, device=device)
            loss = F.cross_entropy(bnet(x), y)
            bopt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(bnet.parameters(), 2.0)
            bopt.step()
        bsched.step()
        vl, a16, a8 = eval_b()
        if vl < best_l: best_l = vl; best_arr = bnet.export_bytes()
        if ep in (1, 6, 12, bepochs) or vl == best_l:
            print(f"[BeliefCore] ep={ep:2d} {time.monotonic()-t1:5.1f}s vloss={vl:.4f} acc16={100*a16:.2f}% acc8={100*a8:.2f}%", flush=True)
    (args.core_dir / "belief.bin").write_bytes(best_arr.tobytes())
    print(f"[BeliefCore] Saved {args.core_dir / 'belief.bin'}", flush=True)


if __name__ == "__main__":
    main()
