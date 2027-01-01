"""Parallel C++ data generation + MPS/CPU training for V11 FastPolicy and Belief11."""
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

DS = 96
DA = 64
FH1 = 64
FH2 = 24
MAX_M = 28
BF = 72
BH = 20
BELIEF_ALTS = 16


def _gen_fast_chunk(args):
    seed, deals = args
    lib = build("distill_data")
    lib.generate_fast_data.argtypes = [
        PTR, PTR, PTR, ct.c_uint64, INT, INT, PTR, PTR, PTR, PTR, PTR, PTR
    ]
    prior = v9_prior()
    weights = v10_weights()
    cfg = json.loads((V10_BENCH / "settings.json").read_text())["parameters"]
    settings = (ct.c_float * 4)(*cfg)
    max_rows = deals * 60
    states = np.empty((max_rows, DS), dtype=np.float32)
    actions = np.empty((max_rows, MAX_M, DA), dtype=np.float32)
    scores = np.empty((max_rows, MAX_M), dtype=np.float32)
    counts = np.empty(max_rows, dtype=np.int32)
    chosen = np.empty(max_rows, dtype=np.int32)
    outcomes = np.empty(max_rows, dtype=np.float32)
    n = lib.generate_fast_data(
        prior, weights, settings, seed, deals, max_rows,
        states.ctypes.data, actions.ctypes.data, scores.ctypes.data,
        counts.ctypes.data, chosen.ctypes.data, outcomes.ctypes.data,
    )
    return (
        states[:n].astype(np.float16),
        actions[:n].astype(np.float16),
        scores[:n].astype(np.float16),
        counts[:n].copy(),
        chosen[:n].copy(),
        outcomes[:n].copy(),
    )


def _gen_belief_chunk(args):
    seed, deals = args
    lib = build("distill_data")
    lib.generate_belief_data.argtypes = [PTR, PTR, PTR, ct.c_uint64, INT, INT, PTR]
    prior = v9_prior()
    weights = v10_weights()
    cfg = json.loads((V10_BENCH / "settings.json").read_text())["parameters"]
    settings = (ct.c_float * 4)(*cfg)
    max_groups = deals * 10
    buf = np.empty((max_groups, BELIEF_ALTS, 3, BF), dtype=np.float32)
    n = lib.generate_belief_data(prior, weights, settings, seed, deals, max_groups, buf.ctypes.data)
    return buf[:n].astype(np.float16)


class FastTorchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.ws = nn.Parameter(torch.empty(DS, FH1))
        self.b1 = nn.Parameter(torch.zeros(FH1))
        self.wa = nn.Parameter(torch.empty(DA, FH1))
        self.w2 = nn.Parameter(torch.empty(FH1, FH2))
        self.b2 = nn.Parameter(torch.zeros(FH2))
        self.w3 = nn.Parameter(torch.empty(FH2))
        self.b3 = nn.Parameter(torch.zeros(1))
        self.skip = nn.Parameter(torch.zeros(DA))
        self.wv = nn.Parameter(torch.empty(FH1))
        self.bv = nn.Parameter(torch.zeros(1))
        nn.init.kaiming_uniform_(self.ws, a=0.0, nonlinearity="relu")
        nn.init.kaiming_uniform_(self.wa, a=0.0, nonlinearity="relu")
        nn.init.kaiming_uniform_(self.w2, a=0.0, nonlinearity="relu")
        nn.init.normal_(self.w3, 0.0, 0.05)
        nn.init.normal_(self.wv, 0.0, 0.05)

    def forward(self, s, a):
        # s: [B, DS], a: [B, M, DA]
        h1_base = s @ self.ws + self.b1  # [B, FH1]
        sv = F.relu(h1_base) @ self.wv + self.bv  # [B]
        h1 = F.relu(h1_base.unsqueeze(1) + a @ self.wa)  # [B, M, FH1]
        h2 = F.relu(h1 @ self.w2 + self.b2)  # [B, M, FH2]
        logits = h2 @ self.w3 + self.b3 + a @ self.skip  # [B, M]
        return logits, sv

    def export_bytes(self) -> np.ndarray:
        parts = [
            self.ws, self.b1, self.wa, self.w2, self.b2,
            self.w3, self.b3, self.skip, self.wv, self.bv,
        ]
        return np.concatenate([p.detach().cpu().numpy().astype("<f4").ravel() for p in parts])


class BeliefTorchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(BF, BH))
        self.b1 = nn.Parameter(torch.zeros(BH))
        self.w2 = nn.Parameter(torch.empty(BH))
        self.linear = nn.Parameter(torch.zeros(BF))
        nn.init.kaiming_uniform_(self.w1, a=0.0, nonlinearity="relu")
        nn.init.normal_(self.w2, 0.0, 0.05)

    def forward(self, x):
        # x: [B, ALTS, 3, BF]
        h = F.relu(x @ self.w1 + self.b1)  # [B, ALTS, 3, BH]
        seat_score = h @ self.w2 + x @ self.linear  # [B, ALTS, 3]
        # Mask empty seats (all-zero rows)
        nonzero = (x.abs().sum(-1) > 0).float()
        return (seat_score * nonzero).sum(-1)  # [B, ALTS]

    def export_bytes(self) -> np.ndarray:
        parts = [self.w1, self.b1, self.w2, self.linear]
        return np.concatenate([p.detach().cpu().numpy().astype("<f4").ravel() for p in parts])


def train_fast(out_dir: Path, deals: int, valid_deals: int, workers: int, epochs: int, seed: int):
    t0 = time.monotonic()
    # Ensure compiled once before spawning
    build("distill_data")
    print(f"[FastPolicy] Generating {deals} train + {valid_deals} valid deals on {workers} workers...", flush=True)
    chunk_deals = (deals + workers - 1) // workers
    tasks = [(seed + 100000 * i, min(chunk_deals, deals - i * chunk_deals))
             for i in range(workers) if i * chunk_deals < deals]
    v_tasks = [(seed + 9000000 + 100000 * i, max(1, valid_deals // 4)) for i in range(4)]

    with ProcessPoolExecutor(workers) as ex:
        tr_chunks = list(ex.map(_gen_fast_chunk, tasks))
        va_chunks = list(ex.map(_gen_fast_chunk, v_tasks))

    def cat(chunks):
        return tuple(np.concatenate([c[i] for c in chunks], axis=0) for i in range(6))

    tr_s, tr_a, tr_sc, tr_cnt, tr_ch, tr_out = cat(tr_chunks)
    va_s, va_a, va_sc, va_cnt, va_ch, va_out = cat(va_chunks)
    print(f"[FastPolicy] Generated train={len(tr_s)} valid={len(va_s)} rows in {time.monotonic()-t0:.1f}s", flush=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    net = FastTorchNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3.5e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1.5e-4)
    bs = 1024
    arange_m = torch.arange(MAX_M, device=device)

    def eval_split(s_np, a_np, sc_np, cnt_np, ch_np, out_np):
        net.eval()
        tot_loss = tot_top1 = tot_top3 = tot_vmse = tot_n = 0.0
        with torch.no_grad():
            for i in range(0, len(s_np), 2048):
                s = torch.from_numpy(s_np[i:i+2048]).to(device, dtype=torch.float32)
                a = torch.from_numpy(a_np[i:i+2048]).to(device, dtype=torch.float32)
                sc = torch.from_numpy(sc_np[i:i+2048]).to(device, dtype=torch.float32)
                cnt = torch.from_numpy(cnt_np[i:i+2048]).to(device)
                ch = torch.from_numpy(ch_np[i:i+2048]).to(device, dtype=torch.long)
                out = torch.from_numpy(out_np[i:i+2048]).to(device, dtype=torch.float32)
                mask = arange_m.unsqueeze(0) < cnt.unsqueeze(1)
                logits, sv = net(s, a)
                logits = logits.masked_fill(~mask, -1e9)
                t_probs = F.softmax((sc / 0.35).masked_fill(~mask, -1e9), dim=-1)
                log_p = F.log_softmax(logits, dim=-1)
                kl = -(t_probs * log_p).sum(-1).mean()
                ce = F.cross_entropy(logits, ch)
                vmse = F.mse_loss(sv, out)
                loss = 0.65 * kl + 0.35 * ce + 0.04 * vmse
                b = len(s)
                tot_loss += loss.item() * b
                tot_top1 += (logits.argmax(-1) == ch).float().sum().item()
                top3 = logits.topk(min(3, MAX_M), dim=-1).indices
                tot_top3 += (top3 == ch.unsqueeze(1)).any(-1).float().sum().item()
                tot_vmse += vmse.item() * b
                tot_n += b
        return tot_loss / tot_n, tot_top1 / tot_n, tot_top3 / tot_n, tot_vmse / tot_n

    best_loss = 1e9
    best_arr = None
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(len(tr_s))
        for i in range(0, len(tr_s), bs):
            idx = perm[i:i+bs]
            s = torch.from_numpy(tr_s[idx]).to(device, dtype=torch.float32)
            a = torch.from_numpy(tr_a[idx]).to(device, dtype=torch.float32)
            sc = torch.from_numpy(tr_sc[idx]).to(device, dtype=torch.float32)
            cnt = torch.from_numpy(tr_cnt[idx]).to(device)
            ch = torch.from_numpy(tr_ch[idx]).to(device, dtype=torch.long)
            out = torch.from_numpy(tr_out[idx]).to(device, dtype=torch.float32)
            mask = arange_m.unsqueeze(0) < cnt.unsqueeze(1)

            logits, sv = net(s, a)
            logits = logits.masked_fill(~mask, -1e9)
            t_probs = F.softmax((sc / 0.35).masked_fill(~mask, -1e9), dim=-1)
            log_p = F.log_softmax(logits, dim=-1)
            kl = -(t_probs * log_p).sum(-1).mean()
            ce = F.cross_entropy(logits, ch)
            vmse = F.mse_loss(sv, out)
            loss = 0.65 * kl + 0.35 * ce + 0.04 * vmse

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        vloss, top1, top3, vmse = eval_split(va_s, va_a, va_sc, va_cnt, va_ch, va_out)
        if vloss < best_loss:
            best_loss = vloss
            best_arr = net.export_bytes()
        if ep in (1, 5, 10, 15, 20, epochs) or vloss == best_loss:
            print(f"[FastPolicy] ep={ep:2d} {time.monotonic()-t0:5.1f}s vloss={vloss:.4f} top1={100*top1:.2f}% top3={100*top3:.2f}% vmse={vmse:.3f}", flush=True)

    out_path = out_dir / "fast-v1.bin"
    assert len(best_arr) == build("distill_data").fast_params()
    assert np.isfinite(best_arr).all()
    best_arr.tofile(out_path)
    print(f"[FastPolicy] Saved {out_path} ({out_path.stat().st_size} bytes)", flush=True)


def train_belief(out_dir: Path, deals: int, valid_deals: int, workers: int, epochs: int, seed: int):
    t0 = time.monotonic()
    build("distill_data")
    print(f"[Belief11] Generating {deals} train + {valid_deals} valid deals on {workers} workers...", flush=True)
    chunk_deals = (deals + workers - 1) // workers
    tasks = [(seed + 200000 * i, min(chunk_deals, deals - i * chunk_deals))
             for i in range(workers) if i * chunk_deals < deals]
    v_tasks = [(seed + 8000000 + 200000 * i, max(1, valid_deals // 4)) for i in range(4)]

    with ProcessPoolExecutor(workers) as ex:
        tr_chunks = list(ex.map(_gen_belief_chunk, tasks))
        va_chunks = list(ex.map(_gen_belief_chunk, v_tasks))

    tr_x = np.concatenate(tr_chunks, axis=0)
    va_x = np.concatenate(va_chunks, axis=0)
    print(f"[Belief11] Generated train={len(tr_x)} valid={len(va_x)} groups in {time.monotonic()-t0:.1f}s", flush=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    net = BeliefTorchNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=6e-3, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=2e-4)
    bs = 512

    def eval_split(x_np):
        net.eval()
        tot_loss = tot_acc16 = tot_acc8 = tot_n = 0.0
        with torch.no_grad():
            for i in range(0, len(x_np), 1024):
                x = torch.from_numpy(x_np[i:i+1024]).to(device, dtype=torch.float32)
                logits = net(x)
                y = torch.zeros(len(x), dtype=torch.long, device=device)
                loss = F.cross_entropy(logits, y)
                tot_loss += loss.item() * len(x)
                tot_acc16 += (logits.argmax(-1) == 0).float().sum().item()
                tot_acc8 += (logits[:, :8].argmax(-1) == 0).float().sum().item()
                tot_n += len(x)
        return tot_loss / tot_n, tot_acc16 / tot_n, tot_acc8 / tot_n

    best_loss = 1e9
    best_arr = None
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(len(tr_x))
        for i in range(0, len(tr_x), bs):
            idx = perm[i:i+bs]
            x = torch.from_numpy(tr_x[idx]).to(device, dtype=torch.float32)
            logits = net(x)
            y = torch.zeros(len(x), dtype=torch.long, device=device)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        vloss, acc16, acc8 = eval_split(va_x)
        if vloss < best_loss:
            best_loss = vloss
            best_arr = net.export_bytes()
        if ep in (1, 5, 10, 15, epochs) or vloss == best_loss:
            print(f"[Belief11] ep={ep:2d} {time.monotonic()-t0:5.1f}s vloss={vloss:.4f} acc16={100*acc16:.2f}% acc8={100*acc8:.2f}%", flush=True)

    out_path = out_dir / "belief-v1.bin"
    assert len(best_arr) == build("distill_data").belief_params()
    assert np.isfinite(best_arr).all()
    best_arr.tofile(out_path)
    print(f"[Belief11] Saved {out_path} ({out_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-deals", type=int, default=8000)
    ap.add_argument("--belief-deals", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--seed", type=int, default=11100001)
    ap.add_argument("--only", choices=["all", "fast", "belief"], default="all")
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.only in ("all", "fast"):
        train_fast(CACHE, args.fast_deals, 640, args.workers, args.epochs, args.seed)
    if args.only in ("all", "belief"):
        train_belief(CACHE, args.belief_deals, 1040, args.workers, 18, args.seed + 500000)
