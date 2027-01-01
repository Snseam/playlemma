"""Expert Iteration trainer: generates V11-Search self-play data across diverse lobbies,
then trains V11-Net (2-seed ensemble), FastPolicy-v2 (ReLU), and Belief11-v2 (ReLU) on MPS."""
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
from .player_v2 import V11Config
from .train_fast import (
    BELIEF_ALTS, BF, DA, DS, MAX_M, BeliefTorchNet, FastTorchNet,
)

N11_DIMS = 560
N11_H1 = 192
N11_H2 = 112
N11_OUT = 12
MAX_NET_CANDS = 10


def _gen_expert_chunk(args):
    seed, deals, fast_path, belief_path, net_paths, base_samples = args
    lib = build("teacher")
    lib.generate_expert_data.argtypes = [
        PTR, PTR, PTR, PTR, PTR, PTR, PTR, ct.c_uint64, INT,
        INT, PTR, PTR, PTR, PTR,
        INT, PTR, PTR, PTR, PTR, PTR,
        INT, PTR, PTR,
    ]
    prior = v9_prior()
    v10w = v10_weights()
    v10cfg = (ct.c_float * 4)(*json.loads((V10_BENCH / "settings.json").read_text())["parameters"])
    fast_b = Path(fast_path).read_bytes()
    belief_b = Path(belief_path).read_bytes()
    v11_b = None
    if net_paths:
        v11_b = Path(net_paths[0]).read_bytes() + Path(net_paths[1]).read_bytes()

    cfg = V11Config(
        baseSamples=base_samples,
        beta=0.55,
        priorWeight=0.35 if v11_b is None else 0.45,
        valueWeight=0.20 if v11_b is None else 0.25,
        sePenalty=0.26,
        switchBias=0.02,
        winBonus=1.0,
        skipGap=0.0,
        netUtilW=0.55,
        netDistW=0.45,
        netLogitW=0.25,
        netDisagree=0.12,
        v10Anchor=0.15,
        chainLen=3,
        useEndgame=1,
        flatSearch=1,
    )

    max_net = deals * 48
    max_fast = deals * 48
    max_bel = deals * 8

    net_x = np.empty((max_net, MAX_NET_CANDS, N11_DIMS), dtype=np.float32)
    net_u = np.empty((max_net, MAX_NET_CANDS), dtype=np.float32)
    net_e = np.empty((max_net, MAX_NET_CANDS), dtype=np.int32)
    net_m = np.empty((max_net, 4), dtype=np.int32)

    fast_s = np.empty((max_fast, DS), dtype=np.float32)
    fast_a = np.empty((max_fast, MAX_M, DA), dtype=np.float32)
    fast_sc = np.empty((max_fast, MAX_M), dtype=np.float32)
    fast_m = np.empty((max_fast, 2), dtype=np.int32)
    fast_o = np.empty(max_fast, dtype=np.float32)

    bel_x = np.empty((max_bel, BELIEF_ALTS, 3, BF), dtype=np.float32)
    counts = (INT * 3)()

    rc = lib.generate_expert_data(
        prior, v10w, v10cfg, fast_b, belief_b, v11_b, ct.byref(cfg),
        seed, deals,
        max_net, net_x.ctypes.data, net_u.ctypes.data, net_e.ctypes.data, net_m.ctypes.data,
        max_fast, fast_s.ctypes.data, fast_a.ctypes.data, fast_sc.ctypes.data,
        fast_m.ctypes.data, fast_o.ctypes.data,
        max_bel, bel_x.ctypes.data, counts,
    )
    if rc != 0:
        raise RuntimeError(f"generate_expert_data failed: {rc}")
    nn_c, nf_c, nb_c = counts[0], counts[1], counts[2]
    return (
        net_x[:nn_c].astype(np.float16),
        net_u[:nn_c].astype(np.float32),
        net_e[:nn_c].copy(),
        net_m[:nn_c].copy(),
        fast_s[:nf_c].astype(np.float16),
        fast_a[:nf_c].astype(np.float16),
        fast_sc[:nf_c].astype(np.float16),
        fast_m[:nf_c].copy(),
        fast_o[:nf_c].copy(),
        bel_x[:nb_c].astype(np.float16),
    )


class V11TorchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(N11_DIMS, N11_H1))
        self.b1 = nn.Parameter(torch.zeros(N11_H1))
        self.wr = nn.Parameter(torch.empty(N11_H1, N11_H1))
        self.br = nn.Parameter(torch.zeros(N11_H1))
        self.w2 = nn.Parameter(torch.empty(N11_H1, N11_H2))
        self.b2 = nn.Parameter(torch.zeros(N11_H2))
        self.w3 = nn.Parameter(torch.empty(N11_H2, N11_OUT))
        self.b3 = nn.Parameter(torch.zeros(N11_OUT))
        nn.init.kaiming_uniform_(self.w1, a=0.0, nonlinearity="relu")
        nn.init.kaiming_uniform_(self.wr, a=0.0, nonlinearity="relu")
        nn.init.kaiming_uniform_(self.w2, a=0.0, nonlinearity="relu")
        nn.init.normal_(self.w3, 0.0, 0.02)

    def forward(self, x):
        # x: [B, K, N11_DIMS]
        h1 = F.silu(x @ self.w1 + self.b1)
        hr = F.silu(h1 @ self.wr + self.br) + h1
        h2 = F.silu(hr @ self.w2 + self.b2)
        return h2 @ self.w3 + self.b3  # [B, K, 12]

    def export_bytes(self) -> np.ndarray:
        parts = [self.w1, self.b1, self.wr, self.br, self.w2, self.b2, self.w3, self.b3]
        return np.concatenate([p.detach().cpu().numpy().astype("<f4").ravel() for p in parts])


def v11_loss(out, u_target, eval_n, meta, util_vec):
    # out: [B, K, 12], u_target: [B, K], eval_n: [B, K], meta: [B, 4] (nCands, chosenIdx, actualNet, actualFirst)
    B, K, _ = out.shape
    mask = eval_n > 0  # [B, K]
    cnt = mask.float().sum(-1).clamp(min=2.0)  # [B]
    chosen = meta[:, 1].long()  # [B]
    actual_net = meta[:, 2].long()
    net_cls = actual_net + 3 - (actual_net > 0).long()  # 0..5
    first_cls = meta[:, 3].long()  # 0..3

    # 1. Centered multi-world utility regression (sharp within-position candidate ordering!)
    pred_u = out[:, :, 10]
    err = (pred_u - u_target) * mask.float()
    mean_err = err.sum(-1, keepdim=True) / cnt.unsqueeze(-1)
    centered_mse = (((err - mean_err) ** 2) * mask.float()).sum(-1) / (cnt - 1.0)
    abs_mse = (err ** 2).sum(-1) / cnt

    # 2. Listwise policy imitation (cross-entropy on teacher choice + soft KL on search utilities!)
    s_logits = out[:, :, 11].masked_fill(~mask, -1e9)
    ce_policy = F.cross_entropy(s_logits, chosen)
    t_soft = F.softmax((u_target / 0.40).masked_fill(~mask, -1e9), dim=-1)
    kl_policy = -(t_soft * F.log_softmax(s_logits, dim=-1)).sum(-1).mean()

    # 3. Distributional outcome heads on the chosen move (actual game outcome!)
    rows = torch.arange(B, device=out.device)
    chosen_out = out[rows, chosen]  # [B, 12]
    ce_net = F.cross_entropy(chosen_out[:, :6], net_cls)
    ce_first = F.cross_entropy(chosen_out[:, 6:10], first_cls)

    # 4. Also supervise distributional expected utility across ALL candidates against multi-world u_target!
    dist_u = F.softmax(out[:, :, :6], dim=-1) @ util_vec  # [B, K]
    derr = (dist_u - u_target) * mask.float()
    dmean = derr.sum(-1, keepdim=True) / cnt.unsqueeze(-1)
    dist_centered = (((derr - dmean) ** 2) * mask.float()).sum(-1) / (cnt - 1.0)

    total = (
        1.00 * centered_mse.mean()
        + 0.22 * abs_mse.mean()
        + 0.60 * dist_centered.mean()
        + 0.35 * ce_policy
        + 0.35 * kl_policy
        + 0.35 * ce_net
        + 0.25 * ce_first
    )
    return total, centered_mse.mean(), ce_policy, ce_net


def train_v11_member(tr_data, va_data, seed: int, epochs: int, out_path: Path, tag: str):
    t0 = time.monotonic()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    net = V11TorchNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1.2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1.5e-4)
    util_vec = torch.tensor([-4.0, -3.0, -2.0, 2.0, 3.0, 4.0], device=device)

    tr_x, tr_u, tr_e, tr_m = tr_data
    va_x, va_u, va_e, va_m = va_data
    bs = 512

    @torch.no_grad()
    def eval_va():
        net.eval()
        tl = tc = tp = tn = acc = gain = ntot = 0.0
        for i in range(0, len(va_x), 1024):
            x = torch.from_numpy(va_x[i:i+1024]).to(device, dtype=torch.float32)
            u = torch.from_numpy(va_u[i:i+1024]).to(device, dtype=torch.float32)
            e = torch.from_numpy(va_e[i:i+1024]).to(device)
            m = torch.from_numpy(va_m[i:i+1024]).to(device)
            out = net(x)
            loss, cmse, cep, cen = v11_loss(out, u, e, m, util_vec)
            b = len(x)
            tl += loss.item() * b
            tc += cmse.item() * b
            tp += cep.item() * b
            tn += cen.item() * b
            # Measure combined score pick quality vs candidate 0 (prior #1)
            mask = e > 0
            dist_u = F.softmax(out[:, :, :6], dim=-1) @ util_vec
            comb = (0.55 * out[:, :, 10] + 0.45 * dist_u + 0.25 * out[:, :, 11]).masked_fill(~mask, -1e9)
            pick = comb.argmax(-1)
            acc += (pick == m[:, 1].long()).float().sum().item()
            rows = torch.arange(b, device=device)
            gain += (u[rows, pick] - u[:, 0]).sum().item()
            ntot += b
        return tl / ntot, tc / ntot, tp / ntot, tn / ntot, acc / ntot, gain / ntot

    best_loss = 1e9
    best_arr = None
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(len(tr_x))
        for i in range(0, len(tr_x), bs):
            idx = perm[i:i+bs]
            x = torch.from_numpy(tr_x[idx]).to(device, dtype=torch.float32)
            u = torch.from_numpy(tr_u[idx]).to(device, dtype=torch.float32)
            e = torch.from_numpy(tr_e[idx]).to(device)
            m = torch.from_numpy(tr_m[idx]).to(device)
            loss, *_ = v11_loss(net(x), u, e, m, util_vec)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        vl, vc, vp, vn, vacc, vgain = eval_va()
        if vl < best_loss:
            best_loss = vl
            best_arr = net.export_bytes()
        if ep in (1, 4, 8, 12, 16, epochs) or vl == best_loss:
            print(f"[{tag}] ep={ep:2d} {time.monotonic()-t0:5.1f}s vloss={vl:.4f} cmse={vc:.4f} cep={vp:.4f} cen={vn:.4f} acc={100*vacc:.2f}% u_gain={vgain:+.4f}", flush=True)

    assert len(best_arr) == build("player_v2").v11_net_params()
    assert np.isfinite(best_arr).all()
    best_arr.tofile(out_path)
    print(f"[{tag}] Saved {out_path} ({out_path.stat().st_size} bytes)", flush=True)


def train_fast_from_expert(tr_fast, va_fast, seed: int, epochs: int, out_path: Path):
    t0 = time.monotonic()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    net = FastTorchNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3.5e-3, weight_decay=2.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1.5e-4)
    arange_m = torch.arange(MAX_M, device=device)

    tr_s, tr_a, tr_sc, tr_m, tr_o = tr_fast
    va_s, va_a, va_sc, va_m, va_o = va_fast
    bs = 1024

    @torch.no_grad()
    def eval_va():
        net.eval()
        tl = top1 = top3 = ntot = 0.0
        for i in range(0, len(va_s), 2048):
            s = torch.from_numpy(va_s[i:i+2048]).to(device, dtype=torch.float32)
            a = torch.from_numpy(va_a[i:i+2048]).to(device, dtype=torch.float32)
            sc = torch.from_numpy(va_sc[i:i+2048]).to(device, dtype=torch.float32)
            cnt = torch.from_numpy(va_m[i:i+2048, 0]).to(device)
            ch = torch.from_numpy(va_m[i:i+2048, 1]).to(device, dtype=torch.long)
            o = torch.from_numpy(va_o[i:i+2048]).to(device, dtype=torch.float32)
            mask = arange_m.unsqueeze(0) < cnt.unsqueeze(1)
            logits, sv = net(s, a)
            logits = logits.masked_fill(~mask, -1e9)
            t_probs = F.softmax((sc / 0.40).masked_fill(~mask, -1e9), dim=-1)
            kl = -(t_probs * F.log_softmax(logits, dim=-1)).sum(-1).mean()
            ce = F.cross_entropy(logits, ch)
            vmse = F.mse_loss(sv, o)
            loss = 0.55 * kl + 0.45 * ce + 0.04 * vmse
            b = len(s)
            tl += loss.item() * b
            top1 += (logits.argmax(-1) == ch).float().sum().item()
            t3 = logits.topk(3, dim=-1).indices
            top3 += (t3 == ch.unsqueeze(1)).any(-1).float().sum().item()
            ntot += b
        return tl / ntot, top1 / ntot, top3 / ntot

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
            cnt = torch.from_numpy(tr_m[idx, 0]).to(device)
            ch = torch.from_numpy(tr_m[idx, 1]).to(device, dtype=torch.long)
            o = torch.from_numpy(tr_o[idx]).to(device, dtype=torch.float32)
            mask = arange_m.unsqueeze(0) < cnt.unsqueeze(1)
            logits, sv = net(s, a)
            logits = logits.masked_fill(~mask, -1e9)
            t_probs = F.softmax((sc / 0.40).masked_fill(~mask, -1e9), dim=-1)
            kl = -(t_probs * F.log_softmax(logits, dim=-1)).sum(-1).mean()
            ce = F.cross_entropy(logits, ch)
            vmse = F.mse_loss(sv, o)
            loss = 0.55 * kl + 0.45 * ce + 0.04 * vmse
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        vl, t1, t3 = eval_va()
        if vl < best_loss:
            best_loss = vl
            best_arr = net.export_bytes()
        if ep in (1, 5, 10, 15, epochs) or vl == best_loss:
            print(f"[FastV2] ep={ep:2d} {time.monotonic()-t0:5.1f}s vloss={vl:.4f} top1={100*t1:.2f}% top3={100*t3:.2f}%", flush=True)
    assert np.isfinite(best_arr).all()
    best_arr.tofile(out_path)
    print(f"[FastV2] Saved {out_path} ({out_path.stat().st_size} bytes)", flush=True)


def train_belief_from_expert(tr_bel, va_bel, seed: int, epochs: int, out_path: Path):
    t0 = time.monotonic()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    net = BeliefTorchNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=6e-3, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=2e-4)
    bs = 512

    @torch.no_grad()
    def eval_va():
        net.eval()
        tl = a16 = a8 = ntot = 0.0
        for i in range(0, len(va_bel), 1024):
            x = torch.from_numpy(va_bel[i:i+1024]).to(device, dtype=torch.float32)
            logits = net(x)
            y = torch.zeros(len(x), dtype=torch.long, device=device)
            tl += F.cross_entropy(logits, y).item() * len(x)
            a16 += (logits.argmax(-1) == 0).float().sum().item()
            a8 += (logits[:, :8].argmax(-1) == 0).float().sum().item()
            ntot += len(x)
        return tl / ntot, a16 / ntot, a8 / ntot

    best_loss = 1e9
    best_arr = None
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(len(tr_bel))
        for i in range(0, len(tr_bel), bs):
            idx = perm[i:i+bs]
            x = torch.from_numpy(tr_bel[idx]).to(device, dtype=torch.float32)
            y = torch.zeros(len(x), dtype=torch.long, device=device)
            loss = F.cross_entropy(net(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        vl, a16, a8 = eval_va()
        if vl < best_loss:
            best_loss = vl
            best_arr = net.export_bytes()
        if ep in (1, 6, 12, epochs) or vl == best_loss:
            print(f"[BeliefV2] ep={ep:2d} {time.monotonic()-t0:5.1f}s vloss={vl:.4f} acc16={100*a16:.2f}% acc8={100*a8:.2f}%", flush=True)
    assert np.isfinite(best_arr).all()
    best_arr.tofile(out_path)
    print(f"[BeliefV2] Saved {out_path} ({out_path.stat().st_size} bytes)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deals", type=int, default=3200)
    ap.add_argument("--valid-deals", type=int, default=320)
    ap.add_argument("--base-samples", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--seed", type=int, default=11300001)
    ap.add_argument("--fast-in", type=Path, default=CACHE / "fast-v1.bin")
    ap.add_argument("--belief-in", type=Path, default=CACHE / "belief-v1.bin")
    ap.add_argument("--net-in", type=str, default="")
    ap.add_argument("--tag", type=str, default="iter1")
    args = ap.parse_args()

    t0 = time.monotonic()
    build("teacher")
    build("player_v2")
    net_paths = tuple(args.net_in.split(",")) if args.net_in else None

    print(f"[Expert {args.tag}] Generating {args.deals} train + {args.valid_deals} valid deals "
          f"(base_samples={args.base_samples}, workers={args.workers})...", flush=True)

    # Split into 2 * workers chunks for balanced parallel scheduling
    n_chunks = args.workers * 2
    chunk_d = (args.deals + n_chunks - 1) // n_chunks
    tr_tasks = [
        (args.seed + 100000 * i, min(chunk_d, args.deals - i * chunk_d),
         str(args.fast_in), str(args.belief_in), net_paths, args.base_samples)
        for i in range(n_chunks) if i * chunk_d < args.deals
    ]
    v_chunk = max(1, (args.valid_deals + 7) // 8)
    va_tasks = [
        (args.seed + 9000000 + 100000 * i, min(v_chunk, args.valid_deals - i * v_chunk),
         str(args.fast_in), str(args.belief_in), net_paths, args.base_samples)
        for i in range(8) if i * v_chunk < args.valid_deals
    ]

    with ProcessPoolExecutor(args.workers) as ex:
        tr_chunks = list(ex.map(_gen_expert_chunk, tr_tasks))
        va_chunks = list(ex.map(_gen_expert_chunk, va_tasks))

    def cat(chunks, idxs):
        return tuple(np.concatenate([c[i] for c in chunks], axis=0) for i in idxs)

    tr_net = cat(tr_chunks, (0, 1, 2, 3))
    va_net = cat(va_chunks, (0, 1, 2, 3))
    tr_fast = cat(tr_chunks, (4, 5, 6, 7, 8))
    va_fast = cat(va_chunks, (4, 5, 6, 7, 8))
    tr_bel = np.concatenate([c[9] for c in tr_chunks], axis=0)
    va_bel = np.concatenate([c[9] for c in va_chunks], axis=0)
    del tr_chunks, va_chunks

    print(f"[Expert {args.tag}] Generated in {time.monotonic()-t0:.1f}s: "
          f"net=({len(tr_net[0])}/{len(va_net[0])}), "
          f"fast=({len(tr_fast[0])}/{len(va_fast[0])}), "
          f"belief=({len(tr_bel)}/{len(va_bel)})", flush=True)

    out_dir = CACHE / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    # Train two independent seeds of V11-Net (splitting train or full train with different init & shuffle!)
    train_v11_member(tr_net, va_net, args.seed + 111, args.epochs, out_dir / "net1.bin", f"{args.tag}-net1")
    train_v11_member(tr_net, va_net, args.seed + 222, args.epochs, out_dir / "net2.bin", f"{args.tag}-net2")
    train_fast_from_expert(tr_fast, va_fast, args.seed + 333, 20, out_dir / "fast.bin")
    train_belief_from_expert(tr_bel, va_bel, args.seed + 444, 18, out_dir / "belief.bin")
    print(f"[Expert {args.tag}] ALL DONE in {time.monotonic()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
