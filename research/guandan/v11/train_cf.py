"""Large-scale Paired Counterfactual Self-Play RL trainer for V11 CoreNet (R1 & R2).
Streams fp16 memmap datasets to disk so we can scale to 20,480+ deals (700k+ pairs = 1.4M+ actions)
with low RAM usage and blazing-fast Apple Silicon MPS GPU training!"""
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

N11_DIMS = 560
C11_H1 = 224
C11_H2 = 128
C11_BEL = 36
C11_HV = 96
C11_END = 10
BEL_GROUPS = (8, 8, 8, 8, 4)


class CoreSettingsCT(ct.Structure):
    _fields_ = [
        ("anchor", ct.c_float),
        ("bonus", ct.c_float),
        ("disagreement", ct.c_float),
        ("minimum", ct.c_float),
    ]


def _collect_chunk(args):
    chunk_id, seed, deals, max_per_deal, fast_path, core_paths, core_cfg_vals, out_dir = args
    lib = build("collect_cf")
    lib.collect_cf.argtypes = [
        PTR, PTR, PTR, PTR, PTR, PTR,
        ct.c_uint64, INT, INT, INT,
        PTR, PTR, PTR, PTR,
    ]
    prior = v9_prior()
    v10w = v10_weights()
    v10cfg = (ct.c_float * 4)(*json.loads((V10_BENCH / "settings.json").read_text())["parameters"])
    fast_b = Path(fast_path).read_bytes()
    core_b = None
    if core_paths:
        core_b = Path(core_paths[0]).read_bytes() + Path(core_paths[1]).read_bytes()
    core_cfg = CoreSettingsCT(*core_cfg_vals)

    max_pairs = deals * max_per_deal
    x = np.empty((max_pairs, 2, N11_DIMS), dtype=np.float32)
    y = np.empty((max_pairs, 2, 7), dtype=np.int32)
    base = np.empty((max_pairs, 2), dtype=np.float32)
    stats = (INT * 4)()

    n = lib.collect_cf(
        prior, v10w, v10cfg, fast_b, core_b, ct.byref(core_cfg),
        seed, deals, max_per_deal, max_pairs,
        x.ctypes.data, y.ctypes.data, base.ctypes.data, stats,
    )
    out = Path(out_dir)
    np.save(out / f"x_{chunk_id:03d}.npy", x[:n].astype(np.float16))
    np.save(out / f"y_{chunk_id:03d}.npy", y[:n].astype(np.int8))
    np.save(out / f"b_{chunk_id:03d}.npy", base[:n].astype(np.float16))
    return chunk_id, int(stats[0]), int(stats[1]), int(stats[2]), int(stats[3])


def generate_partition(name: str, seed: int, deals: int, max_per_deal: int,
                       workers: int, fast_path: Path, core_paths, core_cfg_vals):
    t0 = time.monotonic()
    build("collect_cf")
    part_dir = CACHE / "cf_data" / name
    part_dir.mkdir(parents=True, exist_ok=True)
    meta_path = part_dir / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        print(f"[CF {name}] Reusing existing partition ({meta['pairs']} pairs)", flush=True)
        return part_dir, meta

    n_chunks = max(workers * 2, 16) if deals >= 1024 else max(1, min(workers, deals // 64 or 1))
    chunk_d = (deals + n_chunks - 1) // n_chunks
    tasks = [
        (i, seed + 100000 * i, min(chunk_d, deals - i * chunk_d), max_per_deal,
         str(fast_path), core_paths, core_cfg_vals, str(part_dir))
        for i in range(n_chunks) if i * chunk_d < deals
    ]
    print(f"[CF {name}] Generating {deals} deals ({len(tasks)} chunks, max {max_per_deal}/deal) on {workers} workers...", flush=True)
    tot_p = tot_nf = tot_wf = tot_cf = 0
    chunk_ids = []
    with ProcessPoolExecutor(workers) as ex:
        for cid, npairs, nf, wf, cf in ex.map(_collect_chunk, tasks):
            tot_p += npairs; tot_nf += nf; tot_wf += wf; tot_cf += cf
            chunk_ids.append((cid, npairs))
    chunk_ids.sort()

    # Merge into compact contiguous memmap files & remove chunk files
    x_mm = np.lib.format.open_memmap(part_dir / "x.npy", mode="w+", dtype=np.float16, shape=(tot_p, 2, N11_DIMS))
    y_mm = np.lib.format.open_memmap(part_dir / "y.npy", mode="w+", dtype=np.int8, shape=(tot_p, 2, 7))
    b_mm = np.lib.format.open_memmap(part_dir / "b.npy", mode="w+", dtype=np.float16, shape=(tot_p, 2))
    pos = 0
    for cid, npairs in chunk_ids:
        xf = part_dir / f"x_{cid:03d}.npy"
        yf = part_dir / f"y_{cid:03d}.npy"
        bf = part_dir / f"b_{cid:03d}.npy"
        x_mm[pos:pos+npairs] = np.load(xf)
        y_mm[pos:pos+npairs] = np.load(yf)
        b_mm[pos:pos+npairs] = np.load(bf)
        pos += npairs
        xf.unlink(); yf.unlink(); bf.unlink()
    del x_mm, y_mm, b_mm

    meta = dict(
        name=name, seed=seed, deals=deals, max_per_deal=max_per_deal,
        pairs=tot_p, net_flips=tot_nf, win_flips=tot_wf, ctrl_flips=tot_cf,
        seconds=round(time.monotonic() - t0, 1),
    )
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[CF {name}] Done in {meta['seconds']}s: {tot_p} pairs "
          f"(net_flips={tot_nf} [{100*tot_nf/tot_p:.1f}%], win_flips={tot_wf} [{100*tot_wf/tot_p:.1f}%])", flush=True)
    return part_dir, meta


class CoreTorchNet(nn.Module):
    def __init__(self, dropout: float = 0.08):
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(N11_DIMS, C11_H1))
        self.b1 = nn.Parameter(torch.zeros(C11_H1))
        self.wr = nn.Parameter(torch.empty(C11_H1, C11_H1))
        self.br = nn.Parameter(torch.zeros(C11_H1))
        self.w2 = nn.Parameter(torch.empty(C11_H1, C11_H2))
        self.b2 = nn.Parameter(torch.zeros(C11_H2))
        self.wb = nn.Parameter(torch.empty(C11_H2, C11_BEL))
        self.bb = nn.Parameter(torch.zeros(C11_BEL))
        self.wv = nn.Parameter(torch.empty(C11_H2 + C11_BEL, C11_HV))
        self.bv = nn.Parameter(torch.zeros(C11_HV))
        self.we = nn.Parameter(torch.empty(C11_HV, C11_END))
        self.be = nn.Parameter(torch.zeros(C11_END))
        self.drop = nn.Dropout(dropout)

        for p in (self.w1, self.wr, self.w2, self.wb, self.wv, self.we):
            nn.init.kaiming_uniform_(p, a=0.0, nonlinearity="relu")

    def forward(self, x):
        # x: [B, N11_DIMS]
        h1 = F.silu(x @ self.w1 + self.b1)
        h1_d = self.drop(h1)
        hr = F.silu(h1_d @ self.wr + self.br) + h1
        z = F.silu(self.drop(hr) @ self.w2 + self.b2)
        bel_logits = (z @ self.wb + self.bb).split(BEL_GROUPS, -1)
        bel_probs = torch.cat([g.softmax(-1) for g in bel_logits], -1)
        hv = F.silu(torch.cat([z, bel_probs], -1) @ self.wv + self.bv)
        out = self.drop(hv) @ self.we + self.be
        return (*bel_logits, out[:, 6:], out[:, :6])  # reg8, bomb8, fin8, sbomb8, init4, first4, net6

    def export_bytes(self) -> np.ndarray:
        parts = [
            self.w1, self.b1, self.wr, self.br, self.w2, self.b2,
            self.wb, self.bb, self.wv, self.bv, self.we, self.be,
        ]
        return np.concatenate([p.detach().cpu().numpy().astype("<f4").ravel() for p in parts])


def cf_loss(outputs, y, util_vec):
    # outputs: (reg8, bomb8, fin8, sbomb8, init4, first4, net6)
    # y: [2B, 7] -> (reg, bomb, fin, sbomb, init, first, net)
    target = y[:, 6]
    net_cls = target + 3 - (target > 0).long()
    ce = [F.cross_entropy(z, y[:, j] if j < 6 else net_cls) for j, z in enumerate(outputs)]
    utility = target.float() + target.sign().float()
    projected = outputs[-1].softmax(-1) @ util_vec
    residual = (projected - utility).view(-1, 2)
    pair_mse = (residual[:, 1] - residual[:, 0]).square().mean()

    # Selection loss mirrors V10: net6 CE + paired MSE + first4 CE!
    sel = ce[6] + 0.30 * pair_mse + 0.30 * ce[5]
    total = sel + 0.35 * ce[4] + 0.14 * (ce[0] + ce[1] + ce[2] + ce[3])
    return total, sel, ce, pair_mse


def train_member(train_dir: Path, valid_dir: Path, out_path: Path, seed: int,
                 epochs: int, lr: float, wd: float, dropout: float, tag: str,
                 bag_frac: float = 1.0):
    t0 = time.monotonic()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    util_vec = torch.tensor([-4.0, -3.0, -2.0, 2.0, 3.0, 4.0], device=device)

    tr_x = np.load(train_dir / "x.npy", mmap_mode="r")
    tr_y = np.load(train_dir / "y.npy", mmap_mode="r")
    va_x = np.load(valid_dir / "x.npy")
    va_y = np.load(valid_dir / "y.npy")
    va_b = np.load(valid_dir / "b.npy")
    rng = np.random.default_rng(seed)
    if bag_frac < 0.999:
        keep_n = int(len(tr_x) * bag_frac)
        bag_idx = np.sort(rng.choice(len(tr_x), size=keep_n, replace=False))
        tr_x = np.array(tr_x[bag_idx])
        tr_y = np.array(tr_y[bag_idx])
    elif tr_x.nbytes <= 2_200_000_000:
        tr_x = np.array(tr_x)
        tr_y = np.array(tr_y)
    n_tr = len(tr_x)
    n_va = len(va_x)
    print(f"[{tag}] Loaded train={n_tr} pairs, valid={n_va} pairs (device={device})", flush=True)

    net = CoreTorchNet(dropout=dropout).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr * 0.06)
    bs = 1024

    @torch.no_grad()
    def eval_va():
        net.eval()
        t_sel = t_mse = t_ce_net = t_ce_first = 0.0
        diffs = np.zeros((4, 3), dtype=np.float64)
        anchors = (0.15, 0.35, 0.55, 0.85)
        for i in range(0, n_va, 2048):
            x = torch.from_numpy(va_x[i:i+2048]).to(device, dtype=torch.float32).view(-1, N11_DIMS)
            y = torch.from_numpy(va_y[i:i+2048]).to(device, dtype=torch.long).view(-1, 7)
            b_sc = torch.from_numpy(va_b[i:i+2048]).to(device, dtype=torch.float32)
            out = net(x)
            _, sel, ce, pmse = cf_loss(out, y, util_vec)
            m = len(b_sc)
            t_sel += sel.item() * m
            t_mse += pmse.item() * m
            t_ce_net += ce[6].item() * m
            t_ce_first += ce[5].item() * m

            # Evaluate actual counterfactual gain on validation pairs!
            net_p = out[-1].softmax(-1)
            f_p = out[-2].softmax(-1)
            en = net_p @ torch.tensor([-3., -2., -1., 1., 2., 3.], device=device)
            ew = 0.5 * ((f_p[:, 0] + f_p[:, 2] - f_p[:, 1] - f_p[:, 3]) +
                        (net_p[:, 3:].sum(-1) - net_p[:, :3].sum(-1)))
            u_pred = (en + 2.0 * ew).view(-1, 2)
            signed = y[:, 6].view(-1, 2).float()
            orig = b_sc.argmax(-1)
            rows = torch.arange(m, device=device)
            base_g = signed[rows, orig]
            for j, anc in enumerate(anchors):
                pick = (u_pred + anc * b_sc).argmax(-1)
                g = signed[rows, pick]
                diffs[j, 0] += (pick != orig).float().sum().item()
                diffs[j, 1] += (g - base_g).sum().item()
                diffs[j, 2] += ((g > 0).float() - (base_g > 0).float()).sum().item()
        return t_sel / n_va, t_mse / n_va, t_ce_net / n_va, t_ce_first / n_va, diffs / n_va

    best_sel = 1e9
    best_arr = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(n_tr)
        for i in range(0, n_tr, bs):
            idx = perm[i:i+bs]
            x = torch.from_numpy(tr_x[idx]).to(device, dtype=torch.float32).view(-1, N11_DIMS)
            y = torch.from_numpy(tr_y[idx]).to(device, dtype=torch.long).view(-1, 7)
            total, *_ = cf_loss(net(x), y, util_vec)
            opt.zero_grad(set_to_none=True)
            total.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        sel, pmse, cen, cef, diffs = eval_va()
        if sel < best_sel:
            best_sel = sel
            best_ep = ep
            best_arr = net.export_bytes()
        gains = [round(float(d[1]), 4) for d in diffs]
        if ep in (1, 3, 6, 9, 12, epochs) or ep == best_ep:
            print(f"[{tag}] ep={ep:2d} {time.monotonic()-t0:5.1f}s sel={sel:.5f} pmse={pmse:.4f} cen={cen:.4f} cef={cef:.4f} d_net={gains}", flush=True)

    assert len(best_arr) == build("collect_cf").core_params()
    assert np.isfinite(best_arr).all()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_arr.tofile(out_path)
    print(f"[{tag}] Selected ep={best_ep} (sel={best_sel:.5f}) -> {out_path} ({out_path.stat().st_size} bytes)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("round_name", help="e.g. r1 or r2")
    ap.add_argument("--deals-per-part", type=int, default=10240)
    ap.add_argument("--valid-deals", type=int, default=1280)
    ap.add_argument("--max-per-deal", type=int, default=36)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--seed", type=int, default=11500001)
    ap.add_argument("--fast-in", type=Path, default=CACHE / "fast-v1.bin")
    ap.add_argument("--core-in", type=str, default="", help="comma-separated net1,net2 for R2+")
    ap.add_argument("--anchor", type=float, default=0.35)
    ap.add_argument("--shared-bag", action="store_true", help="generate one pool and train 2 bagged 90% members")
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--wd", type=float, default=1.2e-2)
    ap.add_argument("--dropout", type=float, default=0.10)
    args = ap.parse_args()

    core_paths = tuple(args.core_in.split(",")) if args.core_in else None
    core_cfg_vals = (args.anchor, 2.0, 0.14, 0.01)

    out_dir = CACHE / args.round_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.shared_bag:
        p_dir, _ = generate_partition(
            f"{args.round_name}_pool", args.seed, args.deals_per_part,
            args.max_per_deal, args.workers, args.fast_in, core_paths, core_cfg_vals,
        )
        va_dir, _ = generate_partition(
            f"{args.round_name}_valid", args.seed + 5000000, args.valid_deals,
            args.max_per_deal, args.workers, args.fast_in, core_paths, core_cfg_vals,
        )
        train_member(p_dir, va_dir, out_dir / "core1.bin", args.seed + 7001, args.epochs,
                     args.lr, args.wd, args.dropout, f"{args.round_name}-core1", bag_frac=0.90)
        train_member(p_dir, va_dir, out_dir / "core2.bin", args.seed + 7002, args.epochs,
                     args.lr, args.wd, args.dropout, f"{args.round_name}-core2", bag_frac=0.90)
    else:
        p1_dir, _ = generate_partition(
            f"{args.round_name}_p1", args.seed, args.deals_per_part,
            args.max_per_deal, args.workers, args.fast_in, core_paths, core_cfg_vals,
        )
        p2_dir, _ = generate_partition(
            f"{args.round_name}_p2", args.seed + 2000000, args.deals_per_part,
            args.max_per_deal, args.workers, args.fast_in, core_paths, core_cfg_vals,
        )
        va_dir, _ = generate_partition(
            f"{args.round_name}_valid", args.seed + 5000000, args.valid_deals,
            args.max_per_deal, args.workers, args.fast_in, core_paths, core_cfg_vals,
        )
        train_member(p1_dir, va_dir, out_dir / "core1.bin", args.seed + 7001, args.epochs,
                     args.lr, args.wd, args.dropout, f"{args.round_name}-core1")
        train_member(p2_dir, va_dir, out_dir / "core2.bin", args.seed + 7002, args.epochs,
                     args.lr, args.wd, args.dropout, f"{args.round_name}-core2")


if __name__ == "__main__":
    main()
