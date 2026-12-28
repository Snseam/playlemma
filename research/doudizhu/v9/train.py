"""Train first-party PlayLemma DDZ54 V9 models (PlayNetV9, BidNetV9, RollNetV9) on MPS.

Uses C++17 batch_env.so for exact, zero-mismatch on-the-fly feature extraction from
compact trajectory shards. Supports Stage 1 (Multi-Teacher Distillation + Value/Dist)
and Stage 2 (DAgger On-Policy + Counterfactual Self-Play RL fine-tuning).
"""
import argparse
import copy
import ctypes as ct
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from research.doudizhu.v9.collect_data import build_batch_env, CACHE
from research.doudizhu.v9.models import (
    ACT_FEAT_DIM,
    BID_GLOB_DIM,
    BID_RANK_DIM,
    GLOB_FEAT_DIM,
    HIST_FEAT_DIM,
    HIST_LEN,
    NUM_RANKS,
    RANK_FEAT_DIM,
    BidNetV9,
    PlayNetV9,
    RollNetV9,
    export_fp16_weights,
)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def extract_shards(shard_paths: list[Path], lib, max_games_per_shard: int | None = None):
    """Extract all play & bid features across one or more shards into a single pre-allocated dict (zero concat RAM spike)."""
    t0 = time.perf_counter()
    meta = []
    P_all = A_all = Q_all = 0
    for sp in shard_paths:
        d = np.load(sp, allow_pickle=False)
        N = len(d["hands"]) if max_games_per_shard is None else min(len(d["hands"]), max_games_per_shard)
        p_end = int(np.searchsorted(d["play_game_idx"], N, side="left"))
        b_end = int(np.searchsorted(d["bid_game_idx"], N, side="left"))
        a_end = int(d["play_prob_offsets"][p_end])
        meta.append((sp, N, p_end, a_end, b_end))
        P_all += p_end
        A_all += a_end
        Q_all += b_end

    p_rank = np.empty((P_all, NUM_RANKS, RANK_FEAT_DIM), dtype=np.float16)
    p_glob = np.empty((P_all, GLOB_FEAT_DIM), dtype=np.float16)
    p_hist = np.empty((P_all, HIST_LEN, HIST_FEAT_DIM), dtype=np.float16)
    p_aoff = np.empty(P_all + 1, dtype=np.int32)
    a_feat = np.empty((A_all, ACT_FEAT_DIM), dtype=np.float16)
    a_cards = np.empty((A_all, NUM_RANKS), dtype=np.uint8)
    a_core = np.empty(A_all, dtype=np.int8)
    p_probs = np.empty(A_all, dtype=np.float16)
    p_best = np.empty(P_all, dtype=np.int64)
    p_played = np.empty(P_all, dtype=np.int16)
    p_win = np.empty(P_all, dtype=np.float32)
    p_net = np.empty(P_all, dtype=np.float32)
    p_bucket = np.empty(P_all, dtype=np.int64)

    b_rank = np.empty((Q_all, NUM_RANKS, BID_RANK_DIM), dtype=np.float16)
    b_glob = np.empty((Q_all, BID_GLOB_DIM), dtype=np.float16)
    b_logits = np.empty((Q_all, 4), dtype=np.float32)
    b_mask = np.empty((Q_all, 4), dtype=np.uint8)
    b_best = np.empty(Q_all, dtype=np.int64)
    b_played = np.empty(Q_all, dtype=np.uint8)
    b_snet = np.empty(Q_all, dtype=np.float32)
    b_swin = np.empty(Q_all, dtype=np.float32)

    MAX_P, MAX_A, MAX_Q = 180, 20000, 4
    tmp_pr = np.empty((MAX_P, NUM_RANKS * RANK_FEAT_DIM), dtype=np.float32)
    tmp_pg = np.empty((MAX_P, GLOB_FEAT_DIM), dtype=np.float32)
    tmp_ph = np.empty((MAX_P, HIST_LEN * HIST_FEAT_DIM), dtype=np.float32)
    tmp_ps = np.empty(MAX_P, dtype=np.int32)
    tmp_pa = np.empty(MAX_P + 1, dtype=np.int32)
    tmp_af = np.empty((MAX_A, ACT_FEAT_DIM), dtype=np.float32)
    tmp_ac = np.empty((MAX_A, NUM_RANKS), dtype=np.uint8)
    tmp_acore = np.empty(MAX_A, dtype=np.int8)
    tmp_br = np.empty((MAX_Q, NUM_RANKS * BID_RANK_DIM), dtype=np.float32)
    tmp_bg = np.empty((MAX_Q, BID_GLOB_DIM), dtype=np.float32)
    tmp_bs = np.empty(MAX_Q, dtype=np.int32)
    out_cnt = np.empty(3, dtype=np.int32)

    p_cur = a_cur = q_cur = 0
    p_aoff[0] = 0

    for sp, N, p_end, a_end, b_end in meta:
        ts = time.perf_counter()
        d = np.load(sp, allow_pickle=False)
        hands = np.ascontiguousarray(d["hands"], dtype=np.uint8)
        bottom = np.ascontiguousarray(d["bottom"], dtype=np.uint8)
        fb = np.ascontiguousarray(d["first_bidder"], dtype=np.uint8)
        actions = np.ascontiguousarray(d["actions"], dtype=np.int16)
        act_offsets = np.ascontiguousarray(d["act_offsets"], dtype=np.int32)
        play_g = d["play_game_idx"]
        play_s = d["play_step_idx"]
        bid_g = d["bid_game_idx"]
        bid_s = d["bid_step_idx"]

        p_probs[a_cur:a_cur + a_end] = d["play_probs"][:a_end].astype(np.float16)
        p_best[p_cur:p_cur + p_end] = d["play_best"][:p_end]
        p_win[p_cur:p_cur + p_end] = d["play_win"][:p_end]
        p_net[p_cur:p_cur + p_end] = np.clip(
            d["play_net"][:p_end].astype(np.float32) / np.maximum(1.0, 2.0 * d["play_bid"][:p_end].astype(np.float32)),
            -8.0, 8.0,
        )
        p_bucket[p_cur:p_cur + p_end] = d["play_bucket"][:p_end]

        b_logits[q_cur:q_cur + b_end] = d["bid_logits"][:b_end]
        b_mask[q_cur:q_cur + b_end] = d["bid_mask"][:b_end]
        b_best[q_cur:q_cur + b_end] = d["bid_best"][:b_end]
        b_snet[q_cur:q_cur + b_end] = d["bid_seat_net"][:b_end]
        b_swin[q_cur:q_cur + b_end] = d["bid_seat_win"][:b_end]

        pg_starts = np.searchsorted(play_g[:p_end], np.arange(N + 1), side="left")
        bg_starts = np.searchsorted(bid_g[:b_end], np.arange(N + 1), side="left")

        for gi in range(N):
            a0, a1 = int(act_offsets[gi]), int(act_offsets[gi + 1])
            g_acts = actions[a0:a1]
            n_steps = len(g_acts)
            p0, p1 = int(pg_starts[gi]), int(pg_starts[gi + 1])
            b0, b1 = int(bg_starts[gi]), int(bg_starts[gi + 1])
            if p1 == p0 and b1 == b0:
                continue

            wp = np.zeros(n_steps, dtype=np.uint8)
            wb = np.zeros(n_steps, dtype=np.uint8)
            if p1 > p0:
                wp[play_s[p0:p1]] = 1
            if b1 > b0:
                wb[bid_s[b0:b1]] = 1

            lib.extract_game_features(
                hands[gi].ctypes.data, bottom[gi].ctypes.data, int(fb[gi]),
                n_steps, g_acts.ctypes.data, wp.ctypes.data, wb.ctypes.data,
                tmp_pr.ctypes.data, tmp_pg.ctypes.data, tmp_ph.ctypes.data,
                tmp_ps.ctypes.data, tmp_pa.ctypes.data,
                tmp_af.ctypes.data, tmp_ac.ctypes.data, tmp_acore.ctypes.data,
                tmp_br.ctypes.data, tmp_bg.ctypes.data, tmp_bs.ctypes.data,
                out_cnt.ctypes.data,
            )
            nP, nA, nQ = int(out_cnt[0]), int(out_cnt[1]), int(out_cnt[2])
            assert nP == (p1 - p0), f"{sp.name} game {gi}: nP={nP} != {p1-p0}"
            assert nQ == (b1 - b0), f"{sp.name} game {gi}: nQ={nQ} != {b1-b0}"

            if nP > 0:
                p_rank[p_cur:p_cur + nP] = tmp_pr[:nP].reshape(nP, NUM_RANKS, RANK_FEAT_DIM).astype(np.float16)
                p_glob[p_cur:p_cur + nP] = tmp_pg[:nP].astype(np.float16)
                p_hist[p_cur:p_cur + nP] = tmp_ph[:nP].reshape(nP, HIST_LEN, HIST_FEAT_DIM).astype(np.float16)
                p_aoff[p_cur + 1:p_cur + nP + 1] = a_cur + tmp_pa[1:nP + 1]
                a_feat[a_cur:a_cur + nA] = tmp_af[:nA].astype(np.float16)
                a_cards[a_cur:a_cur + nA] = tmp_ac[:nA]
                a_core[a_cur:a_cur + nA] = tmp_acore[:nA]
                for k in range(nP):
                    p_played[p_cur + k] = g_acts[tmp_ps[k]]
                p_cur += nP
                a_cur += nA

            if nQ > 0:
                b_rank[q_cur:q_cur + nQ] = tmp_br[:nQ].reshape(nQ, NUM_RANKS, BID_RANK_DIM).astype(np.float16)
                b_glob[q_cur:q_cur + nQ] = tmp_bg[:nQ].astype(np.float16)
                high = 0
                cur_s = 0
                for k in range(nQ):
                    st_idx = int(tmp_bs[k])
                    while cur_s < st_idx:
                        legal_b = [0] + list(range(high + 1, 4))
                        cb = legal_b[int(g_acts[cur_s])]
                        if cb > 0:
                            high = cb
                        cur_s += 1
                    legal_b = [0] + list(range(high + 1, 4))
                    chosen_bid = legal_b[int(g_acts[st_idx])]
                    b_played[q_cur + k] = chosen_bid
                    if chosen_bid > 0:
                        high = chosen_bid
                    cur_s = st_idx + 1
                q_cur += nQ

        print(f"Extracted {sp.name}: games={N}, play_pos={p_end}, actions={a_end}, bid_pos={b_end} in {time.perf_counter()-ts:.2f}s", flush=True)

    assert p_cur == P_all and a_cur == A_all and q_cur == Q_all
    print(f"Total extracted ({len(shard_paths)} shards): play={P_all}, actions={A_all}, bid={Q_all} in {time.perf_counter()-t0:.2f}s", flush=True)
    return dict(
        p_rank=p_rank, p_glob=p_glob, p_hist=p_hist, p_aoff=p_aoff,
        a_feat=a_feat, a_cards=a_cards, a_core=a_core,
        p_probs=p_probs, p_best=p_best, p_played=p_played,
        p_win=p_win, p_net=p_net, p_bucket=p_bucket,
        b_rank=b_rank, b_glob=b_glob, b_logits=b_logits,
        b_mask=b_mask, b_best=b_best, b_played=b_played,
        b_snet=b_snet, b_swin=b_swin,
    )


def build_buckets(ds: dict, batch_size: int, rng: np.random.Generator | None = None):
    """Group positions by legal-action count K so dense padded bmm batches have minimal padding."""
    lens = ds["p_aoff"][1:] - ds["p_aoff"][:-1]
    edges = (8, 16, 32, 64, 128, 4096)
    batches = []
    prev = 0
    for hi in edges:
        ids = np.where((lens > prev) & (lens <= hi))[0]
        prev = hi
        if len(ids) == 0:
            continue
        if rng is not None:
            ids = rng.permutation(ids)
        bs = batch_size if hi <= 32 else (batch_size // 2 if hi <= 64 else max(32, batch_size // 4))
        for j in range(0, len(ids), bs):
            batches.append(ids[j:j + bs])
    if rng is not None:
        order = rng.permutation(len(batches))
        batches = [batches[i] for i in order]
    return batches


def make_padded_play_batch(ds: dict, idx: np.ndarray):
    """Build dense padded (B, K_pad, ...) batch on DEVICE with power-of-2 K_pad to avoid MPS shader recompilation."""
    B = len(idx)
    starts = ds["p_aoff"][idx]
    ends = ds["p_aoff"][idx + 1]
    lens = ends - starts
    k_raw = int(lens.max())
    K = 8
    while K < k_raw:
        K *= 2

    af = np.zeros((B, K, ACT_FEAT_DIM), dtype=np.float32)
    ac = np.zeros((B, K, NUM_RANKS), dtype=np.float32)
    coh = np.zeros((B, K, NUM_RANKS), dtype=np.float32)
    mask = np.zeros((B, K), dtype=np.bool_)
    probs = np.zeros((B, K), dtype=np.float32)

    a_feat = ds["a_feat"]
    a_cards = ds["a_cards"]
    a_core = ds["a_core"]
    p_probs = ds["p_probs"]

    for i in range(B):
        s0 = int(starts[i])
        n = int(lens[i])
        s1 = s0 + n
        af[i, :n] = a_feat[s0:s1]
        ac[i, :n] = a_cards[s0:s1]
        cores = a_core[s0:s1]
        valid_c = cores >= 0
        if valid_c.any():
            rows = np.nonzero(valid_c)[0]
            coh[i, rows, cores[rows]] = 1.0
        mask[i, :n] = True
        probs[i, :n] = p_probs[s0:s1]

    best_i = ds["p_best"][idx].astype(np.int64)
    played_i = ds["p_played"][idx].astype(np.int64)
    target = 0.70 * probs
    target[np.arange(B), best_i] += 0.30

    return (
        torch.from_numpy(ds["p_rank"][idx].astype(np.float32)).to(DEVICE),
        torch.from_numpy(ds["p_glob"][idx].astype(np.float32)).to(DEVICE),
        torch.from_numpy(ds["p_hist"][idx].astype(np.float32)).to(DEVICE),
        torch.from_numpy(af).to(DEVICE),
        torch.from_numpy(ac).to(DEVICE),
        torch.from_numpy(coh).to(DEVICE),
        torch.from_numpy(mask).to(DEVICE),
        torch.from_numpy(target).to(DEVICE),
        torch.from_numpy(played_i).to(DEVICE),
        torch.from_numpy(best_i).to(DEVICE),
        torch.from_numpy(ds["p_win"][idx]).to(DEVICE),
        torch.from_numpy(ds["p_net"][idx]).to(DEVICE),
        torch.from_numpy(ds["p_bucket"][idx]).to(DEVICE),
    )


@torch.inference_mode()
def eval_play(model: PlayNetV9, ds: dict, batch_size: int = 512):
    model.eval()
    P = len(ds["p_best"])
    total_top1 = 0
    total_ce = 0.0
    total_win_acc = 0
    for idx in build_buckets(ds, batch_size, rng=None):
        B = len(idx)
        (rx, gx, hx, af, ac, coh, mask, target, played_i, best_i, win_t, _, _) = make_padded_play_batch(ds, idx)
        out = model.score_actions_padded(rx, gx, hx, af, ac, coh)
        logits = out[..., 0].masked_fill(~mask, -1e9)
        lsm = F.log_softmax(logits, dim=-1)
        total_ce += float(-(target * lsm).sum().item())
        total_top1 += int((logits.argmax(dim=-1) == best_i).sum().item())
        b_arange = torch.arange(B, device=DEVICE)
        win_pred = (out[b_arange, played_i, 1] > 0).float()
        total_win_acc += int((win_pred == win_t).sum().item())
    return total_top1 / P, total_ce / P, total_win_acc / P


def train_play_net(train_ds, val_ds, epochs: int = 12, batch_size: int = 512, lr: float = 1.8e-3,
                   init_ckpt: Path | None = None, seed: int = 20260901, save_dir: Path | None = None,
                   val_scale: float = 1.0, weight_decay: float = 1e-4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PlayNetV9().to(DEVICE)
    if init_ckpt is not None and init_ckpt.exists():
        model.load_state_dict(torch.load(init_ckpt, map_location=DEVICE, weights_only=True))
        print(f"Loaded init PlayNet checkpoint: {init_ckpt}", flush=True)

    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    sample_batches = build_buckets(train_ds, batch_size, rng=rng)
    total_steps = epochs * len(sample_batches)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=total_steps, pct_start=0.06, anneal_strategy="cos",
    )

    best_top1 = 0.0
    best_state = copy.deepcopy(ema.state_dict())
    g_step = 0

    ema_params = list(ema.parameters())
    mod_params = list(model.parameters())

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        batches = build_buckets(train_ds, batch_size, rng=rng)
        sum_lp = torch.zeros((), device=DEVICE)
        sum_lv = torch.zeros((), device=DEVICE)
        nb = 0
        for idx in batches:
            B = len(idx)
            (rx, gx, hx, af, ac, coh, mask, target, played_i, _, win_t, net_t, bkt_t) = make_padded_play_batch(train_ds, idx)
            out = model.score_actions_padded(rx, gx, hx, af, ac, coh)
            logits = out[..., 0].masked_fill(~mask, -1e9)
            lsm = F.log_softmax(logits, dim=-1)
            loss_pol = -(target * lsm).sum(dim=-1).mean()

            b_arange = torch.arange(B, device=DEVICE)
            p_out = out[b_arange, played_i]
            loss_win = F.binary_cross_entropy_with_logits(p_out[:, 1], win_t)
            loss_net = F.smooth_l1_loss(p_out[:, 2], net_t)
            loss_dist = F.cross_entropy(p_out[:, 3:11], bkt_t)
            loss = loss_pol + val_scale * (0.35 * loss_win + 0.15 * loss_net + 0.25 * loss_dist)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod_params, 1.5)
            opt.step()
            if g_step < total_steps:
                sched.step()
            g_step += 1

            if g_step % 4 == 0:
                decay4 = min(0.994, (1.0 - 1.0 / (g_step + 10)) ** 4)
                with torch.no_grad():
                    torch._foreach_lerp_(ema_params, mod_params, 1.0 - decay4)

            sum_lp += loss_pol.detach()
            sum_lv += (loss_win + loss_net + loss_dist).detach()
            nb += 1
            if ep == 1 and nb == 200:
                print(f"  [PlayNet ep 01] 200/{len(batches)} batches in {time.perf_counter()-t0:.1f}s", flush=True)

        top1, val_ce, win_acc = eval_play(ema, val_ds, batch_size=batch_size)
        dt = time.perf_counter() - t0
        print(
            f"[PlayNet ep {ep:02d}/{epochs}] train_pol={float(sum_lp.item())/nb:.4f} train_val={float(sum_lv.item())/nb:.4f} | "
            f"val_top1={top1*100:.2f}% val_ce={val_ce:.4f} val_win_acc={win_acc*100:.2f}% | {dt:.1f}s",
            flush=True,
        )
        if top1 > best_top1:
            best_top1 = top1
            best_state = copy.deepcopy(ema.state_dict())
            if save_dir is not None:
                torch.save(best_state, save_dir / "play_net.pt")

    ema.load_state_dict(best_state)
    return ema, best_top1


def load_bid_cf_features(cf_path: Path, lib):
    """Extract exact C++ BidNetV9 features for counterfactual bid_cf.npz."""
    d = np.load(cf_path, allow_pickle=False)
    hands = np.ascontiguousarray(d["hands"], dtype=np.uint8)
    bid_pos = d["bid_pos"]
    prior = d["prior"]
    q_net = d["q_net"].astype(np.float32)
    q_win = d["q_win"].astype(np.float32)
    mask = d["mask"].astype(np.uint8)
    N = len(hands)

    br = np.empty((N, NUM_RANKS, BID_RANK_DIM), dtype=np.float32)
    bg = np.empty((N, BID_GLOB_DIM), dtype=np.float32)

    tmp_pr = np.empty((4, NUM_RANKS * RANK_FEAT_DIM), dtype=np.float32)
    tmp_pg = np.empty((4, GLOB_FEAT_DIM), dtype=np.float32)
    tmp_ph = np.empty((4, HIST_LEN * HIST_FEAT_DIM), dtype=np.float32)
    tmp_ps = np.empty(4, dtype=np.int32)
    tmp_pa = np.empty(5, dtype=np.int32)
    tmp_af = np.empty((16, ACT_FEAT_DIM), dtype=np.float32)
    tmp_ac = np.empty((16, NUM_RANKS), dtype=np.uint8)
    tmp_acore = np.empty(16, dtype=np.int8)
    tmp_br = np.empty((4, NUM_RANKS * BID_RANK_DIM), dtype=np.float32)
    tmp_bg = np.empty((4, BID_GLOB_DIM), dtype=np.float32)
    tmp_bs = np.empty(4, dtype=np.int32)
    out_cnt = np.empty(3, dtype=np.int32)

    dummy_bot = np.zeros(15, dtype=np.uint8)
    dummy_bot[0] = 3
    for i in range(N):
        bp = int(bid_pos[i])
        hs = np.zeros((3, 15), dtype=np.uint8)
        hs[bp] = hands[i]
        # Construct legal action indices matching prior[0..bp-1], then a dummy action at step bp
        g_acts = np.zeros(bp + 1, dtype=np.int16)
        high = 0
        for j in range(bp):
            pb = int(prior[i, j])
            legal_b = [0] + list(range(high + 1, 4))
            g_acts[j] = legal_b.index(pb)
            if pb > 0:
                high = pb
        g_acts[bp] = 0
        wp = np.zeros(bp + 1, dtype=np.uint8)
        wb = np.zeros(bp + 1, dtype=np.uint8)
        wb[bp] = 1
        lib.extract_game_features(
            hs.ctypes.data, dummy_bot.ctypes.data, 0,
            bp + 1, g_acts.ctypes.data, wp.ctypes.data, wb.ctypes.data,
            tmp_pr.ctypes.data, tmp_pg.ctypes.data, tmp_ph.ctypes.data,
            tmp_ps.ctypes.data, tmp_pa.ctypes.data,
            tmp_af.ctypes.data, tmp_ac.ctypes.data, tmp_acore.ctypes.data,
            tmp_br.ctypes.data, tmp_bg.ctypes.data, tmp_bs.ctypes.data,
            out_cnt.ctypes.data,
        )
        assert int(out_cnt[2]) == 1
        br[i] = tmp_br[0].reshape(NUM_RANKS, BID_RANK_DIM)
        bg[i] = tmp_bg[0]
    print(f"Loaded {N} counterfactual bid states from {cf_path.name}", flush=True)
    return dict(
        r=torch.from_numpy(br), g=torch.from_numpy(bg),
        q_net=torch.from_numpy(np.clip(q_net / 6.0, -4.0, 4.0)),
        q_win=torch.from_numpy(np.clip(q_win, 1e-4, 1.0 - 1e-4)),
        mask=torch.from_numpy(mask.astype(np.bool_)),
    )


def train_bid_net(train_ds, val_ds, epochs: int = 20, batch_size: int = 512, lr: float = 2e-3,
                  init_ckpt: Path | None = None, bid_cf: dict | None = None, seed: int = 20260902):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = BidNetV9().to(DEVICE)
    if init_ckpt is not None and init_ckpt.exists():
        model.load_state_dict(torch.load(init_ckpt, map_location=DEVICE, weights_only=True))
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)

    Q = len(train_ds["b_best"])
    steps_per_ep = (Q + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_ep, pct_start=0.1)

    tr_r = torch.from_numpy(train_ds["b_rank"].astype(np.float32))
    tr_g = torch.from_numpy(train_ds["b_glob"].astype(np.float32))
    tr_l = torch.from_numpy(train_ds["b_logits"])
    tr_m = torch.from_numpy(train_ds["b_mask"].astype(np.bool_))
    tr_best = torch.from_numpy(train_ds["b_best"])
    tr_play = torch.from_numpy(train_ds["b_played"].astype(np.int64))
    tr_snet = torch.from_numpy(np.clip(train_ds["b_snet"] / 6.0, -4.0, 4.0))
    tr_swin = torch.from_numpy(train_ds["b_swin"])

    va_r = torch.from_numpy(val_ds["b_rank"].astype(np.float32)).to(DEVICE)
    va_g = torch.from_numpy(val_ds["b_glob"].astype(np.float32)).to(DEVICE)
    va_m = torch.from_numpy(val_ds["b_mask"].astype(np.bool_)).to(DEVICE)
    va_best = torch.from_numpy(val_ds["b_best"]).to(DEVICE)

    cf_n = len(bid_cf["r"]) if bid_cf is not None else 0
    rng = np.random.default_rng(seed)
    best_acc = 0.0
    best_state = copy.deepcopy(ema.state_dict())

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(Q)
        for j in range(0, Q, batch_size):
            idx = order[j:j + batch_size]
            rx = tr_r[idx].to(DEVICE)
            gx = tr_g[idx].to(DEVICE)
            tl = tr_l[idx].to(DEVICE)
            tm = tr_m[idx].to(DEVICE)
            tb = tr_best[idx].to(DEVICE)
            tp = tr_play[idx].to(DEVICE)
            tsn = tr_snet[idx].to(DEVICE)
            tsw = tr_swin[idx].to(DEVICE)

            out = model(rx, gx)
            pol = out[:, :4].masked_fill(~tm, -1e9)
            lsm = F.log_softmax(pol, dim=-1)
            t_pol = torch.softmax(tl.masked_fill(~tm, -1e9), dim=-1)
            oh = F.one_hot(tb, 4).float()
            target = 0.70 * t_pol + 0.30 * oh
            loss_pol = -(target * lsm).sum(dim=-1).mean()

            q_net = out[:, 4:8].gather(1, tp.unsqueeze(1)).squeeze(1)
            q_win = out[:, 8:12].gather(1, tp.unsqueeze(1)).squeeze(1)
            loss_net = F.smooth_l1_loss(q_net, tsn)
            loss_win = F.binary_cross_entropy_with_logits(q_win, tsw)
            loss = loss_pol + 0.20 * loss_net + 0.25 * loss_win

            if cf_n > 0:
                ci = rng.integers(0, cf_n, size=min(128, cf_n))
                c_out = model(bid_cf["r"][ci].to(DEVICE), bid_cf["g"][ci].to(DEVICE))
                cm = bid_cf["mask"][ci].to(DEVICE).float()
                c_denom = cm.sum().clamp(min=1.0)
                c_net = (F.smooth_l1_loss(c_out[:, 4:8], bid_cf["q_net"][ci].to(DEVICE), reduction="none") * cm).sum() / c_denom
                c_win = (F.binary_cross_entropy_with_logits(c_out[:, 8:12], bid_cf["q_win"][ci].to(DEVICE), reduction="none") * cm).sum() / c_denom
                loss = loss + 0.80 * c_net + 0.80 * c_win

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()
            with torch.no_grad():
                for ep_p, m_p in zip(ema.parameters(), model.parameters()):
                    ep_p.mul_(0.995).add_(m_p, alpha=0.005)

        ema.eval()
        with torch.inference_mode():
            vo = ema(va_r, va_g)[:, :4].masked_fill(~va_m, -1e9)
            acc = float((vo.argmax(dim=-1) == va_best).float().mean().item())
        if ep % 4 == 0 or ep == epochs:
            print(f"[BidNet ep {ep:02d}/{epochs}] val_top1={acc*100:.2f}%", flush=True)
        if acc > best_acc:
            best_acc = acc
            best_state = copy.deepcopy(ema.state_dict())

    ema.load_state_dict(best_state)
    return ema, best_acc


def build_roll_state(rank_x: torch.Tensor, glob_x: torch.Tensor) -> torch.Tensor:
    """Build 124-dim RollNet state vector directly from rank_x(B,15,40) & glob_x(B,64)."""
    # my_hand normalized [4], unseen normalized [9], rem_bottom [11], target [15]
    return torch.cat([
        rank_x[:, :, 4],
        rank_x[:, :, 9],
        rank_x[:, :, 11],
        rank_x[:, :, 15],
        glob_x,
    ], dim=-1)


def train_roll_net(train_ds, val_ds, epochs: int = 8, batch_size: int = 1024, lr: float = 3e-3,
                   init_ckpt: Path | None = None, seed: int = 20260903):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = RollNetV9().to(DEVICE)
    if init_ckpt is not None and init_ckpt.exists():
        model.load_state_dict(torch.load(init_ckpt, map_location=DEVICE, weights_only=True))
        print(f"Loaded init RollNet checkpoint: {init_ckpt}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    sample_batches = build_buckets(train_ds, batch_size, rng=rng)
    total_steps = epochs * len(sample_batches)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.1)
    g_step = 0

    for ep in range(1, epochs + 1):
        model.train()
        for idx in build_buckets(train_ds, batch_size, rng=rng):
            B = len(idx)
            (rx, gx, _, af, ac, _, mask, target, played_i, _, win_t, _, _) = make_padded_play_batch(train_ds, idx)
            sx = build_roll_state(rx, gx)
            ax = torch.cat([af, ac * 0.25], dim=-1)
            out = model.forward_padded(sx, ax)
            logits = out[..., 0].masked_fill(~mask, -1e9)
            lsm = F.log_softmax(logits, dim=-1)
            loss_pol = -(target * lsm).sum(dim=-1).mean()
            b_arange = torch.arange(B, device=DEVICE)
            loss_win = F.binary_cross_entropy_with_logits(out[b_arange, played_i, 1], win_t)
            loss = loss_pol + 0.30 * loss_win
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if g_step < total_steps:
                sched.step()
            g_step += 1

        model.eval()
        Pv = len(val_ds["p_best"])
        top1 = 0
        with torch.inference_mode():
            for idx in build_buckets(val_ds, 1024, rng=None):
                (rx, gx, _, af, ac, _, mask, _, _, best_i, _, _, _) = make_padded_play_batch(val_ds, idx)
                sx = build_roll_state(rx, gx)
                ax = torch.cat([af, ac * 0.25], dim=-1)
                logits = model.forward_padded(sx, ax)[..., 0].masked_fill(~mask, -1e9)
                top1 += int((logits.argmax(dim=-1) == best_i).sum().item())
        if ep % 2 == 0 or ep == epochs:
            print(f"[RollNet ep {ep:02d}/{epochs}] val_top1={top1/Pv*100:.2f}%", flush=True)

    return model, top1 / Pv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shards", nargs="+", type=Path, required=True)
    p.add_argument("--valid", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=CACHE / "r1")
    p.add_argument("--play-epochs", type=int, default=14)
    p.add_argument("--bid-epochs", type=int, default=20)
    p.add_argument("--roll-epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--init-play", type=Path, default=None)
    p.add_argument("--init-bid", type=Path, default=None)
    p.add_argument("--init-roll", type=Path, default=None)
    p.add_argument("--bid-cf", type=Path, default=None)
    p.add_argument("--bid-lr", type=float, default=2e-3)
    p.add_argument("--val-scale", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=20260901)
    args = p.parse_args()

    lib = build_batch_env()
    val_ds = extract_shards([args.valid], lib)
    train_ds = extract_shards(args.shards, lib)
    bid_cf = load_bid_cf_features(args.bid_cf, lib) if args.bid_cf is not None else None
    print(f"Total train: play_pos={len(train_ds['p_best'])}, actions={len(train_ds['a_core'])}, bid_pos={len(train_ds['b_best'])}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    play_net, play_top1 = train_play_net(
        train_ds, val_ds, epochs=args.play_epochs, batch_size=args.batch,
        lr=args.lr, init_ckpt=args.init_play, seed=args.seed, save_dir=args.out_dir,
        val_scale=args.val_scale, weight_decay=args.weight_decay,
    )
    torch.save(play_net.state_dict(), args.out_dir / "play_net.pt")

    bid_net, bid_top1 = train_bid_net(
        train_ds, val_ds, epochs=args.bid_epochs, batch_size=512,
        lr=args.bid_lr, init_ckpt=args.init_bid, bid_cf=bid_cf, seed=args.seed + 1,
    )
    torch.save(bid_net.state_dict(), args.out_dir / "bid_net.pt")

    roll_net, roll_top1 = train_roll_net(
        train_ds, val_ds, epochs=args.roll_epochs, batch_size=1024,
        lr=3e-3, init_ckpt=args.init_roll, seed=args.seed + 2,
    )
    torch.save(roll_net.state_dict(), args.out_dir / "roll_net.pt")

    counts, nbytes = export_fp16_weights(args.out_dir / "v9_weights.bin", play_net, bid_net, roll_net)
    summary = dict(play_top1=play_top1, bid_top1=bid_top1, roll_top1=roll_top1,
                   param_counts=counts, binary_bytes=nbytes)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Exported weights:", summary, flush=True)


if __name__ == "__main__":
    main()
