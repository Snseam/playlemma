"""Stage 2B: Fast Counterfactual Self-Play Bidding Calibration for BidNetV9.

For fresh training deals (200040001..), counterfactually rolls out EVERY legal bid
{0, 1, 2, 3} across W shared reshuffles of the 37 unseen cards using our fast C++ V9
engine, computing exact CRN expected seat net score Q_net(s, b) and win rate Q_win(s, b),
then fine-tunes BidNetV9's value heads on MPS!
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
from pathlib import Path
from random import Random
import time

import numpy as np
import torch
import torch.nn.functional as F

from projects.doudizhu.rules import DECK
from research.doudizhu.v9.collect_data import CACHE, build_batch_env
from research.doudizhu.v9.eval_arena import SearchConfig, build_v9_lib
from research.doudizhu.v9.models import BID_GLOB_DIM, BID_RANK_DIM, BidNetV9

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _worker_cf_bids(args):
    weight_path, start_seed, n_deals, worlds_per_deal, play_mode = args
    lib = build_v9_lib(weight_path)
    cfg = SearchConfig()
    lib.ddz_v9_get_config(ct.byref(cfg))
    seat_search = np.array([play_mode, play_mode, play_mode], dtype=np.int32)
    seat_use_b = np.array([0, 0, 0], dtype=np.int32)

    out_ll = ct.c_int()
    out_bid = ct.c_int()
    out_st = ct.c_int()

    hands_list = []
    pos_list = []
    prior_list = []
    high_list = []
    qnet_list = []
    qwin_list = []
    mask_list = []

    for d in range(n_deals):
        seed = start_seed + d
        rng = Random(seed)
        deck = list(DECK)
        rng.shuffle(deck)
        h0 = np.zeros(15, dtype=np.uint8)
        for c in deck[:17]:
            h0[c] += 1
        unseen = deck[17:]  # 37 physical cards

        # Sample a realistic auction context: seat_pos in {0, 1, 2}
        # Actually simulate bids of prior seats on the real deal!
        h_real = np.zeros((3, 15), dtype=np.uint8)
        for s, st_i in enumerate((0, 17, 34)):
            for c in deck[st_i:st_i + 17]:
                h_real[s, c] += 1
        bot_real = np.zeros(15, dtype=np.uint8)
        for c in deck[51:]:
            bot_real[c] += 1

        # Pick focus position bp in {0, 1, 2} (rotate deterministically)
        target_bp = d % 3
        prior = np.array([-1, -1], dtype=np.int8)
        cur_high = 0
        aborted_3 = False
        for bp in range(target_bp):
            # Seat bp+1 bids first
            s_hand = h_real[bp + 1]
            p_arr = np.array([prior[0], prior[1]], dtype=np.int8)
            idx = int(lib.ddz_v9_choose_bid(s_hand.ctypes.data, bp, p_arr.ctypes.data, cur_high, None))
            b_val = 0 if idx == 0 else (cur_high + idx)
            prior[bp] = b_val
            if b_val > 0:
                cur_high = b_val
            if cur_high == 3:
                aborted_3 = True
                break
        if aborted_3:
            # Fallback to bp=0
            target_bp = 0
            prior[:] = -1
            cur_high = 0

        legal_bids = [0] + list(range(cur_high + 1, 4))
        mask = np.zeros(4, dtype=np.uint8)
        for b in legal_bids:
            mask[b] = 1
        q_net = np.zeros(4, dtype=np.float32)
        q_win = np.zeros(4, dtype=np.float32)

        # Generate W shared opponent+bottom worlds (CRN across all legal bids!)
        wrng = Random(seed * 131 + 17)
        worlds_h = []
        worlds_b = []
        for _ in range(worlds_per_deal):
            u = unseen.copy()
            wrng.shuffle(u)
            hs = np.zeros((3, 15), dtype=np.uint8)
            hs[0] = h0
            for c in u[:17]: hs[1, c] += 1
            for c in u[17:34]: hs[2, c] += 1
            bt = np.zeros(15, dtype=np.uint8)
            for c in u[34:]: bt[c] += 1
            worlds_h.append(hs)
            worlds_b.append(bt)

        # Roll out EVERY legal bid b in all W shared worlds!
        # Focus seat is seat 0; if target_bp==0, seat 0 bids first, then 1, 2;
        # For simplicity and consistency with fixed prior_bids:
        #   - If b == 3: seat 0 immediately becomes landlord at bid 3!
        #   - If target_bp == 2 (last bidder):
        #       if b > 0: seat 0 becomes landlord at bid b!
        #       if b == 0: highest prior bidder (if any) becomes landlord at cur_high, else draw!
        #   - For target_bp < 2 and b < 3: remaining seats (2 - target_bp) bid using BidNetV9!
        for b in legal_bids:
            sum_net = 0.0
            sum_win = 0.0
            for w in range(worlds_per_deal):
                hs = worlds_h[w]
                bt = worlds_b[w]
                # Finish auction deterministically from seat 0's chosen bid b
                best_bid = b if b > 0 else cur_high
                best_seat = 0 if b > 0 else (1 if (target_bp >= 1 and prior[0] == cur_high and cur_high > 0) else (2 if cur_high > 0 else -1))
                # Remaining seats after seat 0:
                # target_bp==0: seats 1, 2 remain; target_bp==1: seat 1 already bid prior[0], seat 2 remains; target_bp==2: none
                p_hist = list(prior[:target_bp]) + [b]
                rem_seats = [1, 2] if target_bp == 0 else ([2] if target_bp == 1 else [])
                if best_bid < 3:
                    for rs in rem_seats:
                        bp_now = len(p_hist)
                        p2 = np.array([p_hist[0] if bp_now > 0 else -1, p_hist[1] if bp_now > 1 else -1], dtype=np.int8)
                        r_idx = int(lib.ddz_v9_choose_bid(hs[rs].ctypes.data, bp_now, p2.ctypes.data, best_bid, None))
                        rb = 0 if r_idx == 0 else (best_bid + r_idx)
                        p_hist.append(rb)
                        if rb > 0:
                            best_bid = rb
                            best_seat = rs
                            if best_bid == 3:
                                break
                if best_seat < 0:
                    # Draw
                    sum_win += 0.5
                    continue
                # Play out with force_fixed_ll = best_seat (1-bid in sim_game), then scale score by best_bid!
                lsc1 = int(lib.ddz_v9_sim_game(
                    hs.ctypes.data, bt.ctypes.data, 0, seat_search.ctypes.data,
                    ct.byref(cfg), ct.byref(cfg), seat_use_b.ctypes.data,
                    best_seat, ct.byref(out_ll), ct.byref(out_bid), ct.byref(out_st),
                ))
                lsc = lsc1 * best_bid
                seat0_sc = lsc if best_seat == 0 else (-lsc / 2.0)
                sum_net += seat0_sc
                sum_win += 1.0 if seat0_sc > 0 else 0.0

            q_net[b] = sum_net / worlds_per_deal
            q_win[b] = sum_win / worlds_per_deal

        hands_list.append(h0)
        pos_list.append(target_bp)
        prior_list.append(prior.copy())
        high_list.append(cur_high)
        qnet_list.append(q_net)
        qwin_list.append(q_win)
        mask_list.append(mask)

    return (
        np.array(hands_list, dtype=np.uint8),
        np.array(pos_list, dtype=np.int32),
        np.array(prior_list, dtype=np.int8),
        np.array(high_list, dtype=np.int32),
        np.array(qnet_list, dtype=np.float32),
        np.array(qwin_list, dtype=np.float32),
        np.array(mask_list, dtype=np.uint8),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--start", type=int, default=200040001)
    p.add_argument("--deals", type=int, default=2048)
    p.add_argument("--worlds", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--play-mode", type=int, default=2, help="2=RollNet (ultra-fast), 0=V9-Fast")
    p.add_argument("--out", type=Path, default=CACHE / "bid_cf.npz")
    args = p.parse_args()

    t0 = time.perf_counter()
    chunk = args.deals // args.workers
    jobs = [
        (args.weights, args.start + i * chunk, chunk, args.worlds, args.play_mode)
        for i in range(args.workers)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        parts = list(pool.map(_worker_cf_bids, jobs))

    arrays = [np.concatenate([pt[k] for pt in parts], axis=0) for k in range(7)]
    np.savez(
        args.out,
        hands=arrays[0], bid_pos=arrays[1], prior=arrays[2], cur_high=arrays[3],
        q_net=arrays[4], q_win=arrays[5], mask=arrays[6],
    )
    dt = time.perf_counter() - t0
    print(f"Generated {len(arrays[0])} counterfactual bid states ({args.worlds} CRN worlds each) in {dt:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
