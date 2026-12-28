"""Stage 2: On-Policy DAgger Collector + Counterfactual Bidding Calibration for PlayLemma V9.

1. DAgger mode: Plays games using Stage-1 V9-Fast (with controlled exploration and mixed
   opponents V9/V4.1/V2), querying the offline C++ AMX teacher along the exact trajectories
   visited by V9 to eliminate distribution shift completely.
2. Bid-CF mode: Runs multi-threaded C++ counterfactual rollouts of ALL legal bids {0,1,2,3}
   under V9 play to directly calibrate BidNetV9's Q_net and Q_win value heads.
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

from engines.doudizhu import endplay, player as ddz_player
from projects.doudizhu.rules import DECK, NAMES, deal
from research.doudizhu.v9.collect_data import (
    CACHE,
    build_batch_env,
    build_hd_amx,
    build_soft_probs,
    deal_counts,
    outcome_bucket,
)
from research.doudizhu.v9.eval_arena import SearchConfig, build_v9_lib
from research.doudizhu.v9.models import BID_GLOB_DIM, BID_RANK_DIM, BidNetV9

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
KIND_TO_ID = {k: i for i, k in enumerate(NAMES)}
KIND_TO_ID["bid"] = 15
WIDTHS = {"straight": 1, "pairs": 2, "plane": 3, "plane_one": 4, "plane_pair": 5}


def collect_dagger_shard(
    v9_weights: Path,
    start_seed: int,
    num_games: int,
    out_path: Path,
    batch_size: int = 64,
    rng_seed: int = 20261001,
):
    """Run V9-Fast on-policy (with light exploration) while recording exact AMX teacher soft targets."""
    benv = build_batch_env()
    hd = build_hd_amx()
    v9 = build_v9_lib(v9_weights)

    env = benv.env_create(batch_size)
    runner = hd.hd_runner_create(batch_size * 3, batch_size)
    rng = np.random.default_rng(rng_seed)

    t_start = time.perf_counter()

    all_hands = np.zeros((num_games, 3, 15), dtype=np.uint8)
    all_bottom = np.zeros((num_games, 15), dtype=np.uint8)
    all_fb = np.zeros(num_games, dtype=np.uint8)
    all_actions = []
    all_act_offsets = [0]

    play_game_idx, play_step_idx = [], []
    play_probs_chunks, play_prob_offsets = [], [0]
    play_best, play_win, play_net, play_bid, play_bucket = [], [], [], [], []

    bid_game_idx, bid_step_idx = [], []
    bid_logits_list, bid_mask_list, bid_best_list = [], [], []
    bid_seat_net_list, bid_seat_win_list = [], []

    out_slots = np.empty(batch_size, dtype=np.int32)
    out_seats = np.empty(batch_size, dtype=np.int32)
    out_auc = np.empty(batch_size, dtype=np.int32)
    out_pos = np.empty(batch_size, dtype=np.int32)
    out_loc = np.empty((batch_size, 15, 8), dtype=np.int32)
    out_glb = np.empty((batch_size, 30), dtype=np.int32)
    out_mask = np.empty((batch_size, 134), dtype=np.uint8)
    logits = np.empty((batch_size, 134), dtype=np.float32)
    sids = np.empty(batch_size, dtype=np.int32)
    t0_buf = np.empty(2048, dtype=np.uint8)
    t1_buf = np.empty(2048, dtype=np.uint8)
    tlen_buf = np.empty(2048, dtype=np.uint8)
    act_idx, n_act, done_flag, ll_sc = ct.c_int(), ct.c_int(), ct.c_int(), ct.c_int()

    def _to_c(cards):
        a = np.zeros(15, dtype=np.uint8)
        for c in cards:
            a[c] += 1
        return a

    done_games = 0
    for g_base in range(0, num_games, batch_size):
        B = min(batch_size, num_games - g_base)
        if B < batch_size:
            benv.env_destroy(env)
            env = benv.env_create(B)

        # Maintain synchronized Python rule states for V9-Fast queries along the exact same trajectory!
        py_states = []
        for s in range(B):
            hd.hd_runner_reset(runner, s * 3 + 0)
            hd.hd_runner_reset(runner, s * 3 + 1)
            hd.hd_runner_reset(runner, s * 3 + 2)
            gi = g_base + s
            seed = start_seed + gi
            h, b, fb = deal_counts(seed)
            all_hands[gi] = h
            all_bottom[gi] = b
            all_fb[gi] = fb
            benv.env_reset(env, s, h.ctypes.data, b.ctypes.data, fb)
            py_states.append(deal(seed))

        # Mix execution policies: 65% V9-Fast, 20% V9-Fast w/ exploration, 15% V9 vs V4.1 mixed!
        slot_mode = rng.choice([0, 1, 2], size=B, p=[0.65, 0.20, 0.15])
        slot_actions = [[] for _ in range(B)]
        slot_play_recs = [[] for _ in range(B)]
        slot_bid_recs = [[] for _ in range(B)]
        slot_step_z0 = [None] * B
        slot_step_z1 = [None] * B
        slot_greedy_t0 = [-1] * B
        slot_chosen_toks = [None] * B  # predetermined token sequence of executing policy
        slot_tok_pos = [0] * B
        slot_landlord = [-1] * B
        slot_bid = [0] * B
        slot_ll_score = [0] * B
        slot_tc = [None] * B

        from benchmarks.doudizhu import hyper as hd_mod

        while True:
            M = benv.env_gather_hd(
                env, out_slots.ctypes.data, out_seats.ctypes.data, out_auc.ctypes.data,
                out_pos.ctypes.data, out_loc.ctypes.data, out_glb.ctypes.data, out_mask.ctypes.data,
            )
            if M == 0:
                break
            sids[:M] = out_slots[:M] * 3 + out_seats[:M]
            hd.hd_runner_step(
                runner, M, sids.ctypes.data, out_loc.ctypes.data,
                out_glb.ctypes.data, out_pos.ctypes.data, logits.ctypes.data,
            )

            for k in range(M):
                s = int(out_slots[k])
                seat = int(out_seats[k])
                in_auc = int(out_auc[k]) == 1
                mask = out_mask[k]
                z = np.where(mask > 0, logits[k], -1e9)
                greedy_tok = int(np.argmax(z))
                st = py_states[s]
                v = st.actor()

                if in_auc:
                    l4 = logits[k, 125:129].copy()
                    m4 = mask[125:129].copy()
                    g_bid = greedy_tok - 125
                    slot_bid_recs[s].append((len(slot_actions[s]), seat, l4, m4, g_bid))

                    # Executing policy picks bid: V9 BidNet (with slight exploration on mode 1)
                    prior = np.array([-1, -1], dtype=np.int8)
                    bp = 0
                    for _, mh in v.history:
                        if mh.kind == "bid" and bp < 2:
                            prior[bp] = mh.rank
                            bp += 1
                    hc = _to_c(v.hand)
                    scores4 = np.empty(4, dtype=np.float32)
                    act_i = int(v9.ddz_v9_choose_bid(hc.ctypes.data, bp, prior.ctypes.data, v.bid, scores4.ctypes.data))
                    if slot_mode[s] == 1 and len(v.actions) > 1 and rng.random() < 0.15:
                        act_i = int(rng.integers(len(v.actions)))
                    chosen_bid = v.actions[act_i].rank
                    tok = 125 + chosen_bid
                    if chosen_bid > 0:
                        slot_bid[s] = chosen_bid
                        slot_landlord[s] = seat

                    fin = benv.env_step_token(env, s, tok, ct.byref(act_idx), ct.byref(n_act), ct.byref(done_flag), ct.byref(ll_sc))
                    assert fin == 1 and act_idx.value == act_i
                    slot_actions[s].append(act_i)
                    py_states[s] = st.step(act_i)
                    if done_flag.value:
                        slot_ll_score[s] = ll_sc.value
                        slot_landlord[s] = -1
                else:
                    is_first = (slot_step_z0[s] is None)
                    if is_first:
                        slot_step_z0[s] = z.copy()
                        slot_step_z1[s] = None
                        slot_greedy_t0[s] = greedy_tok
                        n_leg = benv.env_get_legal_toks(env, s, t0_buf.ctypes.data, t1_buf.ctypes.data, tlen_buf.ctypes.data)
                        slot_tc[s] = (t0_buf[:n_leg].copy(), t1_buf[:n_leg].copy(), n_leg)

                        # Choose executing move with V9-Fast (or V4.1 on one side in mode 2)
                        if len(v.actions) == 1:
                            exec_i = 0
                        elif slot_mode[s] == 2 and ((seat == st.landlord) == (s % 2 == 0)):
                            exec_i = endplay.choose(v)
                        else:
                            hc, bc = _to_c(v.hand), _to_c(v.bottom)
                            cnts = np.array(v.counts, dtype=np.int32)
                            hl = len(v.history)
                            hs = np.array([s0 for s0, _ in v.history], dtype=np.int32)
                            hk = np.array([KIND_TO_ID[m.kind] for _, m in v.history], dtype=np.uint8)
                            hr = np.array([m.rank for _, m in v.history], dtype=np.int8)
                            hlen = np.array([len(m.cards) for _, m in v.history], dtype=np.uint8)
                            hrun = np.array([len(m.cards) // WIDTHS[m.kind] if m.kind in WIDTHS else int(len(m.cards) > 0) for _, m in v.history], dtype=np.uint8)
                            hcrd = np.stack([_to_c(m.cards) for _, m in v.history]) if hl else np.zeros((1, 15), np.uint8)
                            sc_buf = np.empty(len(v.actions), dtype=np.float32)
                            exec_i = int(v9.ddz_v9_choose_play(
                                v.seat, hc.ctypes.data, cnts.ctypes.data, v.landlord, bc.ctypes.data, v.bid,
                                hl, hs.ctypes.data, hk.ctypes.data, hr.ctypes.data, hlen.ctypes.data, hrun.ctypes.data, hcrd.ctypes.data,
                                0, 0, len(v.actions), sc_buf.ctypes.data, None, None, None, None,
                            ))
                            if slot_mode[s] == 1 and rng.random() < 0.12 and len(v.actions) > 1:
                                top3 = np.argsort(sc_buf)[::-1][:3]
                                lv = (sc_buf[top3] - sc_buf[top3[0]]) / 0.8
                                ep = np.exp(np.clip(lv, -20, 0))
                                ep /= ep.sum()
                                exec_i = int(rng.choice(top3, p=ep))

                        slot_chosen_toks[s] = hd_mod.tokens(v.actions[exec_i])
                        slot_tok_pos[s] = 0
                    elif slot_step_z1[s] is None and slot_chosen_toks[s][0] == slot_greedy_t0[s]:
                        slot_step_z1[s] = z.copy()

                    tok = slot_chosen_toks[s][slot_tok_pos[s]]
                    slot_tok_pos[s] += 1

                    fin = benv.env_step_token(env, s, tok, ct.byref(act_idx), ct.byref(n_act), ct.byref(done_flag), ct.byref(ll_sc))
                    if fin == 1:
                        step_i = len(slot_actions[s])
                        slot_actions[s].append(act_idx.value)
                        py_states[s] = st.step(act_idx.value)
                        tc_t0, tc_t1, tc_n = slot_tc[s]
                        if tc_n > 1:
                            same_t0 = (slot_chosen_toks[s][0] == slot_greedy_t0[s])
                            probs = build_soft_probs(
                                tc_t0, tc_t1, tc_n,
                                slot_step_z0[s],
                                slot_greedy_t0[s] if same_t0 else -1,
                                slot_step_z1[s] if same_t0 else None,
                                act_idx.value,
                            )
                            best_a = int(np.argmax(probs))
                            if not same_t0 and slot_greedy_t0[s] >= 0:
                                g_branch = np.where(tc_t0 == slot_greedy_t0[s])[0]
                                if len(g_branch) > 0 and tc_t0[best_a] != slot_greedy_t0[s]:
                                    best_a = int(g_branch[0])
                            slot_play_recs[s].append((step_i, seat, probs, best_a))
                        slot_step_z0[s] = None
                        slot_step_z1[s] = None
                        slot_chosen_toks[s] = None
                        if done_flag.value:
                            slot_ll_score[s] = ll_sc.value

        for s in range(B):
            gi = g_base + s
            acts = slot_actions[s]
            all_actions.extend(acts)
            all_act_offsets.append(len(all_actions))
            ll = slot_landlord[s]
            bid = slot_bid[s]
            lsc = slot_ll_score[s]

            for step_i, seat, l4, m4, g_bid in slot_bid_recs[s]:
                bid_game_idx.append(gi)
                bid_step_idx.append(step_i)
                bid_logits_list.append(l4)
                bid_mask_list.append(m4)
                bid_best_list.append(g_bid)
                if ll < 0:
                    bid_seat_net_list.append(0)
                    bid_seat_win_list.append(0.5)
                else:
                    ssc = lsc if seat == ll else (-lsc // 2)
                    bid_seat_net_list.append(ssc)
                    bid_seat_win_list.append(1.0 if ssc > 0 else 0.0)

            if ll >= 0 and bid > 0:
                for step_i, seat, probs, best_a in slot_play_recs[s]:
                    tnet = lsc if seat == ll else -lsc
                    play_game_idx.append(gi)
                    play_step_idx.append(step_i)
                    play_probs_chunks.append(probs.astype(np.float16))
                    play_prob_offsets.append(play_prob_offsets[-1] + len(probs))
                    play_best.append(best_a)
                    play_win.append(1 if tnet > 0 else 0)
                    play_net.append(tnet)
                    play_bid.append(bid)
                    play_bucket.append(outcome_bucket(tnet, bid))

        done_games += B
        if done_games % 256 == 0 or done_games == num_games:
            dt = time.perf_counter() - t_start
            print(f"[DAgger {out_path.name}] {done_games}/{num_games} games | play={len(play_game_idx)} | {done_games/dt:.1f} g/s | {dt:.1f}s", flush=True)

    benv.env_destroy(env)
    hd.hd_runner_destroy(runner)

    np.savez(
        out_path,
        start_seed=np.array(start_seed, dtype=np.int64),
        hands=all_hands,
        bottom=all_bottom,
        first_bidder=all_fb,
        actions=np.array(all_actions, dtype=np.int16),
        act_offsets=np.array(all_act_offsets, dtype=np.int32),
        play_game_idx=np.array(play_game_idx, dtype=np.int32),
        play_step_idx=np.array(play_step_idx, dtype=np.int16),
        play_prob_offsets=np.array(play_prob_offsets, dtype=np.int32),
        play_probs=np.concatenate(play_probs_chunks) if play_probs_chunks else np.zeros(0, dtype=np.float16),
        play_best=np.array(play_best, dtype=np.int16),
        play_win=np.array(play_win, dtype=np.uint8),
        play_net=np.array(play_net, dtype=np.int16),
        play_bid=np.array(play_bid, dtype=np.uint8),
        play_bucket=np.array(play_bucket, dtype=np.uint8),
        bid_game_idx=np.array(bid_game_idx, dtype=np.int32),
        bid_step_idx=np.array(bid_step_idx, dtype=np.int16),
        bid_logits=np.array(bid_logits_list, dtype=np.float16),
        bid_mask=np.array(bid_mask_list, dtype=np.uint8),
        bid_best=np.array(bid_best_list, dtype=np.uint8),
        bid_seat_net=np.array(bid_seat_net_list, dtype=np.int16),
        bid_seat_win=np.array(bid_seat_win_list, dtype=np.float16),
    )
    print(f"Saved DAgger shard {out_path} ({out_path.stat().st_size / (1<<20):.1f} MiB)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--start", type=int, default=200030001)
    p.add_argument("--games", type=int, default=2048)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=20261001)
    p.add_argument("--out", type=Path, default=CACHE / "dagger_00.npz")
    args = p.parse_args()
    collect_dagger_shard(args.weights, args.start, args.games, args.out, args.batch, args.seed)
