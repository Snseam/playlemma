"""Blazing-fast multi-process C++17 + AMX dataset collector for PlayLemma DDZ54 V9.

Generates compact trajectory + exact soft-policy + outcome shards strictly from
isolated training/validation seeds (200000001.. and 210000001..).
"""
import argparse
import ctypes as ct
from io import BytesIO
from pathlib import Path
from random import Random
import subprocess
import time
from zipfile import ZipFile

import numpy as np

from benchmarks.doudizhu.open_weights import checked
from projects.doudizhu.rules import DECK

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "cache/v9"
LIB_PATH = CACHE / "libbatch_env.so"
AMX_PATH = CACHE / "libhd_amx.so"


def build_batch_env():
    CACHE.mkdir(parents=True, exist_ok=True)
    src = HERE / "batch_env.cpp"
    hdrs = [
        HERE.parents[2] / "engines/doudizhu/ddz_core.hpp",
        HERE.parents[2] / "engines/doudizhu/ddz_features.hpp",
    ]
    need = not LIB_PATH.exists() or any(p.stat().st_mtime > LIB_PATH.stat().st_mtime for p in [src, *hdrs])
    if need:
        subprocess.run(
            ["clang++", "-O3", "-ffast-math", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(LIB_PATH)],
            check=True,
        )
    lib = ct.CDLL(str(LIB_PATH))
    lib.env_create.argtypes = [ct.c_int]
    lib.env_create.restype = ct.c_void_p
    lib.env_destroy.argtypes = [ct.c_void_p]
    lib.env_reset.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int]
    lib.env_gather_hd.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ]
    lib.env_gather_hd.restype = ct.c_int
    lib.env_step_token.argtypes = [
        ct.c_void_p, ct.c_int, ct.c_int,
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ]
    lib.env_step_token.restype = ct.c_int
    lib.env_get_legal_toks.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    lib.env_get_legal_toks.restype = ct.c_int
    lib.extract_game_features.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ]
    return lib


def build_hd_amx():
    CACHE.mkdir(parents=True, exist_ok=True)
    src = HERE / "fast_hd_teacher.cpp"
    if not AMX_PATH.exists() or src.stat().st_mtime > AMX_PATH.stat().st_mtime:
        subprocess.run(
            ["clang++", "-O3", "-ffast-math", "-mcpu=native", "-std=c++17", "-shared", "-fPIC",
             "-DACCELERATE_NEW_LAPACK", str(src), "-framework", "Accelerate", "-o", str(AMX_PATH)],
            check=True,
        )
    hd = ct.CDLL(str(AMX_PATH))
    hd.hd_init_weights.argtypes = [ct.c_void_p, ct.c_size_t]
    hd.hd_init_weights.restype = ct.c_int
    hd.hd_runner_create.argtypes = [ct.c_int, ct.c_int]
    hd.hd_runner_create.restype = ct.c_void_p
    hd.hd_runner_destroy.argtypes = [ct.c_void_p]
    hd.hd_runner_reset.argtypes = [ct.c_void_p, ct.c_int]
    hd.hd_runner_step.argtypes = [
        ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p
    ]
    with ZipFile(BytesIO(checked("hd-net.pt"))) as z:
        def w(i):
            raw = z.read(f"slim_it18600_ema_bf16/data/{i}")
            return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32).copy()
        parts = [w(0), w(1), w(2)]
        for i in range(3, 69, 11):
            b = [w(i + j) for j in range(11)]
            parts.extend([b[0], np.concatenate(b[1:4]), b[4], b[5], b[6], b[7], b[8], b[9], b[10]])
        parts.extend([w(69), w(70), w(71), w(72), w(73)])
    flat = np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)
    assert hd.hd_init_weights(flat.ctypes.data, len(flat)) == 1
    return hd


def deal_counts(seed: int):
    deck = list(DECK)
    rng = Random(seed)
    rng.shuffle(deck)
    hands = np.zeros((3, 15), dtype=np.uint8)
    for s, start in enumerate((0, 17, 34)):
        for r in deck[start:start + 17]:
            hands[s, r] += 1
    bottom = np.zeros(15, dtype=np.uint8)
    for r in deck[51:]:
        bottom[r] += 1
    first_bidder = rng.randrange(3)
    return hands, bottom, first_bidder


def outcome_bucket(team_net: int, bid: int) -> int:
    if bid <= 0 or team_net == 0:
        return 3
    mult = abs(team_net) // (2 * bid)
    if team_net > 0:
        if mult >= 8: return 7
        if mult >= 4: return 6
        if mult >= 2: return 5
        return 4
    else:
        if mult >= 8: return 0
        if mult >= 4: return 1
        if mult >= 2: return 2
        return 3


def build_soft_probs(t0, t1, n_legal, z0_masked, chosen_t0, z1_masked, chosen_idx):
    uniq_t0 = np.unique(t0[:n_legal])
    vals0 = z0_masked[uniq_t0]
    vals0 = vals0 - vals0.max()
    e0 = np.exp(np.clip(vals0, -30.0, 0.0))
    tok_p0 = np.zeros(134, dtype=np.float32)
    tok_p0[uniq_t0] = e0 / e0.sum()

    counts_t0 = np.bincount(t0[:n_legal], minlength=134)
    probs = tok_p0[t0[:n_legal]] / np.maximum(1, counts_t0[t0[:n_legal]])

    if z1_masked is not None and chosen_t0 >= 0:
        branch_idx = np.where(t0[:n_legal] == chosen_t0)[0]
        if len(branch_idx) == 1:
            probs[branch_idx[0]] = tok_p0[chosen_t0]
        else:
            b_t1 = t1[branch_idx]
            uniq_t1 = np.unique(b_t1)
            vals1 = z1_masked[uniq_t1]
            vals1 = vals1 - vals1.max()
            e1 = np.exp(np.clip(vals1, -30.0, 0.0))
            tok_p1 = np.zeros(134, dtype=np.float32)
            tok_p1[uniq_t1] = e1 / e1.sum()
            cnt_t1 = np.bincount(b_t1, minlength=134)
            mass = tok_p0[chosen_t0]
            probs[branch_idx] = mass * tok_p1[b_t1] / np.maximum(1, cnt_t1[b_t1])

    s = probs.sum()
    if s > 0:
        probs /= s
    else:
        probs[chosen_idx] = 1.0
    return probs


def collect_shard(
    start_seed: int,
    num_games: int,
    out_path: Path,
    batch_size: int = 64,
    explore_frac: float = 0.25,
    explore_temp: float = 0.65,
    explore_plies: int = 12,
    rng_seed: int = 20260901,
):
    lib = build_batch_env()
    hd = build_hd_amx()
    env = lib.env_create(batch_size)
    runner = hd.hd_runner_create(batch_size * 3, batch_size)
    rng = np.random.default_rng(rng_seed)

    t_start = time.perf_counter()

    all_hands = np.zeros((num_games, 3, 15), dtype=np.uint8)
    all_bottom = np.zeros((num_games, 15), dtype=np.uint8)
    all_fb = np.zeros(num_games, dtype=np.uint8)
    all_actions = []
    all_act_offsets = [0]

    play_game_idx = []
    play_step_idx = []
    play_probs_chunks = []
    play_prob_offsets = [0]
    play_best = []
    play_win = []
    play_net = []
    play_bid = []
    play_bucket = []

    bid_game_idx = []
    bid_step_idx = []
    bid_logits_list = []
    bid_mask_list = []
    bid_best_list = []
    bid_seat_net_list = []
    bid_seat_win_list = []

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

    act_idx = ct.c_int()
    n_act = ct.c_int()
    done_flag = ct.c_int()
    ll_sc = ct.c_int()

    total_fwd = 0
    done_games = 0

    for g_base in range(0, num_games, batch_size):
        B = min(batch_size, num_games - g_base)
        if B < batch_size:
            lib.env_destroy(env)
            env = lib.env_create(B)
        for s in range(B):
            hd.hd_runner_reset(runner, s * 3 + 0)
            hd.hd_runner_reset(runner, s * 3 + 1)
            hd.hd_runner_reset(runner, s * 3 + 2)
            gi = g_base + s
            h, b, fb = deal_counts(start_seed + gi)
            all_hands[gi] = h
            all_bottom[gi] = b
            all_fb[gi] = fb
            lib.env_reset(env, s, h.ctypes.data, b.ctypes.data, fb)

        explore_slot = rng.random(B) < explore_frac
        slot_actions = [[] for _ in range(B)]
        slot_play_recs = [[] for _ in range(B)]
        slot_bid_recs = [[] for _ in range(B)]
        slot_step_z0 = [None] * B
        slot_step_z1 = [None] * B
        slot_greedy_t0 = [-1] * B
        slot_landlord = [-1] * B
        slot_bid = [0] * B
        slot_ll_score = [0] * B
        slot_ply = [0] * B
        slot_deviated = [False] * B
        slot_tc = [None] * B

        while True:
            M = lib.env_gather_hd(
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
            total_fwd += M

            for k in range(M):
                s = int(out_slots[k])
                seat = int(out_seats[k])
                in_auc = int(out_auc[k]) == 1
                mask = out_mask[k]
                z = np.where(mask > 0, logits[k], -1e9)
                greedy_tok = int(np.argmax(z))

                if in_auc:
                    l4 = logits[k, 125:129].copy()
                    m4 = mask[125:129].copy()
                    tok = greedy_tok
                    if explore_slot[s] and rng.random() < 0.15:
                        legal_toks = np.where(mask > 0)[0]
                        if len(legal_toks) > 1:
                            lv = (z[legal_toks] - z[legal_toks].max()) / 0.8
                            ep = np.exp(np.clip(lv, -20, 0))
                            ep /= ep.sum()
                            tok = int(rng.choice(legal_toks, p=ep))
                    g_bid = greedy_tok - 125
                    slot_bid_recs[s].append((len(slot_actions[s]), seat, l4, m4, g_bid))
                    chosen_bid = tok - 125
                    if chosen_bid > 0:
                        slot_bid[s] = chosen_bid
                        slot_landlord[s] = seat

                    fin = lib.env_step_token(env, s, tok, ct.byref(act_idx), ct.byref(n_act), ct.byref(done_flag), ct.byref(ll_sc))
                    assert fin == 1
                    slot_actions[s].append(act_idx.value)
                    if done_flag.value:
                        slot_ll_score[s] = ll_sc.value
                        slot_landlord[s] = -1
                else:
                    is_first_tok = (slot_step_z0[s] is None)
                    tok = greedy_tok
                    if is_first_tok:
                        slot_step_z0[s] = z.copy()
                        slot_step_z1[s] = None
                        slot_greedy_t0[s] = greedy_tok
                        slot_deviated[s] = False
                        n_leg = lib.env_get_legal_toks(env, s, t0_buf.ctypes.data, t1_buf.ctypes.data, tlen_buf.ctypes.data)
                        slot_tc[s] = (t0_buf[:n_leg].copy(), t1_buf[:n_leg].copy(), n_leg)
                        if explore_slot[s] and slot_ply[s] < explore_plies and rng.random() < 0.20:
                            legal_toks = np.where(mask > 0)[0]
                            if len(legal_toks) > 1:
                                order = legal_toks[np.argsort(z[legal_toks])[::-1][:3]]
                                lv = (z[order] - z[order[0]]) / explore_temp
                                ep = np.exp(np.clip(lv, -20, 0))
                                ep /= ep.sum()
                                tok = int(rng.choice(order, p=ep))
                                if tok != greedy_tok:
                                    slot_deviated[s] = True
                    elif slot_step_z1[s] is None and not slot_deviated[s]:
                        slot_step_z1[s] = z.copy()

                    fin = lib.env_step_token(env, s, tok, ct.byref(act_idx), ct.byref(n_act), ct.byref(done_flag), ct.byref(ll_sc))
                    if fin == 1:
                        step_i = len(slot_actions[s])
                        slot_actions[s].append(act_idx.value)
                        tc_t0, tc_t1, tc_n = slot_tc[s]
                        if tc_n > 1:
                            probs = build_soft_probs(
                                tc_t0, tc_t1, tc_n,
                                slot_step_z0[s],
                                slot_greedy_t0[s] if not slot_deviated[s] else -1,
                                slot_step_z1[s] if not slot_deviated[s] else None,
                                act_idx.value,
                            )
                            best_a = act_idx.value if not slot_deviated[s] else int(np.argmax(probs))
                            slot_play_recs[s].append((step_i, seat, probs, best_a))
                        slot_step_z0[s] = None
                        slot_step_z1[s] = None
                        slot_ply[s] += 1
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
        if done_games % 512 == 0 or done_games == num_games:
            dt = time.perf_counter() - t_start
            print(
                f"[{out_path.name}] {done_games}/{num_games} games | play={len(play_game_idx)} "
                f"bid={len(bid_game_idx)} | {done_games/dt:.1f} g/s ({total_fwd/dt:.0f} fwd/s) | {dt:.1f}s",
                flush=True,
            )

    lib.env_destroy(env)
    hd.hd_runner_destroy(runner)

    out_path.parent.mkdir(parents=True, exist_ok=True)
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
    print(f"Saved {out_path} ({out_path.stat().st_size / (1<<20):.1f} MiB)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=200000001)
    p.add_argument("--games", type=int, default=3072)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--explore", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=20260901)
    p.add_argument("--out", type=Path, default=CACHE / "shard_00.npz")
    args = p.parse_args()
    collect_shard(args.start, args.games, args.out, args.batch, args.explore, rng_seed=args.seed)
