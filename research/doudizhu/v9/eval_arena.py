"""Fast, strictly isolated paired DDZ54-call-v1 benchmark arena for PlayLemma V9.

Supports:
  - V9-Fast (pure C++ PlayNetV9 + BidNetV9 + tactical/proof)
  - V9-Standard (C++ PlayNetV9 + BidNetV9 + Bayesian CRN Search + Exact DD Endgame Solver)
  - Platform V4.1 (current standard baseline)
  - Platform V1 (current fast baseline)
  - Platform V2 (heuristic baseline)
  - Offline research baselines: HyperDou-Net v1.0 (C++ AMX), DouZero ResNet, FPDou (score/winrate)

Reports win rate (95% CI), mean net score/game (95% CI), paired WW/Split/LL + exact two-sided
binomial sign test p-value, and per-step inference latency (ms/step).
"""
import argparse
import ctypes as ct
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np

from engines.doudizhu import endplay, player as ddz_player
from projects.doudizhu.rules import NAMES, deal, settle
from research.doudizhu.v9.collect_data import CACHE, build_batch_env, build_hd_amx, deal_counts

ROOT = Path(__file__).resolve().parents[3]
V9_LIB_PATH = CACHE / "libddz_v9.so"
KIND_TO_ID = {k: i for i, k in enumerate(NAMES)}
KIND_TO_ID["bid"] = 15
WIDTHS = {"straight": 1, "pairs": 2, "plane": 3, "plane_one": 4, "plane_pair": 5}


class SearchConfig(ct.Structure):
    _fields_ = [
        ("prior_win_w", ct.c_float),
        ("prior_net_w", ct.c_float),
        ("skip_prob", ct.c_float),
        ("cand_gap", ct.c_float),
        ("max_cands", ct.c_int),
        ("endgame_cards", ct.c_int),
        ("endgame_worlds", ct.c_int),
        ("dd_node_budget", ct.c_int),
        ("midgame_worlds", ct.c_int),
        ("early_worlds", ct.c_int),
        ("max_rollout_plies", ct.c_int),
        ("crn_prior_w", ct.c_float),
        ("crn_win_w", ct.c_float),
        ("crn_net_w", ct.c_float),
        ("se_penalty", ct.c_float),
        ("switch_bias", ct.c_float),
        ("end_prior_w", ct.c_float),
        ("end_win_w", ct.c_float),
        ("end_net_w", ct.c_float),
        ("end_se_penalty", ct.c_float),
        ("proof_budget", ct.c_int),
        ("bid_qnet_w", ct.c_float),
        ("bid_qwin_w", ct.c_float),
        ("mid_ply1_worlds", ct.c_int),
        ("mid_ply1_w", ct.c_float),
    ]


def build_v9_lib(weight_path: Path | None = None):
    CACHE.mkdir(parents=True, exist_ok=True)
    src = ROOT / "engines/doudizhu/ddz_v9.cpp"
    hdrs = [
        ROOT / "engines/doudizhu/ddz_core.hpp",
        ROOT / "engines/doudizhu/ddz_features.hpp",
        ROOT / "engines/doudizhu/ddz_net.hpp",
        ROOT / "engines/doudizhu/ddz_endgame.hpp",
        ROOT / "engines/doudizhu/ddz_search.hpp",
    ]
    need = not V9_LIB_PATH.exists() or any(p.stat().st_mtime > V9_LIB_PATH.stat().st_mtime for p in [src, *hdrs])
    if need:
        subprocess.run(
            ["clang++", "-O3", "-ffast-math", "-mcpu=native", "-std=c++17", "-shared", "-fPIC",
             str(src), "-o", str(V9_LIB_PATH)],
            check=True,
        )
    lib = ct.CDLL(str(V9_LIB_PATH))
    lib.ddz_v9_load.argtypes = [ct.c_char_p]
    lib.ddz_v9_load.restype = ct.c_int
    lib.ddz_v9_is_loaded.restype = ct.c_int
    lib.ddz_v9_set_config.argtypes = [ct.POINTER(SearchConfig)]
    lib.ddz_v9_get_config.argtypes = [ct.POINTER(SearchConfig)]
    lib.ddz_v9_choose_bid.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p]
    lib.ddz_v9_choose_bid.restype = ct.c_int
    lib.ddz_v9_choose_play.argtypes = [
        ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int,
        ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_int, ct.c_int, ct.c_int,
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ]
    lib.ddz_v9_choose_play.restype = ct.c_int
    lib.ddz_v9_sim_game.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p,
        ct.POINTER(SearchConfig), ct.POINTER(SearchConfig), ct.c_void_p,
        ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ]
    lib.ddz_v9_sim_game.restype = ct.c_int
    if weight_path is not None:
        ok = lib.ddz_v9_load(str(weight_path).encode())
        assert ok == 1, f"Failed to load V9 weights: {weight_path}"
    return lib


def _to_cnt(cards):
    a = np.zeros(15, dtype=np.uint8)
    for c in cards:
        a[c] += 1
    return a


class V9Player:
    def __init__(self, lib, use_search: bool = False, cfg: SearchConfig | None = None):
        self.lib = lib
        self.use_search = 1 if use_search else 0
        self.cfg = cfg

    def __call__(self, v):
        if self.cfg is not None:
            self.lib.ddz_v9_set_config(ct.byref(self.cfg))
        if v.landlord is None:
            prior = np.array([-1, -1], dtype=np.int8)
            bp = 0
            for _, m in v.history:
                if m.kind == "bid" and bp < 2:
                    prior[bp] = m.rank
                    bp += 1
            hc = _to_cnt(v.hand)
            return int(self.lib.ddz_v9_choose_bid(hc.ctypes.data, bp, prior.ctypes.data, v.bid, None))
        if len(v.actions) == 1:
            return 0
        hc = _to_cnt(v.hand)
        bc = _to_cnt(v.bottom)
        cnts = np.array(v.counts, dtype=np.int32)
        hl = len(v.history)
        hs = np.array([s0 for s0, _ in v.history], dtype=np.int32)
        hk = np.array([KIND_TO_ID[m.kind] for _, m in v.history], dtype=np.uint8)
        hr = np.array([m.rank for _, m in v.history], dtype=np.int8)
        hlen = np.array([len(m.cards) for _, m in v.history], dtype=np.uint8)
        hrun = np.array([
            len(m.cards) // WIDTHS[m.kind] if m.kind in WIDTHS else int(len(m.cards) > 0)
            for _, m in v.history
        ], dtype=np.uint8)
        hcrd = np.stack([_to_cnt(m.cards) for _, m in v.history]) if hl else np.zeros((1, 15), np.uint8)
        idx = int(self.lib.ddz_v9_choose_play(
            v.seat, hc.ctypes.data, cnts.ctypes.data, v.landlord, bc.ctypes.data, v.bid,
            hl, hs.ctypes.data, hk.ctypes.data, hr.ctypes.data, hlen.ctypes.data, hrun.ctypes.data,
            hcrd.ctypes.data, self.use_search, 0, len(v.actions),
            None, None, None, None, None,
        ))
        assert 0 <= idx < len(v.actions), f"V9 returned invalid action {idx}/{len(v.actions)}"
        return idx


class HyperDouAMXPlayer:
    """Per-game wrapper around C++ AMX HyperDou-Net v1.0 (3 isolated seat caches)."""
    _hd = None

    def __init__(self):
        if HyperDouAMXPlayer._hd is None:
            HyperDouAMXPlayer._hd = build_hd_amx()
        self.hd = HyperDouAMXPlayer._hd
        self.runner = self.hd.hd_runner_create(3, 1)
        self.logits = np.empty(134, dtype=np.float32)
        self.sid = np.empty(1, dtype=np.int32)
        self.pos = np.empty(1, dtype=np.int32)

    def __del__(self):
        if hasattr(self, "runner") and self.runner:
            self.hd.hd_runner_destroy(self.runner)
            self.runner = None

    def __call__(self, v):
        from benchmarks.doudizhu import hyper, v7_bid
        fields = v7_bid.public_bids(v)
        landlord, seat_rel, calls, high = fields
        self.sid[0] = v.seat
        if v.landlord is None:
            local, glob = v7_bid.opening(v)
            glob[0] = 1
            glob[3:5] = landlord, seat_rel
            glob[6:9] = calls + [0] * (3 - len(calls))
            glob[9] = high
            glob[13] = min(glob[20], 5) + int(high >= 2)
            self.pos[0] = len(calls)
            loc_c = np.ascontiguousarray(local, dtype=np.int32)
            glb_c = np.ascontiguousarray(glob, dtype=np.int32)
            self.hd.hd_runner_step(self.runner, 1, self.sid.ctypes.data, loc_c.ctypes.data,
                                   glb_c.ctypes.data, self.pos.ctypes.data, self.logits.ctypes.data)
            vals = [self.logits[125 + m.rank] for m in v.actions]
            return int(np.argmax(vals))
        local, glob, pos = hyper.observation(v)
        glob[0] = 1
        glob[3:5] = landlord, seat_rel
        glob[6:9] = calls + [0] * (3 - len(calls))
        glob[9] = high
        glob[13] = min(glob[20], 5) + int(high >= 2)
        legal = [(i, hyper.tokens(m)) for i, m in enumerate(v.actions)]
        prefix = []
        while True:
            self.pos[0] = pos + len(calls) + len(prefix)
            loc_c = np.ascontiguousarray(local, dtype=np.int32)
            glb_c = np.ascontiguousarray(glob, dtype=np.int32)
            self.hd.hd_runner_step(self.runner, 1, self.sid.ctypes.data, loc_c.ctypes.data,
                                   glb_c.ctypes.data, self.pos.ctypes.data, self.logits.ctypes.data)
            choices = sorted({seq[len(prefix)] for _, seq in legal})
            c = max(choices, key=self.logits.__getitem__)
            legal = [(i, seq) for i, seq in legal if seq[len(prefix)] == c]
            prefix.append(c)
            if len(legal[0][1]) == len(prefix):
                return legal[0][0]
            hyper.assemble(local, glob, prefix)


def exact_sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    # Exact two-sided binomial p-value sum_{i=0..k} C(n, i) * 2^(1-n)
    total = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * total / (2.0 ** n))


def make_factory(name: str, v9_lib=None, cfg: SearchConfig | None = None):
    if name == "v9-fast":
        return lambda: V9Player(v9_lib, use_search=False, cfg=cfg)
    if name == "v9-standard":
        return lambda: V9Player(v9_lib, use_search=True, cfg=cfg)
    if name == "v4.1":
        return lambda: endplay.choose
    if name == "v1":
        return lambda: (lambda v: ddz_player.choose(v, "v1"))
    if name == "v2":
        return lambda: (lambda v: ddz_player.choose(v, "v2"))
    if name == "hd-bid123":
        return lambda: HyperDouAMXPlayer()
    if name == "resnet":
        from benchmarks.doudizhu import residual
        def _res(v):
            if v.landlord is None:
                return ddz_player.choose(v, "v2")
            if len(v.actions) == 1:
                return 0
            return int(np.argmax(residual.forward(*residual.observation(v, range(len(v.actions))))))
        return lambda: _res
    if name == "fpdou-score":
        from benchmarks.doudizhu import fpdou
        return lambda: (lambda v: ddz_player.choose(v, "v2") if v.landlord is None else fpdou.choose(v, "score"))
    if name == "fpdou-wp":
        from benchmarks.doudizhu import fpdou
        return lambda: (lambda v: ddz_player.choose(v, "v2") if v.landlord is None else fpdou.choose(v, "winrate"))
    raise ValueError(f"Unknown policy: {name}")


def summarize_paired(name: str, pair_wins: list[float], pair_nets: list[float],
                     ww: int, split: int, ll: int, draws: int,
                     ta: float, sa: int, tb: float, sb: int) -> dict:
    eff = len(pair_wins)
    w_arr = np.array(pair_wins, dtype=np.float64)
    n_arr = np.array(pair_nets, dtype=np.float64)
    w_mean = float(w_arr.mean())
    w_se = float(w_arr.std(ddof=1) / math.sqrt(eff)) if eff > 1 else 0.0
    n_mean = float(n_arr.mean())
    n_se = float(n_arr.std(ddof=1) / math.sqrt(eff)) if eff > 1 else 0.0
    p_val = exact_sign_test_p(ww, ll)
    res = dict(
        matchup=name,
        effective_deals=eff,
        draws=draws,
        total_games=2 * eff,
        win_rate=w_mean,
        win_ci95=[w_mean - 1.96 * w_se, w_mean + 1.96 * w_se],
        mean_net=n_mean,
        net_ci95=[n_mean - 1.96 * n_se, n_mean + 1.96 * n_se],
        total_net=int(round(n_arr.sum() * 2)),
        paired_ww_split_ll=[ww, split, ll],
        sign_test_p=p_val,
        ms_per_step_a=ta / max(1, sa) * 1000.0,
        ms_per_step_b=tb / max(1, sb) * 1000.0,
    )
    print(
        f"[{name}] eff={eff} (draws={draws}, games={2*eff}) | "
        f"WR={w_mean*100:.2f}% [{res['win_ci95'][0]*100:.2f}%, {res['win_ci95'][1]*100:.2f}%] | "
        f"Net={n_mean:+.3f} [{res['net_ci95'][0]:+.3f}, {res['net_ci95'][1]:+.3f}] (tot={res['total_net']:+d}) | "
        f"WW/Sp/LL={ww}/{split}/{ll} (p={p_val:.2e}) | "
        f"ms/step: A={res['ms_per_step_a']:.2f} vs B={res['ms_per_step_b']:.2f}",
        flush=True,
    )
    return res


def run_swap_match(name_a: str, name_b: str, start_seed: int, n_deals: int,
                   bid_source: str = "a", v9_lib=None, cfg_a=None, cfg_b=None) -> dict:
    """Paired Landlord-vs-Farmers swap match.
    bid_source: 'a', 'b', 'hd-bid123', 'v2', or 'fixed' (seed%3 bids 1).
    """
    make_a = make_factory(name_a, v9_lib, cfg_a)
    make_b = make_factory(name_b, v9_lib, cfg_b)
    if bid_source == "a":
        make_bid = make_a
    elif bid_source == "b":
        make_bid = make_b
    elif bid_source == "fixed":
        make_bid = None
    else:
        make_bid = make_factory(bid_source, v9_lib, cfg_a)

    pair_wins, pair_nets = [], []
    ww = split = ll_cnt = draws = 0
    ta = tb = 0.0
    sa = sb = 0

    for d in range(n_deals):
        seed = start_seed + d
        s0 = deal(seed)
        if bid_source == "fixed":
            while s0.landlord is None and s0.turn is not None:
                s0 = s0.step(int(s0.turn == seed % 3))
        else:
            bid_p = make_bid()
            while s0.landlord is None and s0.turn is not None:
                s0 = s0.step(bid_p(s0.actor()))
        if s0.turn is None:
            draws += 1
            continue

        g_wins = []
        g_nets = []
        for a_is_ll in (True, False):
            s = s0
            # Re-run auction for HyperDou KV-cache continuity if either side is hd-bid123
            if "hd-bid123" in (name_a, name_b):
                s_full = deal(seed)
                pa = make_a()
                pb = make_b()
                # Feed the exact auction moves to both sides' caches if they are HyperDou
                for seat_h, mv_h in s0.history:
                    v_h = s_full.actor()
                    idx_h = v_h.actions.index(mv_h)
                    if name_a == "hd-bid123":
                        pa(v_h)
                    if name_b == "hd-bid123":
                        pb(v_h)
                    s_full = s_full.step(idx_h)
                s = s_full
            else:
                pa = make_a()
                pb = make_b()

            while s.turn is not None:
                v = s.actor()
                is_a = (v.seat == s.landlord) == a_is_ll
                t0 = time.perf_counter()
                act = pa(v) if is_a else pb(v)
                dt = time.perf_counter() - t0
                if is_a:
                    ta += dt; sa += 1
                else:
                    tb += dt; sb += 1
                s = s.step(act)
            sc = settle(s)["scores"]
            ll = s.landlord
            a_sc = sc[ll] if a_is_ll else (sc[(ll + 1) % 3] + sc[(ll + 2) % 3])
            g_wins.append(1.0 if a_sc > 0 else 0.0)
            g_nets.append(float(a_sc))

        pw = 0.5 * (g_wins[0] + g_wins[1])
        pn = 0.5 * (g_nets[0] + g_nets[1])
        pair_wins.append(pw)
        pair_nets.append(pn)
        if g_wins[0] + g_wins[1] == 2.0:
            ww += 1
        elif g_wins[0] + g_wins[1] == 0.0:
            ll_cnt += 1
        else:
            split += 1

    return summarize_paired(
        f"{name_a} vs {name_b} (bid={bid_source})",
        pair_wins, pair_nets, ww, split, ll_cnt, draws, ta, sa, tb, sb,
    )


def run_independent_bid_match(name_a: str, name_b: str, start_seed: int, n_deals: int,
                              v9_lib=None, cfg_a=None, cfg_b=None) -> dict:
    """Duplicate independent-bidding + play match (1 seat A vs 2 seats B, mirrored with 1 seat B vs 2 seats A).
    Tests BOTH bidding quality AND card play simultaneously with zero shared bidder!
    """
    make_a = make_factory(name_a, v9_lib, cfg_a)
    make_b = make_factory(name_b, v9_lib, cfg_b)

    deal_wdiff, deal_ndiff = [], []
    a_tot_w = b_tot_w = a_tot_n = b_tot_n = 0.0
    a_draws = b_draws = 0
    ta = tb = 0.0
    sa = sb = 0
    ww = split = ll_cnt = 0

    for d in range(n_deals):
        seed = start_seed + d
        dw = 0.0
        dn = 0.0
        for seat_k in range(3):
            # Game 1: A at seat_k, B at other 2 seats
            s = deal(seed)
            pa = make_a()
            pb1, pb2 = make_b(), make_b()
            while s.turn is not None:
                v = s.actor()
                t0 = time.perf_counter()
                if v.seat == seat_k:
                    act = pa(v)
                    ta += time.perf_counter() - t0; sa += 1
                else:
                    act = (pb1 if v.seat == (seat_k + 1) % 3 else pb2)(v)
                    tb += time.perf_counter() - t0; sb += 1
                s = s.step(act)
            if s.landlord is None:
                a_draws += 1; aw = 0.5; an = 0.0
            else:
                an = float(settle(s)["scores"][seat_k])
                aw = 1.0 if an > 0 else 0.0

            # Game 2 (mirror): B at seat_k, A at other 2 seats
            s = deal(seed)
            pb = make_b()
            pa1, pa2 = make_a(), make_a()
            while s.turn is not None:
                v = s.actor()
                t0 = time.perf_counter()
                if v.seat == seat_k:
                    act = pb(v)
                    tb += time.perf_counter() - t0; sb += 1
                else:
                    act = (pa1 if v.seat == (seat_k + 1) % 3 else pa2)(v)
                    ta += time.perf_counter() - t0; sa += 1
                s = s.step(act)
            if s.landlord is None:
                b_draws += 1; bw = 0.5; bn = 0.0
            else:
                bn = float(settle(s)["scores"][seat_k])
                bw = 1.0 if bn > 0 else 0.0

            a_tot_w += aw; b_tot_w += bw
            a_tot_n += an; b_tot_n += bn
            dw += (aw - bw) / 3.0
            dn += (an - bn) / 3.0
            if aw > bw: ww += 1
            elif aw < bw: ll_cnt += 1
            else: split += 1

        deal_wdiff.append(dw)
        deal_ndiff.append(dn)

    w_arr = np.array(deal_wdiff)
    n_arr = np.array(deal_ndiff)
    wm, wse = float(w_arr.mean()), float(w_arr.std(ddof=1) / math.sqrt(n_deals))
    nm, nse = float(n_arr.mean()), float(n_arr.std(ddof=1) / math.sqrt(n_deals))
    p_val = exact_sign_test_p(ww, ll_cnt)
    tot_seats = 3 * n_deals
    res = dict(
        matchup=f"FullBid-3Seat: {name_a} vs {name_b}",
        deals=n_deals,
        total_games=6 * n_deals,
        a_seat_wr=a_tot_w / tot_seats,
        b_seat_wr=b_tot_w / tot_seats,
        wr_diff_pp=wm * 100.0,
        wr_diff_ci95=[(wm - 1.96 * wse) * 100.0, (wm + 1.96 * wse) * 100.0],
        a_seat_net=a_tot_n / tot_seats,
        b_seat_net=b_tot_n / tot_seats,
        net_diff=nm,
        net_diff_ci95=[nm - 1.96 * nse, nm + 1.96 * nse],
        a_draws=a_draws,
        b_draws=b_draws,
        seat_pairs_win_tie_loss=[ww, split, ll_cnt],
        sign_test_p=p_val,
        ms_per_step_a=ta / max(1, sa) * 1000.0,
        ms_per_step_b=tb / max(1, sb) * 1000.0,
    )
    print(
        f"[FullBid-3Seat {name_a} vs {name_b}] deals={n_deals} (games={6*n_deals}) | "
        f"A_WR={res['a_seat_wr']*100:.2f}% vs B_WR={res['b_seat_wr']*100:.2f}% (diff={wm*100:+.2f}pp [{res['wr_diff_ci95'][0]:+.2f}, {res['wr_diff_ci95'][1]:+.2f}]) | "
        f"A_Net={res['a_seat_net']:+.3f} vs B_Net={res['b_seat_net']:+.3f} (diff={nm:+.3f} [{res['net_diff_ci95'][0]:+.3f}, {res['net_diff_ci95'][1]:+.3f}]) | "
        f"W/T/L={ww}/{split}/{ll_cnt} (p={p_val:.2e}) | ms/step: A={res['ms_per_step_a']:.2f} B={res['ms_per_step_b']:.2f}",
        flush=True,
    )
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--a", default="v9-fast")
    p.add_argument("--b", default="v4.1")
    p.add_argument("--mode", choices=("swap", "full3"), default="swap")
    p.add_argument("--bid", default="a")
    p.add_argument("--start", type=int, default=220000001)
    p.add_argument("--deals", type=int, default=128)
    args = p.parse_args()

    lib = build_v9_lib(args.weights)
    if args.mode == "swap":
        run_swap_match(args.a, args.b, args.start, args.deals, args.bid, lib)
    else:
        run_independent_bid_match(args.a, args.b, args.start, args.deals, lib)
