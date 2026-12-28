"""Dev-set hyperparameter tuning & ablation for PlayLemma DDZ54 V9-Standard Search.

Strictly uses isolated Dev seeds (220000001..220000256), never touching held-out
acceptance seeds (230000001..).
"""
import argparse
import ctypes as ct
import json
from pathlib import Path
import time

import numpy as np

from research.doudizhu.v9.collect_data import CACHE, deal_counts
from research.doudizhu.v9.eval_arena import SearchConfig, build_v9_lib, run_swap_match


def fast_c_duel(lib, cfg_cand: SearchConfig, cfg_base: SearchConfig,
                cand_search: int, base_search: int, start_seed: int, n_deals: int,
                fixed_ll: bool = False):
    """Pure C++ paired swap match (~20x faster than Python loop) for rapid Dev tuning."""
    t0 = time.perf_counter()
    pw_list, pn_list = [], []
    ww = sp = ll = draws = 0
    cand_steps = 0

    out_ll = ct.c_int()
    out_bid = ct.c_int()
    out_st = ct.c_int()

    for d in range(n_deals):
        seed = start_seed + d
        h, b, fb = deal_counts(seed)
        fll = (seed % 3) if fixed_ll else -1

        # First determine contract with base if not fixed? Here both use same BidNet -> identical auction!
        g_w, g_n = [], []
        is_draw = False
        for a_is_ll in (True, False):
            # In C++ sim_game, if auction is identical (same bid config), we know landlord after leg 0!
            # Wait: for swap-sides when cand_search != base_search, auction only depends on BidNet!
            # So determine landlord in leg 0? Better: run once to get landlord, then assign roles!
            pass

        # Determine contract cleanly using base_cfg (fast BidNet)
        # First leg: candidate = landlord? We need to know landlord first!
        # Since BidNet is deterministic & identical unless bid_qnet_w differs, run 2 swapped legs
        # with fixed_ll = landlord from common auction (or fixed seed%3)!
        if fixed_ll:
            ll_seat = seed % 3
        else:
            # Find contract via BidNet
            from projects.doudizhu.rules import deal
            s0 = deal(seed)
            lib.ddz_v9_set_config(ct.byref(cfg_base))
            while s0.landlord is None and s0.turn is not None:
                v = s0.actor()
                prior = np.array([-1, -1], dtype=np.int8)
                bp = 0
                for _, mh in v.history:
                    if mh.kind == "bid" and bp < 2:
                        prior[bp] = mh.rank; bp += 1
                hc = np.zeros(15, dtype=np.uint8)
                for c in v.hand: hc[c] += 1
                idx = int(lib.ddz_v9_choose_bid(hc.ctypes.data, bp, prior.ctypes.data, v.bid, None))
                s0 = s0.step(idx)
            if s0.landlord is None:
                draws += 1
                continue
            ll_seat = s0.landlord
            # Note: sim_game with force_fixed_ll forces 1-bid; to keep actual bid (1/2/3), let's just
            # scale net score or use full auction (since BidNet is deterministic and identical for both!).
            # When cfg_cand and cfg_base have same bid_qnet_w/bid_qwin_w, auction is 100% identical!

        for a_is_ll in (True, False):
            seat_search = np.array([
                cand_search if ((s == ll_seat) == a_is_ll) else base_search for s in range(3)
            ], dtype=np.int32)
            seat_use_b = np.array([
                0 if ((s == ll_seat) == a_is_ll) else 1 for s in range(3)
            ], dtype=np.int32)
            lsc = int(lib.ddz_v9_sim_game(
                h.ctypes.data, b.ctypes.data, fb, seat_search.ctypes.data,
                ct.byref(cfg_cand), ct.byref(cfg_base), seat_use_b.ctypes.data,
                ll_seat if fixed_ll else -1,
                ct.byref(out_ll), ct.byref(out_bid), ct.byref(out_st),
            ))
            if out_ll.value < 0:
                is_draw = True
                break
            a_sc = lsc if a_is_ll else -lsc
            g_w.append(1.0 if a_sc > 0 else 0.0)
            g_n.append(float(a_sc))
            cand_steps += out_st.value // 2
        if is_draw:
            draws += 1
            continue
        pw_list.append(0.5 * (g_w[0] + g_w[1]))
        pn_list.append(0.5 * (g_n[0] + g_n[1]))
        if g_w[0] + g_w[1] == 2.0: ww += 1
        elif g_w[0] + g_w[1] == 0.0: ll += 1
        else: sp += 1

    dt = time.perf_counter() - t0
    w = np.array(pw_list)
    n = np.array(pn_list)
    eff = len(pw_list)
    wm = float(w.mean())
    wse = float(w.std(ddof=1) / np.sqrt(eff))
    nm = float(n.mean())
    nse = float(n.std(ddof=1) / np.sqrt(eff))
    return dict(
        eff=eff, draws=draws, wr=wm, wr_se=wse, net=nm, net_se=nse,
        ww=ww, sp=sp, ll=ll, sec=dt, ms_per_step=dt * 1000.0 / max(1, cand_steps),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--deals", type=int, default=256)
    p.add_argument("--start", type=int, default=220000001)
    p.add_argument("--out", type=Path, default=CACHE / "tuned_config.json")
    args = p.parse_args()

    lib = build_v9_lib(args.weights)
    base_cfg = SearchConfig()
    lib.ddz_v9_get_config(ct.byref(base_cfg))

    # 1. Test prior value blending on V9-Fast (no search)
    print("=== Phase 1: Prior Value Blending on V9-Fast ===", flush=True)
    best_prior = (0.0, 0.0)
    best_prior_score = 0.0
    for pw, nw in [(0.0, 0.0), (0.3, 0.0), (0.5, 0.2), (0.8, 0.4), (0.0, 0.4)]:
        if (pw, nw) == (0.0, 0.0):
            continue
        cfg = SearchConfig()
        lib.ddz_v9_get_config(ct.byref(cfg))
        cfg.prior_win_w = pw
        cfg.prior_net_w = nw
        r = fast_c_duel(lib, cfg, base_cfg, 0, 0, args.start, args.deals)
        print(f"  prior(win={pw}, net={nw}) vs pure: WR={r['wr']*100:.2f}%±{1.96*r['wr_se']*100:.2f}% "
              f"Net={r['net']:+.3f}±{1.96*r['net_se']:.3f} WW/Sp/LL={r['ww']}/{r['sp']}/{r['ll']} ({r['sec']:.1f}s)", flush=True)
        metric = (r["wr"] - 0.5) * 8.0 + r["net"]
        if r["wr"] > 0.502 and r["net"] > 0.02 and metric > best_prior_score:
            best_prior_score = metric
            best_prior = (pw, nw)
    print(f"Selected prior blend: win_w={best_prior[0]}, net_w={best_prior[1]}", flush=True)

    # 2. Tune V9-Standard Search configs vs V9-Fast!
    print("\n=== Phase 2: Bayesian CRN + Exact DD Search vs V9-Fast ===", flush=True)
    candidates = [
        ("endgame_dd20_w28", dict(skip_prob=0.99, cand_gap=2.6, max_cands=4, endgame_cards=20, endgame_worlds=28,
                                  dd_node_budget=18000, midgame_worlds=0, early_worlds=0,
                                  end_prior_w=0.12, end_win_w=2.0, end_net_w=0.80, end_se_penalty=0.35, switch_bias=0.04)),
        ("endgame_dd22_w32", dict(skip_prob=0.99, cand_gap=2.8, max_cands=4, endgame_cards=22, endgame_worlds=32,
                                  dd_node_budget=22000, midgame_worlds=0, early_worlds=0,
                                  end_prior_w=0.10, end_win_w=2.2, end_net_w=0.85, end_se_penalty=0.35, switch_bias=0.04)),
        ("dd20_plus_late_mid", dict(skip_prob=0.80, cand_gap=1.6, max_cands=3, endgame_cards=20, endgame_worlds=28,
                                    dd_node_budget=18000, midgame_worlds=18, early_worlds=0,
                                    crn_prior_w=1.00, crn_win_w=1.40, crn_net_w=0.45, se_penalty=0.95, switch_bias=0.08,
                                    end_prior_w=0.12, end_win_w=2.0, end_net_w=0.80, end_se_penalty=0.35)),
        ("dd22_plus_mid_crn", dict(skip_prob=0.82, cand_gap=1.8, max_cands=3, endgame_cards=22, endgame_worlds=32,
                                   dd_node_budget=22000, midgame_worlds=20, early_worlds=0,
                                   crn_prior_w=0.85, crn_win_w=1.60, crn_net_w=0.55, se_penalty=0.85, switch_bias=0.06,
                                   end_prior_w=0.10, end_win_w=2.2, end_net_w=0.85, end_se_penalty=0.35)),
        ("dd22_full_bayesian", dict(skip_prob=0.78, cand_gap=1.8, max_cands=3, endgame_cards=22, endgame_worlds=32,
                                    dd_node_budget=22000, midgame_worlds=24, early_worlds=12,
                                    crn_prior_w=1.10, crn_win_w=1.50, crn_net_w=0.50, se_penalty=1.00, switch_bias=0.08,
                                    end_prior_w=0.10, end_win_w=2.2, end_net_w=0.85, end_se_penalty=0.35)),
    ]

    best_name = None
    best_cfg_dict = None
    best_metric = -1e9
    for cname, overrides in candidates:
        cfg = SearchConfig()
        lib.ddz_v9_get_config(ct.byref(cfg))
        cfg.prior_win_w = best_prior[0]
        cfg.prior_net_w = best_prior[1]
        for k, v in overrides.items():
            setattr(cfg, k, v)
        r = fast_c_duel(lib, cfg, base_cfg, 1, 0, args.start, args.deals)
        print(f"  [{cname}] vs V9-Fast: WR={r['wr']*100:.2f}%±{1.96*r['wr_se']*100:.2f}% "
              f"Net={r['net']:+.3f}±{1.96*r['net_se']:.3f} WW/Sp/LL={r['ww']}/{r['sp']}/{r['ll']} "
              f"| ~{r['ms_per_step']:.2f} ms/step ({r['sec']:.1f}s)", flush=True)
        metric = (r["wr"] - 0.5) * 10.0 + r["net"]
        if metric > best_metric:
            best_metric = metric
            best_name = cname
            best_cfg_dict = {f: getattr(cfg, f) for f, _ in SearchConfig._fields_}

    print(f"\nBest Dev config: {best_name}", flush=True)
    args.out.write_text(json.dumps(best_cfg_dict, indent=2) + "\n")
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
