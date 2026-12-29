// First-party C++17 Bayesian Belief-Conditioned CRN Lookahead Search & V9 Engine
// for DDZ54-call-v1. Strictly public-information only and 100% deterministic.
#pragma once

#include "ddz_endgame.hpp"
#include <algorithm>
#include <atomic>
#include <future>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ddz {

// Fast deterministic SplitMix64 PRNG seeded strictly from public observation hash.
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline int rand_int(int n) {
        return static_cast<int>(next() % static_cast<uint64_t>(n));
    }
};

inline uint64_t hash_public_state(const PublicState& ps) {
    uint64_t h = 0x517cc1b727220a95ULL;
    auto mix = [&](uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(ps.my_hand.pack());
    mix(ps.unseen.pack());
    mix(ps.rem_bottom.pack());
    mix((uint64_t(ps.seat) << 0) | (uint64_t(ps.landlord + 1) << 4) |
        (uint64_t(ps.bid) << 8) | (uint64_t(ps.counts[1]) << 12) |
        (uint64_t(ps.counts[2]) << 18) | (uint64_t(ps.total_plays) << 24) |
        (uint64_t(ps.bombs_total) << 36));
    mix(ps.played[0].pack());
    mix(ps.played[1].pack());
    mix(ps.played[2].pack());
    mix(ps.target.kind | (uint64_t(ps.target.rank + 1) << 8) | (uint64_t(ps.target.len) << 16));
    return h ? h : 1ULL;
}

struct SearchConfig {
    // Prior blending weights (policy_logit + win_w * dist_win + net_w * dist_net)
    float prior_win_w = 0.0f;
    float prior_net_w = 0.0f;

    // Adaptive search triggering
    float skip_prob = 0.88f;     // Skip midgame search if top-1 policy prob >= skip_prob
    float cand_gap = 2.2f;       // Logit gap from #1 to include in search candidates
    int max_cands = 4;           // Max candidates evaluated in search

    // World counts & endgame thresholds
    int endgame_cards = 18;      // Total cards <= this -> exact Double-Dummy Alpha-Beta!
    int endgame_worlds = 24;     // Sampled Bayesian worlds in endgame
    int dd_node_budget = 3500;   // Alpha-beta node cap per world

    int midgame_worlds = 18;     // Sampled Bayesian worlds when total_cards <= 32
    int early_worlds = 12;       // Sampled Bayesian worlds when total_cards > 32
    int max_rollout_plies = 48;  // Max plies in RollNet rollout

    // CRN Fusion parameters (utility = win_w * win + net_w * norm_net)
    float crn_prior_w = 0.45f;   // Weight on PlayNet policy logit difference
    float crn_win_w = 1.60f;     // Weight on CRN win-rate gain
    float crn_net_w = 0.55f;     // Weight on CRN bid-normalized net gain
    float se_penalty = 0.65f;    // Conservative standard-error penalty
    float switch_bias = 0.04f;   // Small tie-break margin favoring neural #1

    // Endgame CRN fusion (exact alpha-beta has near-zero rollout noise!)
    float end_prior_w = 0.12f;
    float end_win_w = 2.00f;
    float end_net_w = 0.85f;
    float end_se_penalty = 0.35f;

    // Public proof budget
    int proof_budget = 1800;

    // Bid calibration weights (blending BidNet policy logit + Q_net + Q_win)
    float bid_qnet_w = 0.0f;
    float bid_qwin_w = 0.0f;

    // Optional 1-ply PlayNet-V9 value-bootstrapped belief search for uncertain midgame positions
    int mid_ply1_worlds = 0;     // Number of Bayesian worlds evaluated with 1-ply PlayNet-V9
    float mid_ply1_w = 0.0f;     // Weight on 1-ply PlayNet-V9 win+net utility
};

struct SampledWorld {
    GameState gs;
    float weight = 1.0f;
};

// Compute Bayesian log-likelihood weight of a sampled concrete world given public pass & auction history.
inline float world_log_weight(const PublicState& ps, const Hand& h_rel1, const Hand& h_rel2) {
    const Hand* hs[3] = {nullptr, &h_rel1, &h_rel2};
    float logw = 0.0f;

    for (int rel = 1; rel <= 2; ++rel) {
        const Hand& h = *hs[rel];
        int cnt = ps.counts[rel];
        // 1. Pass-constraint penalties (downweight worlds contradicting voluntary enemy passes)
        if (ps.max_pass_single[rel] >= 0) {
            int p_r = ps.max_pass_single[rel];
            int violations = 0;
            for (int r = p_r + 1; r < NUM_RANKS; ++r) {
                if (h.c[r] == 1) violations++;
            }
            if (cnt == 1 && violations > 0) {
                logw -= 3.5f;  // 1 card left and passed higher enemy single -> nearly impossible!
            } else {
                logw -= 0.55f * std::min(violations, 4);
            }
        }
        if (ps.max_pass_pair[rel] >= 0) {
            int p_r = ps.max_pass_pair[rel];
            int violations = 0;
            for (int r = p_r + 1; r < 13; ++r) {
                if (h.c[r] == 2) violations++;
            }
            if (cnt == 2 && violations > 0) {
                logw -= 3.5f;  // 2 cards left and passed enemy pair -> nearly impossible!
            } else {
                logw -= 0.70f * std::min(violations, 3);
            }
        }
        if (ps.max_pass_triple[rel] >= 0) {
            int p_r = ps.max_pass_triple[rel];
            int violations = 0;
            for (int r = p_r + 1; r < 13; ++r) {
                if (h.c[r] == 3) violations++;
            }
            logw -= 0.70f * std::min(violations, 2);
        }

        // 2. Auction-strength consistency (reconstruct approximate total controls seen + held)
        int b = ps.bid_rel[rel];
        if (b >= 0) {
            Hand full = h;
            for (int r = 0; r < NUM_RANKS; ++r) full.c[r] += ps.played[rel].c[r];
            int bombs = 0;
            for (int r = 0; r < 13; ++r) if (full.c[r] == 4) bombs++;
            int ctrl = full.c[11] + 2 * full.c[12] + 3 * full.c[13] + 4 * full.c[14]
                     + 3 * (full.c[13] && full.c[14]) + 5 * bombs;
            // Expected rough power center: bid 0 -> ~5.5, bid 1 -> ~8.5, bid 2 -> ~10.5, bid 3 -> ~13.0
            float center = (b == 0) ? 5.5f : (b == 1 ? 8.5f : (b == 2 ? 10.5f : 13.0f));
            float diff = (ctrl - center) / 4.5f;
            logw -= 0.18f * std::min(diff * diff, 4.0f);
        }
    }
    return std::max(logw, -4.5f);
}

// Sample W public-consistent concrete worlds respecting exact card conservation and
// unplayed bottom cards in landlord's hand, weighted by Bayesian pass & auction consistency.
inline void sample_worlds(
    const PublicState& ps,
    int W,
    SplitMix64& rng,
    std::vector<SampledWorld>& worlds
) {
    worlds.clear();
    worlds.reserve(W);

    int seat = ps.seat;
    int s1 = (seat + 1) % 3;
    int s2 = (seat + 2) % 3;
    int ll = ps.landlord;

    // Identify pool cards excluding landlord's guaranteed remaining bottom cards (when we are a farmer)
    Hand base_h1, base_h2;
    int need1 = ps.counts[1];
    Hand free_pool = ps.unseen;

    if (seat != ll) {
        if (s1 == ll) {
            base_h1 = ps.rem_bottom;
            for (int r = 0; r < NUM_RANKS; ++r) {
                free_pool.c[r] -= ps.rem_bottom.c[r];
                need1 -= ps.rem_bottom.c[r];
            }
        } else {
            base_h2 = ps.rem_bottom;
            for (int r = 0; r < NUM_RANKS; ++r) {
                free_pool.c[r] -= ps.rem_bottom.c[r];
            }
        }
    }

    uint8_t cards[54];
    int n_free = 0;
    for (int r = 0; r < NUM_RANKS; ++r) {
        for (int k = 0; k < free_pool.c[r]; ++k) cards[n_free++] = static_cast<uint8_t>(r);
    }

    // Build shared template GameState
    GameState tmpl;
    tmpl.hands[seat] = ps.my_hand;
    tmpl.bottom = ps.bottom;
    tmpl.counts[seat] = static_cast<uint8_t>(ps.counts[0]);
    tmpl.counts[s1] = static_cast<uint8_t>(ps.counts[1]);
    tmpl.counts[s2] = static_cast<uint8_t>(ps.counts[2]);
    tmpl.turn = static_cast<int8_t>(seat);
    tmpl.bid = static_cast<int8_t>(ps.bid);
    tmpl.bidder = static_cast<int8_t>(ll);
    tmpl.landlord = static_cast<int8_t>(ll);
    tmpl.leader = (ps.leader_rel >= 0) ? static_cast<int8_t>((seat + ps.leader_rel) % 3) : -1;
    tmpl.target = ps.target;
    tmpl.first_bidder = static_cast<uint8_t>(ps.first_bidder);
    tmpl.bombs = static_cast<uint8_t>(ps.bombs_total);
    for (int j = 0; j < 3; ++j) {
        int abs_s = (seat + j) % 3;
        tmpl.play_turns[abs_s] = static_cast<uint8_t>(ps.play_turns_rel[j]);
        tmpl.bid_hist[abs_s] = ps.bid_rel[j];
    }

    std::vector<float> logws(W);
    float max_lw = -1e30f;

    for (int w = 0; w < W; ++w) {
        // Partial Fisher-Yates shuffle for the first need1 cards
        for (int i = 0; i < need1; ++i) {
            int j = i + rng.rand_int(n_free - i);
            std::swap(cards[i], cards[j]);
        }
        Hand h1 = base_h1;
        Hand h2 = base_h2;
        for (int i = 0; i < need1; ++i) h1.c[cards[i]]++;
        for (int i = need1; i < n_free; ++i) h2.c[cards[i]]++;

        SampledWorld sw;
        sw.gs = tmpl;
        sw.gs.hands[s1] = h1;
        sw.gs.hands[s2] = h2;
        float lw = world_log_weight(ps, h1, h2);
        logws[w] = lw;
        if (lw > max_lw) max_lw = lw;
        worlds.push_back(sw);
    }

    float wsum = 0.0f;
    for (int w = 0; w < W; ++w) {
        worlds[w].weight = std::exp(logws[w] - max_lw);
        wsum += worlds[w].weight;
    }
    float inv = 1.0f / std::max(wsum, 1e-9f);
    for (int w = 0; w < W; ++w) worlds[w].weight *= inv;
}

// Build exact history-preserving PublicState for nxt_gs.turn after stepping from prev_ps via mv.
inline void step_public_state(const PublicState& prev, const GameState& nxt_gs, const Move& mv, PublicState& out) {
    int prev_s = prev.seat;
    int nxt_s = nxt_gs.turn;
    int shift = (nxt_s - prev_s + 3) % 3;  // old_rel = (new_rel + shift) % 3

    out = PublicState();
    out.seat = nxt_s;
    out.landlord = prev.landlord;
    out.role = (nxt_s - prev.landlord + 3) % 3;
    out.bid = prev.bid;
    out.first_bidder = prev.first_bidder;
    out.bid_pos = prev.bid_pos;
    out.my_hand = nxt_gs.hands[nxt_s];
    out.bottom = prev.bottom;
    out.rem_bottom = prev.rem_bottom;
    if (mv.kind != MK_PASS && prev_s == prev.landlord) {
        for (int r = 0; r < NUM_RANKS; ++r) {
            if (out.rem_bottom.c[r] > 0) {
                out.rem_bottom.c[r] = (out.rem_bottom.c[r] > mv.c[r]) ? (out.rem_bottom.c[r] - mv.c[r]) : 0;
            }
        }
    }
    for (int nr = 0; nr < 3; ++nr) {
        int orl = (nr + shift) % 3;
        out.counts[nr] = nxt_gs.counts[(nxt_s + nr) % 3];
        out.played[nr] = prev.played[orl];
        out.last_move[nr] = prev.last_move[orl];
        out.bid_rel[nr] = prev.bid_rel[orl];
        out.bombs_rel[nr] = prev.bombs_rel[orl];
        out.play_turns_rel[nr] = prev.play_turns_rel[orl];
        out.pass_on_enemy[nr] = prev.pass_on_enemy[orl];
        out.pass_on_ally[nr] = prev.pass_on_ally[orl];
        out.max_pass_single[nr] = prev.max_pass_single[orl];
        out.max_pass_pair[nr] = prev.max_pass_pair[orl];
        out.max_pass_triple[nr] = prev.max_pass_triple[orl];
    }
    int mv_new_rel = (prev_s - nxt_s + 3) % 3;
    out.last_move[mv_new_rel] = mv;
    if (mv.kind == MK_PASS) {
        if (prev.leader_rel >= 0) {
            if (prev.rel_allies(0, prev.leader_rel)) out.pass_on_ally[mv_new_rel]++;
            else {
                out.pass_on_enemy[mv_new_rel]++;
                if (prev.target.kind == MK_SINGLE && prev.target.rank > out.max_pass_single[mv_new_rel])
                    out.max_pass_single[mv_new_rel] = prev.target.rank;
                else if (prev.target.kind == MK_PAIR && prev.target.rank > out.max_pass_pair[mv_new_rel])
                    out.max_pass_pair[mv_new_rel] = prev.target.rank;
            }
        }
    } else {
        for (int r = 0; r < NUM_RANKS; ++r) out.played[mv_new_rel].c[r] += mv.c[r];
        out.play_turns_rel[mv_new_rel]++;
        if (mv.is_trump()) out.bombs_rel[mv_new_rel]++;
    }
    for (int r = 0; r < NUM_RANKS; ++r) {
        int used = out.my_hand.c[r] + out.played[0].c[r] + out.played[1].c[r] + out.played[2].c[r];
        out.unseen.c[r] = static_cast<uint8_t>(DECK_MAX[r] - used);
    }
    out.target = nxt_gs.target;
    out.leader_rel = (nxt_gs.leader >= 0) ? ((nxt_gs.leader - nxt_s + 3) % 3) : -1;
    out.passes_since_leader = (nxt_gs.target.kind == MK_PASS) ? 2 : (out.leader_rel == 2 ? 0 : 1);
    out.bombs_total = nxt_gs.bombs;
    out.total_plays = prev.total_plays + 1;

    // Shift recent[16] left by 1, rotate rel_seat, and append mv
    out.recent_count = std::min(HIST_LEN, prev.recent_count + 1);
    for (int i = 0; i < HIST_LEN - 1; ++i) {
        out.recent[i] = prev.recent[i + 1];
        if (out.recent[i].valid) {
            out.recent[i].rel_seat = static_cast<uint8_t>((out.recent[i].rel_seat + prev_s - nxt_s + 3) % 3);
        }
    }
    RecentPlay rp;
    rp.valid = 1;
    rp.rel_seat = static_cast<uint8_t>(mv_new_rel);
    rp.is_lead = (prev.target.kind == MK_PASS) ? 1 : 0;
    rp.move = mv;
    out.recent[HIST_LEN - 1] = rp;
}

// 1-ply PlayNet-V9 evaluation after playing candidate move `mv` in concrete world `base`.
// Skips forced 1-move replies (e.g. forced PASS) so PlayNet evaluates the first real decision point!
inline float eval_ply1_playnet(
    const V9Weights& weights,
    const PublicState& root_ps,
    const GameState& base,
    const Move& first_move,
    int focus_seat,
    float u_win_w,
    float u_net_w,
    MinLeadsCache& ml_cache
) {
    GameState gs = base;
    gs.apply_play(first_move);
    float bid_norm = 1.0f / std::max(1.0f, 2.0f * static_cast<float>(base.bid));
    if (gs.done()) {
        int sc = gs.team_score(focus_seat);
        return u_win_w * (sc > 0 ? 1.0f : 0.0f) + u_net_w * std::max(-6.0f, std::min(6.0f, sc * bid_norm));
    }
    PublicState cur_ps;
    step_public_state(root_ps, gs, first_move, cur_ps);

    std::vector<Move> leg;
    leg.reserve(64);
    for (int skip = 0; skip < 2 && !gs.done(); ++skip) {
        gen_legal(gs.hands[gs.turn], gs.target.kind != MK_PASS ? &gs.target : nullptr, leg);
        if (leg.size() > 1) break;
        Move forced = leg[0];
        gs.apply_play(forced);
        if (gs.done()) {
            int sc = gs.team_score(focus_seat);
            return u_win_w * (sc > 0 ? 1.0f : 0.0f) + u_net_w * std::max(-6.0f, std::min(6.0f, sc * bid_norm));
        }
        PublicState nxt_ps;
        step_public_state(cur_ps, gs, forced, nxt_ps);
        cur_ps = nxt_ps;
    }
    if (leg.size() <= 1) {
        gen_legal(gs.hands[gs.turn], gs.target.kind != MK_PASS ? &gs.target : nullptr, leg);
    }
    int my_len = cur_ps.counts[0];
    // Immediate 1-move finish check for replying player
    for (const Move& rm : leg) {
        if (rm.len == my_len) {
            GameState end_gs = gs;
            end_gs.apply_play(rm);
            int sc = end_gs.team_score(focus_seat);
            return u_win_w * (sc > 0 ? 1.0f : 0.0f) + u_net_w * std::max(-6.0f, std::min(6.0f, sc * bid_norm));
        }
    }
    int bl = (my_len <= 9) ? ml_cache.eval(cur_ps.my_hand) : approx_leads(cur_ps.my_hand);
    std::vector<ActionOut> aout;
    weights.eval_play(cur_ps, bl, leg, ml_cache, aout);
    int best_k = 0;
    for (size_t k = 1; k < aout.size(); ++k) {
        if (aout[k].policy_logit > aout[best_k].policy_logit) best_k = static_cast<int>(k);
    }
    float w_reply = 0.5f * (aout[best_k].win_prob + aout[best_k].dist_win_prob);
    float n_reply = 0.5f * (aout[best_k].net_val + aout[best_k].dist_net_val);
    bool same_team = ((gs.turn == gs.landlord) == (focus_seat == gs.landlord));
    float w_us = same_team ? w_reply : (1.0f - w_reply);
    float n_us = same_team ? n_reply : -n_reply;
    return u_win_w * w_us + u_net_w * std::max(-6.0f, std::min(6.0f, n_us));
}

// Fast rollout to terminal from concrete GameState after playing candidate move `m`!
// Maintains incremental PublicState-equivalent card tracking for RollNetV9 (~6.8 us/step!).
inline int rollout_after_move(
    const V9Weights& weights,
    const PublicState& root_ps,
    const GameState& base,
    const Move& first_move,
    int focus_seat,
    int max_plies,
    MinLeadsCache& ml_cache,
    DoubleDummySolver& dd_solver
) {
    GameState gs = base;
    gs.apply_play(first_move);
    if (gs.done()) return gs.team_score(focus_seat);

    // Track per-seat played cards incrementally (starts from root_ps played + first_move!)
    Hand played_abs[3];
    Hand rem_bot = root_ps.rem_bottom;
    for (int j = 0; j < 3; ++j) played_abs[(root_ps.seat + j) % 3] = root_ps.played[j];
    if (first_move.kind != MK_PASS) {
        int s = base.turn;
        for (int r = 0; r < NUM_RANKS; ++r) {
            played_abs[s].c[r] += first_move.c[r];
            if (s == base.landlord && rem_bot.c[r] > 0) {
                rem_bot.c[r] = (rem_bot.c[r] > first_move.c[r]) ? (rem_bot.c[r] - first_move.c[r]) : 0;
            }
        }
    }

    std::vector<Move> legal;
    legal.reserve(128);

    for (int ply = 0; ply < max_plies && !gs.done(); ++ply) {
        int tot = gs.counts[0] + gs.counts[1] + gs.counts[2];
        // If rollout enters crisp endgame (<= 14 total cards), solve EXACTLY with fast zero-malloc AB!
        if (tot <= 14) {
            dd_solver.next_search(1200);
            int ll_sc = dd_solver.alphabeta(gs, -100000, 100000);
            if (!dd_solver.aborted) {
                return (focus_seat == gs.landlord) ? ll_sc : -ll_sc;
            }
        }

        int s = gs.turn;
        bool has_tgt = (gs.target.kind != MK_PASS);
        gen_legal(gs.hands[s], has_tgt ? &gs.target : nullptr, legal);
        int pick = 0;
        if (legal.size() > 1) {
            // Instant 1-move finish check
            int my_len = gs.counts[s];
            int fin_i = -1;
            for (size_t k = 0; k < legal.size(); ++k) {
                if (legal[k].len == my_len) { fin_i = static_cast<int>(k); break; }
            }
            if (fin_i >= 0) {
                pick = fin_i;
            } else {
                // Build lightweight PublicState for seat s (only fields used by RollNetV9!)
                PublicState ps;
                ps.seat = s;
                ps.landlord = gs.landlord;
                ps.role = (s - gs.landlord + 3) % 3;
                ps.bid = gs.bid;
                ps.first_bidder = gs.first_bidder;
                ps.my_hand = gs.hands[s];
                ps.bottom = gs.bottom;
                ps.rem_bottom = rem_bot;
                ps.target = gs.target;
                ps.leader_rel = (gs.leader >= 0) ? ((gs.leader - s + 3) % 3) : -1;
                ps.passes_since_leader = (gs.target.kind == MK_PASS) ? 2 : (ps.leader_rel == 2 ? 0 : 1);
                ps.bombs_total = gs.bombs;
                ps.total_plays = root_ps.total_plays + 1 + ply;
                for (int j = 0; j < 3; ++j) {
                    int abs_j = (s + j) % 3;
                    ps.counts[j] = gs.counts[abs_j];
                    ps.played[j] = played_abs[abs_j];
                    ps.play_turns_rel[j] = gs.play_turns[abs_j];
                    ps.bid_rel[j] = gs.bid_hist[abs_j];
                }
                for (int r = 0; r < NUM_RANKS; ++r) {
                    int used = ps.my_hand.c[r] + played_abs[0].c[r] + played_abs[1].c[r] + played_abs[2].c[r];
                    ps.unseen.c[r] = static_cast<uint8_t>(DECK_MAX[r] - used);
                }
                int bl = (my_len <= 8) ? ml_cache.eval(gs.hands[s]) : approx_leads(gs.hands[s]);
                pick = weights.pick_rollout(ps, bl, legal, ml_cache);
            }
        }
        const Move& mv = legal[pick];
        if (mv.kind != MK_PASS) {
            for (int r = 0; r < NUM_RANKS; ++r) {
                played_abs[s].c[r] += mv.c[r];
                if (s == gs.landlord && rem_bot.c[r] > 0) {
                    rem_bot.c[r] = (rem_bot.c[r] > mv.c[r]) ? (rem_bot.c[r] - mv.c[r]) : 0;
                }
            }
        }
        gs.apply_play(mv);
    }

    if (gs.done()) return gs.team_score(focus_seat);
    // Rare fallback if ply limit hit: evaluate card count advantage
    int ll_rem = gs.counts[gs.landlord];
    int f_min = std::min(gs.counts[(gs.landlord + 1) % 3], gs.counts[(gs.landlord + 2) % 3]);
    int sign = (ll_rem <= f_min) ? 1 : -1;
    int sc = sign * 2 * gs.bid;
    return (focus_seat == gs.landlord) ? sc : -sc;
}

struct DecisionDetail {
    int choice = 0;
    int used_search = 0;    // 0=none, 1=midgame_crn, 2=endgame_dd, 3=tactical, 4=proof
    int proof_complete = 0;
    int proof_nodes = 0;
    int worlds_used = 0;
    std::vector<float> final_scores;
    std::vector<float> win_probs;
    std::vector<float> net_vals;
    std::vector<int8_t> proof_vals;
};

// Complete V9 Decision Function for Play Phase (supports both Fast and Standard profiles!)
inline DecisionDetail decide_play_v9(
    const V9Weights& weights,
    const PublicState& ps,
    const std::vector<Move>& legal,
    const SearchConfig& cfg,
    bool use_search,
    bool objective_net,
    MinLeadsCache& ml_cache,
    PublicProofSolver& proof_solver,
    DoubleDummySolver& dd_solver
) {
    DecisionDetail det;
    int K = static_cast<int>(legal.size());
    det.final_scores.assign(K, 0.0f);
    det.win_probs.assign(K, 0.5f);
    det.net_vals.assign(K, 0.0f);
    if (K <= 1) {
        det.choice = 0;
        return det;
    }

    // 1. Tactical immediate finish / locked multiplier check
    bool is_locked_mult = false;
    int tac = check_tactical_finish(ps, legal, objective_net, is_locked_mult);

    // 2. Neural evaluation (PlayNetV9) for ALL legal moves
    int my_len = ps.counts[0];
    int base_leads = (my_len <= 9) ? ml_cache.eval(ps.my_hand) : approx_leads(ps.my_hand);
    std::vector<ActionOut> aout;
    weights.eval_play(ps, base_leads, legal, ml_cache, aout);

    for (int k = 0; k < K; ++k) {
        float w = 0.5f * (aout[k].win_prob + aout[k].dist_win_prob);
        float n = 0.5f * (aout[k].net_val + aout[k].dist_net_val);
        det.win_probs[k] = w;
        det.net_vals[k] = n;
        det.final_scores[k] = aout[k].policy_logit
                            + cfg.prior_win_w * (w - 0.5f)
                            + cfg.prior_net_w * (n * 0.25f);
    }

    if (tac >= 0) {
        det.final_scores[tac] += 2000.0f;
        det.choice = tac;
        det.used_search = 3;
        return det;
    }

    // 3. Public Forced-Win Proof (<= 14 total cards)
    int tot_cards = ps.counts[0] + ps.counts[1] + ps.counts[2];
    PublicProofResult pr;
    if (tot_cards <= 14) {
        pr = proof_solver.solve(ps, legal, tot_cards <= 8 ? 0 : cfg.proof_budget);
        if (pr.ran) {
            det.proof_complete = pr.complete ? 1 : 0;
            det.proof_nodes = pr.nodes;
            det.proof_vals = pr.values;
            if (!pr.winners.empty()) {
                for (int w : pr.winners) det.final_scores[w] += 1000.0f;
                int best_w = pr.winners[0];
                for (int w : pr.winners) {
                    if (det.final_scores[w] > det.final_scores[best_w]) best_w = w;
                }
                // If only 1 forced winner (or fast mode), return immediately!
                if (pr.winners.size() == 1 || !use_search) {
                    det.choice = best_w;
                    det.used_search = 4;
                    return det;
                }
            }
        }
    }

    // Determine neural prior #1
    int ref = 0;
    for (int k = 1; k < K; ++k) {
        if (det.final_scores[k] > det.final_scores[ref]) ref = k;
    }
    if (!use_search) {
        det.choice = ref;
        return det;
    }

    // 4. Adaptive Surgical Search Gate (Standard Profile)
    // Compute softmax probability of neural prior
    std::vector<float> probs(K);
    for (int k = 0; k < K; ++k) probs[k] = aout[k].policy_logit;
    softmax_inplace(probs.data(), K);

    bool is_endgame = (tot_cards <= cfg.endgame_cards);
    bool has_trump_cand = false;
    for (int k = 0; k < K; ++k) {
        if (legal[k].is_trump() && (aout[ref].policy_logit - aout[k].policy_logit <= 3.5f)) {
            has_trump_cand = true;
            break;
        }
    }
    bool skip = (!is_endgame && !has_trump_cand && probs[ref] >= cfg.skip_prob);
    if (skip) {
        det.choice = ref;
        return det;
    }

    // Build candidate list (up to max_cands, restricted to proof winners if any!)
    std::vector<int> pool;
    if (pr.ran && !pr.winners.empty()) {
        pool = pr.winners;
    } else {
        pool.resize(K);
        for (int k = 0; k < K; ++k) pool[k] = k;
    }
    std::sort(pool.begin(), pool.end(), [&](int a, int b) {
        return det.final_scores[a] > det.final_scores[b];
    });
    std::vector<int> cands;
    cands.push_back(pool[0]);
    float top_logit = aout[pool[0]].policy_logit;
    float gap_lim = is_endgame ? (cfg.cand_gap + 1.0f) : cfg.cand_gap;
    for (size_t i = 1; i < pool.size() && static_cast<int>(cands.size()) < cfg.max_cands; ++i) {
        int k = pool[i];
        if (top_logit - aout[k].policy_logit <= gap_lim) {
            cands.push_back(k);
        }
    }
    // Ensure best trump candidate is considered when close or enemy urgent
    if (static_cast<int>(cands.size()) < cfg.max_cands) {
        int enemy_min = 20;
        for (int j = 1; j <= 2; ++j) if (!ps.rel_allies(0, j)) enemy_min = std::min(enemy_min, ps.counts[j]);
        for (int k : pool) {
            if (legal[k].is_trump() && (enemy_min <= 4 || top_logit - aout[k].policy_logit <= 3.5f)) {
                if (std::find(cands.begin(), cands.end(), k) == cands.end()) {
                    cands.push_back(k);
                    break;
                }
            }
        }
    }

    if (cands.size() <= 1) {
        det.choice = cands[0];
        return det;
    }

    // 5. Sample Bayesian Shared Worlds (CRN)
    int W = is_endgame ? cfg.endgame_worlds : (tot_cards <= 32 ? cfg.midgame_worlds : cfg.early_worlds);
    if (W <= 0) {
        det.choice = cands[0];
        return det;
    }
    SplitMix64 rng(hash_public_state(ps));
    std::vector<SampledWorld> worlds;
    sample_worlds(ps, W, rng, worlds);
    det.worlds_used = W;

    int M = static_cast<int>(cands.size());
    std::vector<std::vector<float>> u_val(M, std::vector<float>(W, 0.0f));
    float bid_norm = 1.0f / std::max(1.0f, 2.0f * static_cast<float>(ps.bid));

    float u_win_w = is_endgame ? cfg.end_win_w : cfg.crn_win_w;
    float u_net_w = is_endgame ? cfg.end_net_w : cfg.crn_net_w;
    if (objective_net) {
        u_win_w *= 0.4f;
        u_net_w *= 1.6f;
    }

    int dd_solved = 0;
    bool use_ply1 = (!is_endgame && cfg.mid_ply1_worlds > 0 && cfg.mid_ply1_w > 0.0f);
    int ply1_cap = std::min(W, cfg.mid_ply1_worlds);
    // Independent worlds write disjoint cells. Keep sampling and the
    // floating-point reduction serial, in the original world order.
    std::atomic<int> next_world{0};
    auto evaluate = [&](MinLeadsCache& ml_cache, DoubleDummySolver& dd_solver) {
        int solved = 0;
        for (;;) {
            const int w = next_world.fetch_add(1, std::memory_order_relaxed);
            if (w >= W) return solved;
            for (int c = 0; c < M; ++c) {
                const Move& mv = legal[cands[c]];
                int t_score = 0;
                bool exact_ok = false;
                if (is_endgame) {
                    exact_ok = dd_solver.solve_after_move(worlds[w].gs, mv, ps.seat, cfg.dd_node_budget, t_score);
                    if (exact_ok) solved++;
                }
                if (!exact_ok) {
                    t_score = rollout_after_move(
                        weights, ps, worlds[w].gs, mv, ps.seat, cfg.max_rollout_plies, ml_cache, dd_solver
                    );
                }
                float win_i = (t_score > 0) ? 1.0f : 0.0f;
                float net_i = std::max(-6.0f, std::min(6.0f, t_score * bid_norm));
                float val = u_win_w * win_i + u_net_w * net_i;
                if (use_ply1 && w < ply1_cap) {
                    float p1 = eval_ply1_playnet(weights, ps, worlds[w].gs, mv, ps.seat, u_win_w, u_net_w, ml_cache);
                    val = (1.0f - cfg.mid_ply1_w) * val + cfg.mid_ply1_w * p1;
                }
                u_val[c][w] = val;
            }
        }
    };
    if (is_endgame && W > 1) {
        // Allow deferred execution on hosts that cannot start another thread.
        auto helper = std::async(std::launch::async | std::launch::deferred, [&] {
            thread_local MinLeadsCache local_cache;
            thread_local DoubleDummySolver local_solver;
            return evaluate(local_cache, local_solver);
        });
        dd_solved = evaluate(ml_cache, dd_solver);
        dd_solved += helper.get();
    } else {
        dd_solved = evaluate(ml_cache, dd_solver);
    }

    // 6. Variance-Safe Paired CRN Fusion vs Reference #1 (cands[0])
    float pw = is_endgame ? cfg.end_prior_w : cfg.crn_prior_w;
    float sep = is_endgame ? cfg.end_se_penalty : cfg.se_penalty;
    float swb = is_endgame ? (cfg.switch_bias * 0.5f) : cfg.switch_bias;

    int best_c = 0;
    float best_adv = 0.0f;
    float ref_score = det.final_scores[cands[0]];

    for (int c = 1; c < M; ++c) {
        float mean_d = 0.0f;
        float w2_sum = 0.0f;
        for (int w = 0; w < W; ++w) {
            float d = u_val[c][w] - u_val[0][w];
            mean_d += worlds[w].weight * d;
            w2_sum += worlds[w].weight * worlds[w].weight;
        }
        float var_d = 0.0f;
        for (int w = 0; w < W; ++w) {
            float diff = (u_val[c][w] - u_val[0][w]) - mean_d;
            var_d += worlds[w].weight * diff * diff;
        }
        float ess = 1.0f / std::max(w2_sum, 1e-6f);
        float se_d = std::sqrt(var_d / std::max(1.0f, ess - 1.0f));
        float prior_diff = det.final_scores[cands[c]] - ref_score;
        float fused = pw * prior_diff + (mean_d - sep * se_d) - swb;
        det.final_scores[cands[c]] = ref_score + fused;
        if (fused > best_adv) {
            best_adv = fused;
            best_c = c;
        }
    }

    det.choice = cands[best_c];
    det.used_search = (is_endgame && dd_solved > 0) ? 2 : 1;
    return det;
}

// Complete V9 Decision Function for Bidding Phase
inline int decide_bid_v9(
    const V9Weights& weights,
    const Hand& hand,
    int bid_pos,
    const int8_t* prior_bids,
    int cur_high_bid,
    const SearchConfig& cfg,
    float* out_scores = nullptr
) {
    BidOut bo = weights.eval_bid(hand, bid_pos, prior_bids, cur_high_bid);
    // Legal bid actions in rules.py order: [0, cur_high_bid+1, ..., 3]
    int legal_bids[4];
    int n_leg = 0;
    legal_bids[n_leg++] = 0;
    for (int b = cur_high_bid + 1; b <= 3; ++b) legal_bids[n_leg++] = b;

    int best_i = 0;
    float best_sc = -1e30f;
    for (int i = 0; i < n_leg; ++i) {
        int b = legal_bids[i];
        float sc = bo.policy_logits[b] + cfg.bid_qnet_w * bo.q_net[b] + cfg.bid_qwin_w * (bo.q_win[b] - 0.5f);
        if (out_scores) out_scores[i] = sc;
        if (sc > best_sc) {
            best_sc = sc;
            best_i = i;
        }
    }
    return best_i;
}

}  // namespace ddz
