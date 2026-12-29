// Production C++17 shared library entry point for PlayLemma DDZ54 V9.
// Zero external dependencies beyond standard C++17. Deterministic & public-only.
#include "ddz_search.hpp"
#include <mutex>

namespace {

using namespace ddz;

static V9Weights g_weights;
static SearchConfig g_cfg;
static std::mutex g_load_mu;

inline void decode_history(
    int hist_len,
    const uint8_t* hist_kinds,
    const int8_t* hist_ranks,
    const uint8_t* hist_lens,
    const uint8_t* hist_runs,
    const uint8_t* hist_cards15,
    std::vector<Move>& out
) {
    out.resize(hist_len);
    for (int i = 0; i < hist_len; ++i) {
        out[i].kind = hist_kinds[i];
        out[i].rank = hist_ranks[i];
        out[i].len = hist_lens[i];
        out[i].run = hist_runs[i];
        std::memcpy(out[i].c, hist_cards15 + 15 * i, 15);
    }
}

}  // namespace

extern "C" {

int ddz_v9_load(const char* weight_path) {
    std::lock_guard<std::mutex> lk(g_load_mu);
    return g_weights.load_file(weight_path) ? 1 : 0;
}

int ddz_v9_is_loaded() {
    return g_weights.loaded ? 1 : 0;
}

void ddz_v9_set_config(const SearchConfig* cfg) {
    if (cfg) g_cfg = *cfg;
}

void ddz_v9_get_config(SearchConfig* cfg) {
    if (cfg) *cfg = g_cfg;
}

// Bidding decision: returns chosen index in rules.py legal bid actions [0, bid+1..3].
// Optionally writes per-legal-action score into out_scores (size <= 4) if non-null.
int ddz_v9_choose_bid(
    const uint8_t* hand15,
    int bid_pos,
    const int8_t* prior2,
    int cur_high_bid,
    float* out_scores
) {
    if (!g_weights.loaded) return -1;
    Hand h;
    std::memcpy(h.c, hand15, 15);
    return decide_bid_v9(g_weights, h, bid_pos, prior2, cur_high_bid, g_cfg, out_scores);
}

// Play decision for both Fast (use_search=0) and Standard (use_search=1).
// Returns chosen index in rules.py legal action list, or -1 on error.
// Optionally populates out_scores[K], out_wins[K], out_nets[K], out_proof_vals[K],
// and out_meta[4] = {used_search, proof_complete, proof_nodes, worlds_used}.
int ddz_v9_choose_play(
    int act_seat,
    const uint8_t* hand15,
    const int* abs_counts3,
    int landlord,
    const uint8_t* bottom15,
    int bid,
    int hist_len,
    const int* hist_seats,
    const uint8_t* hist_kinds,
    const int8_t* hist_ranks,
    const uint8_t* hist_lens,
    const uint8_t* hist_runs,
    const uint8_t* hist_cards15,
    int use_search,
    int objective_net,
    int expected_k,
    float* out_scores,
    float* out_wins,
    float* out_nets,
    int8_t* out_proof_vals,
    int* out_meta
) {
    if (!g_weights.loaded) return -1;
    thread_local MinLeadsCache ml_cache;
    thread_local PublicProofSolver proof_solver;
    thread_local DoubleDummySolver dd_solver;

    Hand h, b;
    std::memcpy(h.c, hand15, 15);
    std::memcpy(b.c, bottom15, 15);

    std::vector<Move> hmoves;
    decode_history(hist_len, hist_kinds, hist_ranks, hist_lens, hist_runs, hist_cards15, hmoves);

    PublicState ps;
    ps.build(act_seat, h, abs_counts3, landlord, b, bid, hist_len, hist_seats, hmoves.data());

    std::vector<Move> legal;
    legal.reserve(128);
    gen_legal(h, ps.target.kind != MK_PASS ? &ps.target : nullptr, legal);
    int K = static_cast<int>(legal.size());
    if (expected_k > 0 && K != expected_k) return -2;

    DecisionDetail det = decide_play_v9(
        g_weights, ps, legal, g_cfg, use_search != 0, objective_net != 0,
        ml_cache, proof_solver, dd_solver
    );

    if (out_scores) std::memcpy(out_scores, det.final_scores.data(), K * sizeof(float));
    if (out_wins) std::memcpy(out_wins, det.win_probs.data(), K * sizeof(float));
    if (out_nets) std::memcpy(out_nets, det.net_vals.data(), K * sizeof(float));
    if (out_proof_vals) {
        if (static_cast<int>(det.proof_vals.size()) == K) {
            std::memcpy(out_proof_vals, det.proof_vals.data(), K);
        } else {
            std::memset(out_proof_vals, -1, K);
        }
    }
    if (out_meta) {
        out_meta[0] = det.used_search;
        out_meta[1] = det.proof_complete;
        out_meta[2] = det.proof_nodes;
        out_meta[3] = det.worlds_used;
    }
    return det.choice;
}

// Fast C++ self-play / paired-match evaluator (V9-Standard vs V9-Fast, or counterfactual bidding rollouts!).
// Plays a single game with per-seat search flags seat_search[3] (0=fast, 1=standard, 2=rollnet).
// Returns landlord score (0 on all-pass draw) and writes out_landlord, out_bid, out_steps.
int ddz_v9_sim_game(
    const uint8_t* hands3x15,
    const uint8_t* bottom15,
    int first_bidder,
    const int* seat_search,
    const SearchConfig* cfg_a,
    const SearchConfig* cfg_b,
    const int* seat_use_b,
    int force_fixed_ll, // -1 for full auction, 0..2 to force fixed 1-bid landlord
    int* out_landlord,
    int* out_bid,
    int* out_steps
) {
    if (!g_weights.loaded) return 0;
    thread_local MinLeadsCache ml_cache;
    thread_local PublicProofSolver proof_solver;
    thread_local DoubleDummySolver dd_solver;

    GameState gs;
    for (int s = 0; s < 3; ++s) {
        std::memcpy(gs.hands[s].c, hands3x15 + 15 * s, 15);
        gs.counts[s] = 17;
    }
    std::memcpy(gs.bottom.c, bottom15, 15);
    gs.turn = static_cast<int8_t>(first_bidder);
    gs.first_bidder = static_cast<uint8_t>(first_bidder);

    std::vector<int> h_seats;
    std::vector<Move> h_moves;
    h_seats.reserve(128);
    h_moves.reserve(128);
    std::vector<Move> legal;
    legal.reserve(128);

    while (!gs.done()) {
        int s = gs.turn;
        const SearchConfig& scfg = (seat_use_b && seat_use_b[s] && cfg_b) ? *cfg_b : (cfg_a ? *cfg_a : g_cfg);

        if (gs.in_auction()) {
            int chosen_bid = 0;
            if (force_fixed_ll >= 0) {
                chosen_bid = (s == force_fixed_ll) ? 1 : 0;
            } else {
                int8_t prior[2] = {-1, -1};
                int bp = 0;
                for (size_t i = 0; i < h_moves.size() && bp < 2; ++i) {
                    if (h_moves[i].kind == MK_BID) prior[bp++] = h_moves[i].rank;
                }
                int idx = decide_bid_v9(g_weights, gs.hands[s], bp, prior, gs.bid, scfg);
                chosen_bid = (idx == 0) ? 0 : (gs.bid + idx);
            }
            h_seats.push_back(s);
            h_moves.push_back(make_bid(chosen_bid));
            gs.apply_bid(chosen_bid);
        } else {
            bool has_tgt = (gs.target.kind != MK_PASS);
            gen_legal(gs.hands[s], has_tgt ? &gs.target : nullptr, legal);
            int pick = 0;
            if (legal.size() > 1) {
                int abs_c[3] = {gs.counts[0], gs.counts[1], gs.counts[2]};
                PublicState ps;
                ps.build(s, gs.hands[s], abs_c, gs.landlord, gs.bottom, gs.bid,
                         static_cast<int>(h_moves.size()), h_seats.data(), h_moves.data());
                int mode = seat_search[s];
                if (mode == 2) {
                    int bl = (ps.counts[0] <= 8) ? ml_cache.eval(gs.hands[s]) : approx_leads(gs.hands[s]);
                    pick = g_weights.pick_rollout(ps, bl, legal, ml_cache);
                } else {
                    auto det = decide_play_v9(
                        g_weights, ps, legal, scfg, mode == 1, false,
                        ml_cache, proof_solver, dd_solver
                    );
                    pick = det.choice;
                }
            }
            h_seats.push_back(s);
            h_moves.push_back(legal[pick]);
            gs.apply_play(legal[pick]);
        }
    }

    if (out_landlord) *out_landlord = gs.landlord;
    if (out_bid) *out_bid = gs.bid;
    if (out_steps) *out_steps = static_cast<int>(h_moves.size());
    return gs.landlord_score();
}

}
