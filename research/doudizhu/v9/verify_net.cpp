// Verify bit-for-bit parity between C++17 ddz_net.hpp and PyTorch models.py, and benchmark latency!
#include "../../../engines/doudizhu/ddz_net.hpp"
#include <chrono>

static ddz::V9Weights g_weights;

extern "C" {

int v9_load_weights(const char* path) {
    return g_weights.load_file(path) ? 1 : 0;
}

int v9_eval_play_state(
    int act_seat, const uint8_t* hand15, const int* abs_counts3, int landlord,
    const uint8_t* bottom15, int bid, int hist_len, const int* hist_seats,
    const uint8_t* hist_kinds, const int8_t* hist_ranks, const uint8_t* hist_lens,
    const uint8_t* hist_runs, const uint8_t* hist_cards15,
    float* out_policy, float* out_win, float* out_net, float* out_dwin, float* out_dnet,
    double* out_us
) {
    thread_local ddz::MinLeadsCache ml_cache;
    ddz::Hand h, b;
    std::memcpy(h.c, hand15, 15);
    std::memcpy(b.c, bottom15, 15);
    std::vector<ddz::Move> hmoves(hist_len);
    for (int i = 0; i < hist_len; ++i) {
        hmoves[i].kind = hist_kinds[i];
        hmoves[i].rank = hist_ranks[i];
        hmoves[i].len = hist_lens[i];
        hmoves[i].run = hist_runs[i];
        std::memcpy(hmoves[i].c, hist_cards15 + 15 * i, 15);
    }
    ddz::PublicState ps;
    ps.build(act_seat, h, abs_counts3, landlord, b, bid, hist_len, hist_seats, hmoves.data());

    std::vector<ddz::Move> legal;
    legal.reserve(128);
    ddz::gen_legal(h, ps.target.kind != ddz::MK_PASS ? &ps.target : nullptr, legal);
    int my_len = ps.counts[0];
    int base_leads = (my_len <= 9) ? ml_cache.eval(h) : ddz::approx_leads(h);

    std::vector<ddz::ActionOut> outs;
    auto t0 = std::chrono::high_resolution_clock::now();
    g_weights.eval_play(ps, base_leads, legal, ml_cache, outs);
    auto t1 = std::chrono::high_resolution_clock::now();
    *out_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    int K = static_cast<int>(outs.size());
    for (int k = 0; k < K; ++k) {
        out_policy[k] = outs[k].policy_logit;
        out_win[k] = outs[k].win_prob;
        out_net[k] = outs[k].net_val;
        out_dwin[k] = outs[k].dist_win_prob;
        out_dnet[k] = outs[k].dist_net_val;
    }
    return K;
}

void v9_eval_bid_state(
    const uint8_t* hand15, int bid_pos, const int8_t* prior2, int cur_high,
    float* out_pol4, float* out_qnet4, float* out_qwin4, double* out_us
) {
    ddz::Hand h;
    std::memcpy(h.c, hand15, 15);
    auto t0 = std::chrono::high_resolution_clock::now();
    ddz::BidOut bo = g_weights.eval_bid(h, bid_pos, prior2, cur_high);
    auto t1 = std::chrono::high_resolution_clock::now();
    *out_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    std::memcpy(out_pol4, bo.policy_logits, 16);
    std::memcpy(out_qnet4, bo.q_net, 16);
    std::memcpy(out_qwin4, bo.q_win, 16);
}

int v9_pick_rollout(
    int act_seat, const uint8_t* hand15, const int* abs_counts3, int landlord,
    const uint8_t* bottom15, int bid, int hist_len, const int* hist_seats,
    const uint8_t* hist_kinds, const int8_t* hist_ranks, const uint8_t* hist_lens,
    const uint8_t* hist_runs, const uint8_t* hist_cards15, double* out_us
) {
    thread_local ddz::MinLeadsCache ml_cache;
    ddz::Hand h, b;
    std::memcpy(h.c, hand15, 15);
    std::memcpy(b.c, bottom15, 15);
    std::vector<ddz::Move> hmoves(hist_len);
    for (int i = 0; i < hist_len; ++i) {
        hmoves[i].kind = hist_kinds[i];
        hmoves[i].rank = hist_ranks[i];
        hmoves[i].len = hist_lens[i];
        hmoves[i].run = hist_runs[i];
        std::memcpy(hmoves[i].c, hist_cards15 + 15 * i, 15);
    }
    ddz::PublicState ps;
    ps.build(act_seat, h, abs_counts3, landlord, b, bid, hist_len, hist_seats, hmoves.data());
    std::vector<ddz::Move> legal;
    legal.reserve(128);
    ddz::gen_legal(h, ps.target.kind != ddz::MK_PASS ? &ps.target : nullptr, legal);
    int base_leads = (ps.counts[0] <= 9) ? ml_cache.eval(h) : ddz::approx_leads(h);
    auto t0 = std::chrono::high_resolution_clock::now();
    int pick = g_weights.pick_rollout(ps, base_leads, legal, ml_cache);
    auto t1 = std::chrono::high_resolution_clock::now();
    *out_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return pick;
}

}
