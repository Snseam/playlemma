// Independent verification harness for ddz_endgame.hpp (PublicProofSolver & DoubleDummySolver)
// and ddz_search.hpp (sample_worlds invariants).
#include "../../../engines/doudizhu/ddz_search.hpp"

extern "C" {

int test_public_proof(
    int act_seat, const uint8_t* hand15, const int* abs_counts3, int landlord,
    const uint8_t* bottom15, int bid, int hist_len, const int* hist_seats,
    const uint8_t* hist_kinds, const int8_t* hist_ranks, const uint8_t* hist_lens,
    const uint8_t* hist_runs, const uint8_t* hist_cards15,
    int budget, int8_t* out_vals
) {
    ddz::Hand h, b;
    std::memcpy(h.c, hand15, 15);
    std::memcpy(b.c, bottom15, 15);
    std::vector<ddz::Move> hm(hist_len);
    for (int i = 0; i < hist_len; ++i) {
        hm[i].kind = hist_kinds[i];
        hm[i].rank = hist_ranks[i];
        hm[i].len = hist_lens[i];
        hm[i].run = hist_runs[i];
        std::memcpy(hm[i].c, hist_cards15 + 15 * i, 15);
    }
    ddz::PublicState ps;
    ps.build(act_seat, h, abs_counts3, landlord, b, bid, hist_len, hist_seats, hm.data());
    std::vector<ddz::Move> legal;
    ddz::gen_legal(h, ps.target.kind != ddz::MK_PASS ? &ps.target : nullptr, legal);
    ddz::PublicProofSolver solver;
    auto res = solver.solve(ps, legal, budget);
    if (!res.ran) return 0;
    for (size_t i = 0; i < res.values.size(); ++i) out_vals[i] = res.values[i];
    return static_cast<int>(res.values.size());
}

int test_dd_solve(
    const uint8_t* hands3x15, int turn, int landlord, int bid,
    int has_tgt, uint8_t t_kind, int8_t t_rank, uint8_t t_len, const uint8_t* t_c15,
    int leader, int bombs, const uint8_t* play_turns3, int budget, int* out_ok
) {
    ddz::GameState gs;
    for (int s = 0; s < 3; ++s) {
        std::memcpy(gs.hands[s].c, hands3x15 + 15 * s, 15);
        gs.counts[s] = static_cast<uint8_t>(gs.hands[s].total());
        gs.play_turns[s] = play_turns3[s];
    }
    gs.turn = static_cast<int8_t>(turn);
    gs.landlord = static_cast<int8_t>(landlord);
    gs.bid = static_cast<int8_t>(bid);
    gs.bidder = static_cast<int8_t>(landlord);
    gs.leader = static_cast<int8_t>(leader);
    gs.bombs = static_cast<uint8_t>(bombs);
    if (has_tgt) {
        gs.target.kind = t_kind;
        gs.target.rank = t_rank;
        gs.target.len = t_len;
        std::memcpy(gs.target.c, t_c15, 15);
    }
    ddz::DoubleDummySolver dd;
    dd.next_search(budget);
    int sc = dd.alphabeta(gs, -100000, 100000);
    *out_ok = dd.aborted ? 0 : 1;
    return sc;
}

}
