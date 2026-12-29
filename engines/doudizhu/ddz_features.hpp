// First-party C++17 public-observation tracker and feature extractor for DDZ54-call-v1 V9.
// Strictly public-information only: never reads hidden hands or hidden bottom cards.
#pragma once

#include "ddz_core.hpp"
#include <cmath>

namespace ddz {

constexpr int RANK_FEAT_DIM = 40;
constexpr int GLOB_FEAT_DIM = 64;
constexpr int HIST_LEN = 16;
constexpr int HIST_FEAT_DIM = 40;
constexpr int ACT_FEAT_DIM = 56;

constexpr int BID_RANK_DIM = 24;
constexpr int BID_GLOB_DIM = 48;

struct RecentPlay {
    uint8_t valid = 0;
    uint8_t rel_seat = 0;   // 0=self, 1=next, 2=prev
    uint8_t is_lead = 0;
    Move move = make_pass();
};

// Complete public state from the acting seat's perspective.
struct PublicState {
    int seat = 0;
    int landlord = -1;       // -1 in auction
    int role = 0;            // 0=landlord, 1=landlord_down, 2=landlord_up
    int bid = 0;             // 0..3
    int first_bidder = 0;    // 0..2
    int8_t bid_rel[3] = {-1, -1, -1}; // bid made by rel seat 0,1,2 (-1 if not yet)
    int bid_pos = 0;         // number of prior bids in auction (0..2)

    Hand my_hand;
    Hand unseen;
    Hand bottom;             // original 3 bottom cards (0 if in auction)
    Hand rem_bottom;         // unplayed bottom cards (lower bound on landlord's hand)
    Hand played[3];          // cards played by rel seat 0, 1, 2
    int counts[3] = {17, 17, 17}; // remaining cards by rel seat 0, 1, 2

    Move target = make_pass();
    int leader_rel = -1;     // relative seat of current trick leader, or -1 if lead
    int passes_since_leader = 2;

    int bombs_total = 0;
    int bombs_rel[3] = {0, 0, 0};
    int play_turns_rel[3] = {0, 0, 0};
    int total_plays = 0;

    // Last non-pass move played by each relative seat
    Move last_move[3];

    // Pass-constraint ledger (tracks opponent/ally voluntary passes on enemy plays)
    int max_pass_single[3] = {-1, -1, -1};
    int max_pass_pair[3] = {-1, -1, -1};
    int max_pass_triple[3] = {-1, -1, -1};
    int pass_on_enemy[3] = {0, 0, 0};
    int pass_on_ally[3] = {0, 0, 0};

    // Ring buffer of last HIST_LEN non-bid moves (oldest at index 0 after finalize)
    RecentPlay recent[HIST_LEN];
    int recent_count = 0;

    inline bool rel_allies(int r1, int r2) const {
        if (landlord < 0) return r1 == r2;
        int ll_rel = (landlord - seat + 3) % 3;
        return (r1 == ll_rel) == (r2 == ll_rel);
    }

    // Reconstruct purely from public history records: (hist_seat[i], hist_move[i]).
    void build(
        int act_seat,
        const Hand& hand,
        const int abs_counts[3],
        int ll,
        const Hand& pub_bottom,
        int cur_bid,
        int hist_len,
        const int* hist_seats,
        const Move* hist_moves
    ) {
        *this = PublicState();
        seat = act_seat;
        landlord = ll;
        bid = cur_bid;
        my_hand = hand;
        for (int j = 0; j < 3; ++j) counts[j] = abs_counts[(seat + j) % 3];

        if (ll >= 0) {
            role = (seat - ll + 3) % 3;
            bottom = pub_bottom;
            rem_bottom = pub_bottom;
        }

        // Initialize unseen = DECK - my_hand
        for (int r = 0; r < NUM_RANKS; ++r) unseen.c[r] = DECK_MAX[r] - my_hand.c[r];

        first_bidder = (hist_len > 0) ? hist_seats[0] : act_seat;
        int cur_leader_abs = -1;
        Move cur_target = make_pass();

        // Collect all non-bid plays and update ledgers
        RecentPlay ring[HIST_LEN];
        int r_head = 0;
        int r_num = 0;

        for (int i = 0; i < hist_len; ++i) {
            int s = hist_seats[i];
            int rel = (s - seat + 3) % 3;
            const Move& m = hist_moves[i];

            if (m.kind == MK_BID) {
                bid_rel[rel] = m.rank;
                bid_pos++;
                continue;
            }

            total_plays++;
            bool is_lead = (cur_target.kind == MK_PASS);
            RecentPlay rp;
            rp.valid = 1;
            rp.rel_seat = static_cast<uint8_t>(rel);
            rp.is_lead = is_lead ? 1 : 0;
            rp.move = m;
            ring[r_head] = rp;
            r_head = (r_head + 1) % HIST_LEN;
            if (r_num < HIST_LEN) r_num++;

            if (m.kind == MK_PASS) {
                if (cur_leader_abs >= 0 && ll >= 0) {
                    bool is_ally_lead = ((s == ll) == (cur_leader_abs == ll));
                    if (is_ally_lead) {
                        pass_on_ally[rel]++;
                    } else {
                        pass_on_enemy[rel]++;
                        if (cur_target.kind == MK_SINGLE && cur_target.rank > max_pass_single[rel]) {
                            max_pass_single[rel] = cur_target.rank;
                        } else if (cur_target.kind == MK_PAIR && cur_target.rank > max_pass_pair[rel]) {
                            max_pass_pair[rel] = cur_target.rank;
                        } else if ((cur_target.kind == MK_TRIPLE || cur_target.kind == MK_TRIPLE_ONE ||
                                    cur_target.kind == MK_TRIPLE_PAIR) &&
                                   cur_target.rank > max_pass_triple[rel]) {
                            max_pass_triple[rel] = cur_target.rank;
                        }
                    }
                }
                int nxt = (s + 1) % 3;
                if (nxt == cur_leader_abs) {
                    cur_target = make_pass();
                    cur_leader_abs = -1;
                }
            } else {
                for (int r = 0; r < NUM_RANKS; ++r) {
                    if (m.c[r]) {
                        played[rel].c[r] += m.c[r];
                        unseen.c[r] -= m.c[r];
                        if (s == ll && rem_bottom.c[r] > 0) {
                            rem_bottom.c[r] = (rem_bottom.c[r] > m.c[r]) ? (rem_bottom.c[r] - m.c[r]) : 0;
                        }
                    }
                }
                play_turns_rel[rel]++;
                if (m.is_trump()) {
                    bombs_total++;
                    bombs_rel[rel]++;
                }
                last_move[rel] = m;
                cur_target = m;
                cur_leader_abs = s;
            }
        }

        target = cur_target;
        leader_rel = (cur_leader_abs >= 0) ? ((cur_leader_abs - seat + 3) % 3) : -1;
        if (cur_target.kind == MK_PASS) {
            passes_since_leader = 2;
        } else {
            // If previous seat led, 0 passes since leader; if next seat led, 1 pass since leader.
            passes_since_leader = (leader_rel == 2) ? 0 : 1;
        }

        // Unroll ring buffer oldest-to-newest, right-aligned (left-padded with zeros)
        recent_count = r_num;
        int start = (r_num < HIST_LEN) ? 0 : r_head;
        int pad = HIST_LEN - r_num;
        for (int k = 0; k < r_num; ++k) {
            recent[pad + k] = ring[(start + k) % HIST_LEN];
        }
    }
};

// Compute per-rank structural membership (straight len>=5, pair-chain len>=3, plane len>=2)
inline void mark_runs(const Hand& h, uint8_t in_str[15], uint8_t in_pc[15], uint8_t in_pl[15],
                      int& max_str, int& max_pc, int& max_pl) {
    std::memset(in_str, 0, 15);
    std::memset(in_pc, 0, 15);
    std::memset(in_pl, 0, 15);
    max_str = max_pc = max_pl = 0;

    auto scan = [&](int copies, int min_len, uint8_t* dst, int& max_len) {
        int cur = 0;
        for (int r = 0; r <= 12; ++r) {
            if (r < 12 && h.c[r] >= copies) {
                cur++;
            } else {
                if (cur >= min_len) {
                    if (cur > max_len) max_len = cur;
                    for (int k = r - cur; k < r; ++k) dst[k] = 1;
                }
                cur = 0;
            }
        }
    };
    scan(1, 5, in_str, max_str);
    scan(2, 3, in_pc, max_pc);
    scan(3, 2, in_pl, max_pl);
}

// Extract PlayNet-V9 state features:
//   rank_out: [15 * RANK_FEAT_DIM]  (15 x 40)
//   glob_out: [GLOB_FEAT_DIM]       (64)
//   hist_out: [HIST_LEN * HIST_FEAT_DIM] (16 x 40)
inline void extract_play_state(
    const PublicState& ps,
    int base_leads,
    float* rank_out,
    float* glob_out,
    float* hist_out
) {
    std::memset(rank_out, 0, sizeof(float) * NUM_RANKS * RANK_FEAT_DIM);
    std::memset(glob_out, 0, sizeof(float) * GLOB_FEAT_DIM);
    std::memset(hist_out, 0, sizeof(float) * HIST_LEN * HIST_FEAT_DIM);

    uint8_t in_str[15], in_pc[15], in_pl[15];
    int max_str = 0, max_pc = 0, max_pl = 0;
    mark_runs(ps.my_hand, in_str, in_pc, in_pl, max_str, max_pc, max_pl);

    // Suffix counts on unseen pool for fast boss/dominance computation
    int higher_single[16] = {};
    int higher_pair[16] = {};
    int higher_triple[16] = {};
    int higher_bomb[16] = {};
    int max_opp_cards = std::max(ps.counts[1], ps.counts[2]);
    bool unseen_rocket = (ps.unseen.c[13] && ps.unseen.c[14] && max_opp_cards >= 2);
    int unseen_bombs = 0;

    for (int r = NUM_RANKS - 1; r >= 0; --r) {
        higher_single[r] = higher_single[r + 1] + ps.unseen.c[r];
        higher_pair[r] = higher_pair[r + 1] + (ps.unseen.c[r] >= 2 ? 1 : 0);
        higher_triple[r] = higher_triple[r + 1] + (ps.unseen.c[r] >= 3 ? 1 : 0);
        higher_bomb[r] = higher_bomb[r + 1] + ((r < 13 && ps.unseen.c[r] == 4) ? 1 : 0);
        if (r < 13 && ps.unseen.c[r] == 4 && max_opp_cards >= 4) unseen_bombs++;
    }

    int target_start = -1, target_end = -1;
    if (ps.target.kind != MK_PASS) {
        target_end = ps.target.rank;
        int run = ps.target.run > 0 ? ps.target.run : 1;
        target_start = (ps.target.kind == MK_ROCKET) ? 13 : (target_end - run + 1);
    }

    for (int r = 0; r < NUM_RANKS; ++r) {
        float* f = rank_out + r * RANK_FEAT_DIM;
        int mc = ps.my_hand.c[r];
        int uc = ps.unseen.c[r];
        float dmax = static_cast<float>(DECK_MAX[r]);

        // 0..4: my hand count one-hot (1..4) + normalized count
        if (mc >= 1 && mc <= 4) f[mc - 1] = 1.0f;
        f[4] = mc / dmax;

        // 5..9: unseen count one-hot (1..4) + normalized count
        if (uc >= 1 && uc <= 4) f[5 + uc - 1] = 1.0f;
        f[9] = uc / dmax;

        // 10..11: remaining bottom cards
        f[10] = ps.rem_bottom.c[r] > 0 ? 1.0f : 0.0f;
        f[11] = ps.rem_bottom.c[r] / 3.0f;

        // 12..14: played cards by rel 0, 1, 2
        f[12] = ps.played[0].c[r] / dmax;
        f[13] = ps.played[1].c[r] / dmax;
        f[14] = ps.played[2].c[r] / dmax;

        // 15..16: current target cards & core indicator
        f[15] = ps.target.c[r] / dmax;
        f[16] = (target_start >= 0 && r >= target_start && r <= target_end) ? 1.0f : 0.0f;

        // 17..18: last non-pass move by next & prev seats
        f[17] = ps.last_move[1].c[r] / dmax;
        f[18] = ps.last_move[2].c[r] / dmax;

        // 19..29: dominance & structural features (11)
        f[19] = (mc >= 1 && higher_single[r + 1] == 0) ? 1.0f : 0.0f;
        f[20] = (mc >= 2 && higher_pair[r + 1] == 0) ? 1.0f : 0.0f;
        f[21] = (mc >= 3 && higher_triple[r + 1] == 0) ? 1.0f : 0.0f;
        f[22] = std::min(1.0f, higher_single[r + 1] / 12.0f);
        f[23] = std::min(1.0f, higher_pair[r + 1] / 6.0f);
        f[24] = (higher_bomb[r + 1] > 0 || unseen_rocket) ? 1.0f : 0.0f;
        f[25] = ((r < 13 && uc == 4) || (r >= 13 && unseen_rocket)) ? 1.0f : 0.0f;
        f[26] = static_cast<float>(in_str[r]);
        f[27] = static_cast<float>(in_pc[r]);
        f[28] = static_cast<float>(in_pl[r]);
        f[29] = r / 14.0f;

        // 30..35: pass-constraint features (6)
        f[30] = (ps.max_pass_single[1] >= 0 && r > ps.max_pass_single[1] && uc >= 1) ? 1.0f : 0.0f;
        f[31] = (ps.max_pass_single[2] >= 0 && r > ps.max_pass_single[2] && uc >= 1) ? 1.0f : 0.0f;
        f[32] = (ps.max_pass_pair[1] >= 0 && r > ps.max_pass_pair[1] && uc >= 2) ? 1.0f : 0.0f;
        f[33] = (ps.max_pass_pair[2] >= 0 && r > ps.max_pass_pair[2] && uc >= 2) ? 1.0f : 0.0f;
        f[34] = (ps.max_pass_triple[1] >= 0 && r > ps.max_pass_triple[1] && uc >= 3) ? 1.0f : 0.0f;
        f[35] = (ps.max_pass_triple[2] >= 0 && r > ps.max_pass_triple[2] && uc >= 3) ? 1.0f : 0.0f;

        // 36..39: high/joker/unseen completeness hints (4)
        f[36] = (r >= 11) ? 1.0f : 0.0f;
        f[37] = (r >= 13) ? 1.0f : 0.0f;
        f[38] = (uc == DECK_MAX[r]) ? 1.0f : 0.0f;
        f[39] = (mc + uc == DECK_MAX[r]) ? 1.0f : 0.0f;
    }

    // Global features (64)
    int ll_rel = (ps.landlord >= 0) ? ((ps.landlord - ps.seat + 3) % 3) : 0;
    bool next_ally = ps.rel_allies(0, 1);
    bool prev_ally = ps.rel_allies(0, 2);
    bool ally_leads = (ps.leader_rel > 0) && ps.rel_allies(0, ps.leader_rel);
    bool is_lead = (ps.target.kind == MK_PASS);

    int g = 0;
    glob_out[g++] = (ps.role == 0) ? 1.0f : 0.0f;
    glob_out[g++] = (ps.role == 1) ? 1.0f : 0.0f;
    glob_out[g++] = (ps.role == 2) ? 1.0f : 0.0f;
    glob_out[g++] = next_ally ? 1.0f : 0.0f;
    glob_out[g++] = prev_ally ? 1.0f : 0.0f;
    glob_out[g++] = ally_leads ? 1.0f : 0.0f;
    glob_out[g++] = is_lead ? 1.0f : 0.0f;

    // Card counts & urgency flags (3 + 15 + 4 = 22)
    for (int j = 0; j < 3; ++j) glob_out[g++] = ps.counts[j] / 20.0f;
    for (int j = 0; j < 3; ++j) {
        int c = ps.counts[j];
        glob_out[g++] = (c == 1) ? 1.0f : 0.0f;
        glob_out[g++] = (c == 2) ? 1.0f : 0.0f;
        glob_out[g++] = (c <= 3) ? 1.0f : 0.0f;
        glob_out[g++] = (c <= 5) ? 1.0f : 0.0f;
        glob_out[g++] = (c <= 8) ? 1.0f : 0.0f;
    }
    int enemy_min = 20;
    int ally_cnt = 0;
    for (int j = 1; j <= 2; ++j) {
        if (ps.rel_allies(0, j)) ally_cnt = ps.counts[j];
        else enemy_min = std::min(enemy_min, ps.counts[j]);
    }
    glob_out[g++] = enemy_min / 20.0f;
    glob_out[g++] = (enemy_min == 1) ? 1.0f : 0.0f;
    glob_out[g++] = (enemy_min == 2) ? 1.0f : 0.0f;
    glob_out[g++] = ally_cnt / 20.0f;

    // Auction context (4 + 9 + 3 = 16)
    glob_out[g++] = ps.bid / 3.0f;
    glob_out[g++] = (ps.bid == 1) ? 1.0f : 0.0f;
    glob_out[g++] = (ps.bid == 2) ? 1.0f : 0.0f;
    glob_out[g++] = (ps.bid == 3) ? 1.0f : 0.0f;
    for (int j = 0; j < 3; ++j) {
        int b = ps.bid_rel[j];
        glob_out[g++] = (b > 0) ? (b / 3.0f) : 0.0f;
        glob_out[g++] = (b == 0) ? 1.0f : 0.0f;
        glob_out[g++] = (b >= 0) ? 1.0f : 0.0f;
    }
    int fb_rel = (ps.first_bidder - ps.seat + 3) % 3;
    glob_out[g++] = (fb_rel == 0) ? 1.0f : 0.0f;
    glob_out[g++] = (fb_rel == 1) ? 1.0f : 0.0f;
    glob_out[g++] = (fb_rel == 2) ? 1.0f : 0.0f;

    // Bombs & spring status (4 + 2 + 4 = 10)
    glob_out[g++] = std::min(1.0f, ps.bombs_total / 4.0f);
    glob_out[g++] = std::min(1.0f, ps.bombs_rel[0] / 2.0f);
    glob_out[g++] = std::min(1.0f, ps.bombs_rel[1] / 2.0f);
    glob_out[g++] = std::min(1.0f, ps.bombs_rel[2] / 2.0f);
    glob_out[g++] = std::min(1.0f, unseen_bombs / 3.0f);
    glob_out[g++] = unseen_rocket ? 1.0f : 0.0f;

    int farmers_plays = 0;
    for (int j = 0; j < 3; ++j) {
        if (j != ll_rel) farmers_plays += ps.play_turns_rel[j];
    }
    int ll_plays = ps.play_turns_rel[ll_rel];
    glob_out[g++] = (farmers_plays == 0) ? 1.0f : 0.0f;   // spring alive!
    glob_out[g++] = (ll_plays <= 1) ? 1.0f : 0.0f;        // counter-spring alive!
    glob_out[g++] = (ps.play_turns_rel[0] == 0) ? 1.0f : 0.0f;
    glob_out[g++] = (ll_plays == 1) ? 1.0f : 0.0f;

    // Target + my hand summary (5 + 4 = 9) => total 7 + 22 + 16 + 10 + 9 = 64!
    glob_out[g++] = (!is_lead) ? ((ps.target.rank + 1) / 15.0f) : 0.0f;
    glob_out[g++] = ps.target.len / 20.0f;
    glob_out[g++] = ps.target.run / 12.0f;
    glob_out[g++] = ps.target.is_trump() ? 1.0f : 0.0f;
    glob_out[g++] = ps.passes_since_leader / 2.0f;

    int my_bombs = 0;
    for (int r = 0; r < 13; ++r) if (ps.my_hand.c[r] == 4) my_bombs++;
    glob_out[g++] = std::min(1.0f, base_leads / 10.0f);
    glob_out[g++] = std::min(1.0f, ps.total_plays / 50.0f);
    glob_out[g++] = std::min(1.0f, my_bombs / 3.0f);
    glob_out[g++] = (ps.my_hand.c[13] && ps.my_hand.c[14]) ? 1.0f : 0.0f;

    // Recent play history (HIST_LEN x 40)
    for (int t = 0; t < HIST_LEN; ++t) {
        const auto& rp = ps.recent[t];
        if (!rp.valid) continue;
        float* h = hist_out + t * HIST_FEAT_DIM;
        h[rp.rel_seat] = 1.0f; // 0..2
        h[3] = static_cast<float>(rp.is_lead);
        h[4] = (rp.move.kind == MK_PASS) ? 1.0f : 0.0f;
        h[5] = rp.move.is_trump() ? 1.0f : 0.0f;
        if (rp.move.kind < 15) h[6 + rp.move.kind] = 1.0f; // 6..20
        h[21] = (rp.move.kind != MK_PASS) ? ((rp.move.rank + 1) / 15.0f) : 0.0f;
        h[22] = rp.move.len / 20.0f;
        h[23] = rp.move.run / 12.0f;
        h[24] = 1.0f; // valid slot indicator
        for (int r = 0; r < NUM_RANKS; ++r) {
            h[25 + r] = rp.move.c[r] / static_cast<float>(DECK_MAX[r]); // 25..39
        }
    }
}

// Precomputed per-state info shared across all legal actions for ultra-fast action feature extraction.
struct ActionStateCtx {
    int base_leads = 0;
    int max_opp_cards = 0;
    int my_len = 0;
    int ll_rel = 0;
    int farmers_plays = 0;
    int ll_plays = 0;
    bool next_ally = false;
    bool prev_ally = false;
    bool ally_leads = false;
    int enemy_min = 20;
    uint8_t my_in_str[15] = {};
    int unseen_higher_single[16] = {};
    int unseen_higher_pair[16] = {};
    int unseen_higher_triple[16] = {};
    int unseen_higher_bomb[16] = {};
    bool unseen_rocket = false;

    void init(const PublicState& ps, int leads) {
        base_leads = leads;
        my_len = ps.counts[0];
        max_opp_cards = std::max(ps.counts[1], ps.counts[2]);
        ll_rel = (ps.landlord >= 0) ? ((ps.landlord - ps.seat + 3) % 3) : 0;
        farmers_plays = 0;
        for (int j = 0; j < 3; ++j) if (j != ll_rel) farmers_plays += ps.play_turns_rel[j];
        ll_plays = ps.play_turns_rel[ll_rel];
        next_ally = ps.rel_allies(0, 1);
        prev_ally = ps.rel_allies(0, 2);
        ally_leads = (ps.leader_rel > 0) && ps.rel_allies(0, ps.leader_rel);
        enemy_min = 20;
        for (int j = 1; j <= 2; ++j) {
            if (!ps.rel_allies(0, j)) enemy_min = std::min(enemy_min, ps.counts[j]);
        }
        uint8_t pc[15], pl[15];
        int a, b, c;
        mark_runs(ps.my_hand, my_in_str, pc, pl, a, b, c);

        unseen_rocket = (ps.unseen.c[13] && ps.unseen.c[14] && max_opp_cards >= 2);
        unseen_higher_single[15] = unseen_higher_pair[15] = unseen_higher_triple[15] = unseen_higher_bomb[15] = 0;
        for (int r = NUM_RANKS - 1; r >= 0; --r) {
            unseen_higher_single[r] = unseen_higher_single[r + 1] + (ps.unseen.c[r] >= 1 ? 1 : 0);
            unseen_higher_pair[r] = unseen_higher_pair[r + 1] + (ps.unseen.c[r] >= 2 ? 1 : 0);
            unseen_higher_triple[r] = unseen_higher_triple[r + 1] + (ps.unseen.c[r] >= 3 ? 1 : 0);
            unseen_higher_bomb[r] = unseen_higher_bomb[r + 1] + ((r < 13 && ps.unseen.c[r] == 4) ? 1 : 0);
        }
    }
};

// Extract 56 explicit features for a single candidate legal move.
inline void extract_play_action(
    const PublicState& ps,
    const ActionStateCtx& ctx,
    const Move& m,
    int rest_leads,
    float* out
) {
    std::memset(out, 0, sizeof(float) * ACT_FEAT_DIM);

    // 0..14: move kind one-hot
    if (m.kind < 15) out[m.kind] = 1.0f;

    bool is_pass = (m.kind == MK_PASS);
    bool is_trump = m.is_trump();
    int rest_len = ctx.my_len - m.len;
    bool is_finish = (!is_pass && rest_len == 0);

    // 15..21: basic move geometry (7)
    out[15] = is_pass ? 1.0f : 0.0f;
    out[16] = is_trump ? 1.0f : 0.0f;
    out[17] = is_finish ? 1.0f : 0.0f;
    out[18] = is_pass ? 0.0f : ((m.rank + 1) / 15.0f);
    out[19] = m.len / 20.0f;
    out[20] = m.run / 12.0f;
    if (!is_pass && m.len > 0) {
        int rsum = 0;
        for (int r = 0; r < NUM_RANKS; ++r) rsum += r * m.c[r];
        out[21] = rsum / (14.0f * m.len);
    }

    Hand rest = is_pass ? ps.my_hand : sub_hand(ps.my_hand, m);

    // 22..27: split indicators (6)
    bool sp2 = false, sp3 = false, sp4 = false, sp_str = false;
    int left_same = 0;
    if (!is_pass) {
        for (int r = 0; r < NUM_RANKS; ++r) {
            if (m.c[r] > 0 && rest.c[r] > 0) {
                left_same += rest.c[r];
                if (ps.my_hand.c[r] == 2) sp2 = true;
                else if (ps.my_hand.c[r] == 3) sp3 = true;
                else if (ps.my_hand.c[r] == 4) sp4 = true;
            }
            if (m.c[r] > 0 && ctx.my_in_str[r] && m.kind != MK_STRAIGHT) sp_str = true;
        }
    }
    bool sp_rocket = (!is_pass && ps.my_hand.c[13] && ps.my_hand.c[14] &&
                      (m.c[13] != m.c[14]));
    out[22] = sp2 ? 1.0f : 0.0f;
    out[23] = sp3 ? 1.0f : 0.0f;
    out[24] = sp4 ? 1.0f : 0.0f;
    out[25] = sp_rocket ? 1.0f : 0.0f;
    out[26] = sp_str ? 1.0f : 0.0f;
    out[27] = std::min(1.0f, left_same / 4.0f);

    // 28..31: wing features (4)
    if (m.kind == MK_TRIPLE_ONE || m.kind == MK_TRIPLE_PAIR ||
        m.kind == MK_PLANE_ONE || m.kind == MK_PLANE_PAIR ||
        m.kind == MK_FOUR_TWO || m.kind == MK_FOUR_PAIRS) {
        int run = m.run > 0 ? m.run : 1;
        int b_start = m.rank - run + 1;
        int b_end = m.rank;
        int w_cnt = 0, w_max = 0;
        bool w_high = false, w_sp2 = false;
        for (int r = 0; r < NUM_RANKS; ++r) {
            if (r >= b_start && r <= b_end) continue;
            if (m.c[r] > 0) {
                w_cnt += m.c[r];
                if (r > w_max) w_max = r;
                if (r >= 11) w_high = true;
                if (ps.my_hand.c[r] == 2 && m.c[r] == 1) w_sp2 = true;
            }
        }
        out[28] = std::min(1.0f, w_cnt / 4.0f);
        out[29] = w_max / 14.0f;
        out[30] = w_high ? 1.0f : 0.0f;
        out[31] = w_sp2 ? 1.0f : 0.0f;
    }

    // 32..39: dominance & tactical features (8)
    int stronger = 0;
    if (!is_pass) {
        if (m.kind == MK_SINGLE) stronger = ctx.unseen_higher_single[m.rank + 1];
        else if (m.kind == MK_PAIR) stronger = ctx.unseen_higher_pair[m.rank + 1];
        else if (m.kind == MK_TRIPLE || m.kind == MK_TRIPLE_ONE || m.kind == MK_TRIPLE_PAIR)
            stronger = ctx.unseen_higher_triple[m.rank + 1];
        else if (m.kind == MK_BOMB) stronger = ctx.unseen_higher_bomb[m.rank + 1] + (ctx.unseen_rocket ? 1 : 0);
        else if (m.kind == MK_ROCKET) stronger = 0;
        else if (m.kind == MK_STRAIGHT || m.kind == MK_PAIRS || m.kind == MK_PLANE ||
                 m.kind == MK_PLANE_ONE || m.kind == MK_PLANE_PAIR) {
            int width = (m.kind == MK_STRAIGHT) ? 1 : ((m.kind == MK_PAIRS) ? 2 : 3);
            int run = m.run;
            for (int e = m.rank + 1; e < 12; ++e) {
                bool ok = true;
                for (int r = e - run + 1; r <= e; ++r) {
                    if (ps.unseen.c[r] < width) { ok = false; break; }
                }
                if (ok) stronger++;
            }
        } else {
            // four_two / four_pairs
            stronger = ctx.unseen_higher_bomb[m.rank + 1];
        }
    }
    out[32] = (!is_pass && stronger == 0) ? 1.0f : 0.0f;
    out[33] = (!is_pass && is_locked_trump(m, ps.unseen, ctx.max_opp_cards)) ? 1.0f : 0.0f;
    out[34] = std::min(1.0f, stronger / 10.0f);
    // Spring / counter-spring tactical triggers
    out[35] = (!is_pass && ps.role != 0 && ctx.farmers_plays == 0) ? 1.0f : 0.0f; // kills landlord spring!
    out[36] = (is_finish && ps.role == 0 && ctx.farmers_plays == 0) ? 1.0f : 0.0f; // achieves spring!
    out[37] = (!is_pass && ps.role == 0 && ctx.ll_plays == 1) ? 1.0f : 0.0f;       // kills counter-spring!
    // Block 1-card enemy / feed 1-2 card ally
    out[38] = (!is_pass && ctx.enemy_min == 1 && m.kind == MK_SINGLE && !ctx.next_ally)
                  ? ((m.rank + 1) / 15.0f) : 0.0f;
    out[39] = (!is_pass && ps.target.kind == MK_PASS && ctx.next_ally &&
               ((m.kind == MK_SINGLE && ps.counts[1] == 1) || (m.kind == MK_PAIR && ps.counts[1] == 2)))
                  ? (1.0f - m.rank / 15.0f) : 0.0f;

    // 40..55: post-action remaining hand structure (16)
    out[40] = rest_len / 20.0f;
    out[41] = (rest_len == 0) ? 1.0f : 0.0f;
    out[42] = (rest_len == 1) ? 1.0f : 0.0f;
    out[43] = (rest_len == 2) ? 1.0f : 0.0f;
    out[44] = (rest_len > 0 && rest_len <= 4) ? 1.0f : 0.0f;

    int s1 = 0, s2 = 0, s3 = 0, s4 = 0, low1 = 0, ctrl = 0;
    for (int r = 0; r < NUM_RANKS; ++r) {
        int c = rest.c[r];
        if (c == 1) { s1++; if (r < 8) low1++; }
        else if (c == 2) s2++;
        else if (c == 3) s3++;
        else if (c == 4) s4++;
        if (r >= 11) ctrl += c * (r - 10); // A=1, 2=2, X=3, Y=4
    }
    out[45] = s1 / 8.0f;
    out[46] = s2 / 6.0f;
    out[47] = s3 / 4.0f;
    out[48] = s4 / 3.0f;
    out[49] = (rest.c[13] && rest.c[14]) ? 1.0f : 0.0f;
    out[50] = low1 / 8.0f;
    out[51] = std::min(1.0f, ctrl / 14.0f);

    int r_str = 0, r_pc = 0, r_pl = 0;
    uint8_t d1[15], d2[15], d3[15];
    mark_runs(rest, d1, d2, d3, r_str, r_pc, r_pl);
    out[52] = r_str / 12.0f;
    out[53] = r_pc / 10.0f;
    out[54] = std::min(1.0f, rest_leads / 10.0f);
    out[55] = is_pass ? 0.0f : ((rest_leads + 1 - ctx.base_leads) / 4.0f);
}

// Extract BidNet-V9 features for a 17-card opening hand and auction history.
//   prior_bids: length bid_pos (0..2), values in {0, 1, 2}
inline void extract_bid_state(
    const Hand& hand,
    int bid_pos,
    const int8_t* prior_bids,
    int cur_high_bid,
    float* rank_out,   // [15 * BID_RANK_DIM]
    float* glob_out    // [BID_GLOB_DIM]
) {
    std::memset(rank_out, 0, sizeof(float) * NUM_RANKS * BID_RANK_DIM);
    std::memset(glob_out, 0, sizeof(float) * BID_GLOB_DIM);

    uint8_t in_str[15], in_pc[15], in_pl[15];
    int max_str = 0, max_pc = 0, max_pl = 0;
    mark_runs(hand, in_str, in_pc, in_pl, max_str, max_pc, max_pl);

    for (int r = 0; r < NUM_RANKS; ++r) {
        float* f = rank_out + r * BID_RANK_DIM;
        int c = hand.c[r];
        float dmax = static_cast<float>(DECK_MAX[r]);
        if (c >= 1 && c <= 4) f[c - 1] = 1.0f;  // 0..3
        f[4] = c / dmax;
        f[5] = (c == 0) ? 1.0f : 0.0f;
        f[6] = static_cast<float>(in_str[r]);
        f[7] = static_cast<float>(in_pc[r]);
        f[8] = static_cast<float>(in_pl[r]);
        f[9] = (r >= 10) ? 1.0f : 0.0f;
        f[10] = (r >= 11) ? 1.0f : 0.0f;
        f[11] = (r >= 12) ? 1.0f : 0.0f;
        f[12] = (r >= 13) ? 1.0f : 0.0f;
        f[13] = r / 14.0f;
        // Neighbor counts (for straight / pair-chain / plane potential with 3 bottom cards!)
        f[14] = (r > 0 && r < 12) ? (hand.c[r - 1] / 4.0f) : 0.0f;
        f[15] = (r < 11) ? (hand.c[r + 1] / 4.0f) : 0.0f;
        f[16] = (r > 1 && r < 12) ? (hand.c[r - 2] / 4.0f) : 0.0f;
        f[17] = (r < 10) ? (hand.c[r + 2] / 4.0f) : 0.0f;
        // Gap-filling bottom synergy (holding 3 of a rank -> bottom could complete bomb!)
        f[18] = (r < 13 && c == 3) ? 1.0f : 0.0f;
        f[19] = (r < 13 && c == 4) ? 1.0f : 0.0f;
        f[20] = (c == 1 && !in_str[r] && r < 10) ? 1.0f : 0.0f; // isolated low single
        f[21] = (c == 1 && !in_str[r] && r < 7) ? 1.0f : 0.0f;  // very low isolated single
        f[22] = (r >= 13 && hand.c[13] && hand.c[14]) ? 1.0f : 0.0f; // rocket
        f[23] = (r < 12 && c == 0 && (r > 0 && hand.c[r - 1] > 0) && (r < 11 && hand.c[r + 1] > 0)) ? 1.0f : 0.0f; // bridge gap
    }

    int g = 0;
    // Bid position one-hot (0, 1, 2)
    glob_out[g++] = (bid_pos == 0) ? 1.0f : 0.0f;
    glob_out[g++] = (bid_pos == 1) ? 1.0f : 0.0f;
    glob_out[g++] = (bid_pos == 2) ? 1.0f : 0.0f;
    // Current high bid one-hot (0, 1, 2)
    glob_out[g++] = (cur_high_bid == 0) ? 1.0f : 0.0f;
    glob_out[g++] = (cur_high_bid == 1) ? 1.0f : 0.0f;
    glob_out[g++] = (cur_high_bid == 2) ? 1.0f : 0.0f;
    glob_out[g++] = cur_high_bid / 3.0f;
    // Prior bid 0 one-hot (none, 0, 1, 2)
    int b0 = (bid_pos >= 1) ? prior_bids[0] : -1;
    glob_out[g++] = (b0 < 0) ? 1.0f : 0.0f;
    glob_out[g++] = (b0 == 0) ? 1.0f : 0.0f;
    glob_out[g++] = (b0 == 1) ? 1.0f : 0.0f;
    glob_out[g++] = (b0 == 2) ? 1.0f : 0.0f;
    // Prior bid 1 one-hot (none, 0, 1, 2)
    int b1 = (bid_pos >= 2) ? prior_bids[1] : -1;
    glob_out[g++] = (b1 < 0) ? 1.0f : 0.0f;
    glob_out[g++] = (b1 == 0) ? 1.0f : 0.0f;
    glob_out[g++] = (b1 == 1) ? 1.0f : 0.0f;
    glob_out[g++] = (b1 == 2) ? 1.0f : 0.0f;
    // Legal bid mask (0, 1, 2, 3)
    glob_out[g++] = 1.0f;
    glob_out[g++] = (cur_high_bid < 1) ? 1.0f : 0.0f;
    glob_out[g++] = (cur_high_bid < 2) ? 1.0f : 0.0f;
    glob_out[g++] = (cur_high_bid < 3) ? 1.0f : 0.0f;

    // Hand strength & cohesion summary (29 floats -> total 19 + 29 = 48!)
    int s1 = 0, s2 = 0, s3 = 0, s4 = 0, low1 = 0, iso_low = 0, distinct = 0;
    for (int r = 0; r < NUM_RANKS; ++r) {
        int c = hand.c[r];
        if (c > 0) distinct++;
        if (c == 1) {
            s1++;
            if (r < 8) low1++;
            if (r < 10 && !in_str[r]) iso_low++;
        } else if (c == 2) s2++;
        else if (c == 3) s3++;
        else if (c == 4) s4++;
    }
    int has_rocket = (hand.c[13] && hand.c[14]) ? 1 : 0;
    int power = hand.c[11] + 2 * hand.c[12] + 3 * hand.c[13] + 4 * hand.c[14] + 3 * has_rocket + 5 * s4;
    int leads = approx_leads(hand);

    glob_out[g++] = hand.c[14];                 // big joker
    glob_out[g++] = hand.c[13];                 // small joker
    glob_out[g++] = static_cast<float>(has_rocket);
    glob_out[g++] = hand.c[12] / 4.0f;          // 2s
    glob_out[g++] = (hand.c[12] >= 2) ? 1.0f : 0.0f;
    glob_out[g++] = (hand.c[12] >= 3) ? 1.0f : 0.0f;
    glob_out[g++] = hand.c[11] / 4.0f;          // As
    glob_out[g++] = (hand.c[11] >= 2) ? 1.0f : 0.0f;
    glob_out[g++] = hand.c[10] / 4.0f;          // Ks
    glob_out[g++] = hand.c[9] / 4.0f;           // Qs
    glob_out[g++] = s4 / 3.0f;                  // bombs
    glob_out[g++] = (s4 >= 1) ? 1.0f : 0.0f;
    glob_out[g++] = (s4 >= 2) ? 1.0f : 0.0f;
    glob_out[g++] = s3 / 4.0f;
    glob_out[g++] = s2 / 6.0f;
    glob_out[g++] = s1 / 10.0f;
    glob_out[g++] = low1 / 8.0f;
    glob_out[g++] = iso_low / 8.0f;
    glob_out[g++] = distinct / 15.0f;
    glob_out[g++] = max_str / 12.0f;
    glob_out[g++] = max_pc / 10.0f;
    glob_out[g++] = max_pl / 6.0f;
    glob_out[g++] = leads / 10.0f;
    glob_out[g++] = power / 20.0f;
    glob_out[g++] = (power >= 6) ? 1.0f : 0.0f;
    glob_out[g++] = (power >= 9) ? 1.0f : 0.0f;
    glob_out[g++] = (power >= 12) ? 1.0f : 0.0f;
    // Draw risk indicator: last seat and everyone passed!
    glob_out[g++] = (bid_pos == 2 && cur_high_bid == 0) ? 1.0f : 0.0f;
    // High-control minus loose-singles net index
    glob_out[g++] = (power - 1.5f * iso_low) / 15.0f;
}

}  // namespace ddz
