// Fast C++17 batch DDZ54 environment + HyperDou observation/token builder + V9 feature extractor.
// Used strictly for offline dataset generation and fast C++ training batch extraction.
#include "../../../engines/doudizhu/ddz_features.hpp"
#include <cstring>
#include <vector>

namespace {

using namespace ddz;

// HyperDou 134-token encoding matching benchmarks/doudizhu/hyper.py tokens(m) exactly!
static constexpr int HD_WIDTHS[15] = {
    0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 0, 0, 0, 0, 0
};
static constexpr int HD_KIND_MAP[15] = {
    // maps our MoveKind (0..14) -> HyperDou KINDS index:
    // KINDS = ("pass","single","pair","triple","bomb","rocket","triple_one",
    //          "triple_pair","straight","pairs","plane","plane_one","plane_pair",
    //          "four_two","four_pairs")
    1,  // MK_SINGLE
    2,  // MK_PAIR
    3,  // MK_TRIPLE
    6,  // MK_TRIPLE_ONE
    7,  // MK_TRIPLE_PAIR
    8,  // MK_STRAIGHT
    9,  // MK_PAIRS
    10, // MK_PLANE
    11, // MK_PLANE_ONE
    12, // MK_PLANE_PAIR
    13, // MK_FOUR_TWO
    14, // MK_FOUR_PAIRS
    4,  // MK_BOMB
    5,  // MK_ROCKET
    0,  // MK_PASS
};

struct TokenSeq {
    uint8_t tok[8];
    uint8_t len;
};

inline TokenSeq hd_tokens(const Move& m) {
    TokenSeq ts{};
    int r = m.rank;
    switch (m.kind) {
        case MK_SINGLE: ts.tok[0] = r; ts.len = 1; return ts;
        case MK_PAIR:   ts.tok[0] = 15 + r; ts.len = 1; return ts;
        case MK_TRIPLE: ts.tok[0] = 28 + r; ts.len = 1; return ts;
        case MK_BOMB:   ts.tok[0] = 67 + r; ts.len = 1; return ts;
        case MK_PASS:   ts.tok[0] = 123; ts.len = 1; return ts;
        case MK_ROCKET: ts.tok[0] = 124; ts.len = 1; return ts;
        case MK_STRAIGHT: {
            int s = r + 1 - m.len;
            ts.tok[0] = 115 + s;
            ts.tok[1] = 93 + r;
            ts.len = 2;
            return ts;
        }
        case MK_PAIRS: {
            int s = r + 1 - (m.len / 2);
            ts.tok[0] = 105 + s;
            ts.tok[1] = 93 + r;
            ts.len = 2;
            return ts;
        }
        case MK_PLANE: {
            int s = r + 1 - (m.len / 3);
            ts.tok[0] = 132;
            ts.tok[1] = 93 + s;
            ts.tok[2] = 93 + r;
            ts.tok[3] = 133;
            ts.len = 4;
            return ts;
        }
        default: break;
    }

    int s = r;
    int idx = 0;
    bool paired_wings = false;
    if (m.kind == MK_TRIPLE_ONE) {
        ts.tok[idx++] = 41 + r;
    } else if (m.kind == MK_TRIPLE_PAIR) {
        ts.tok[idx++] = 54 + r;
        paired_wings = true;
    } else if (m.kind == MK_FOUR_TWO) {
        ts.tok[idx++] = 80 + r;
    } else if (m.kind == MK_FOUR_PAIRS) {
        ts.tok[idx++] = 131;
        ts.tok[idx++] = 67 + r;
        paired_wings = true;
    } else if (m.kind == MK_PLANE_ONE || m.kind == MK_PLANE_PAIR) {
        int w = (m.kind == MK_PLANE_ONE) ? 4 : 5;
        s = r + 1 - (m.len / w);
        ts.tok[idx++] = 132;
        ts.tok[idx++] = 93 + s;
        ts.tok[idx++] = 93 + r;
        paired_wings = (m.kind == MK_PLANE_PAIR);
    }

    for (int card = 0; card < NUM_RANKS; ++card) {
        if (card >= s && card <= r) continue;
        int cnt = m.c[card];
        if (!cnt) continue;
        if (paired_wings) {
            for (int k = 0; k < cnt / 2; ++k) ts.tok[idx++] = 15 + card;
        } else {
            for (int k = 0; k < cnt; ++k) ts.tok[idx++] = card;
        }
    }
    ts.len = static_cast<uint8_t>(idx);
    return ts;
}

inline void hd_assemble(int32_t local[15][8], int32_t glob[30], const uint8_t* prefix, int plen) {
    int first = prefix[0];
    if (first < 67) {
        int paired = first >= 54 ? 1 : 0;
        int r = first - (paired ? 54 : 41);
        local[r][5] = 3;
        glob[2] = 1 + paired;
        glob[25] = r; glob[26] = 1; glob[27] = 1; glob[28] = 0;
    } else if (first < 93 || first == 131) {
        int paired = (first == 131) ? 1 : 0;
        if (paired && plen == 1) {
            glob[2] = 4;
            return;
        }
        int r = prefix[paired] - (paired ? 67 : 80);
        local[r][5] = 4;
        int nwings = plen - (1 + paired);
        int last_w = 0;
        if (nwings > 0) {
            int w = prefix[plen - 1];
            local[w - 15 * paired][5] += 1 + paired;
            last_w = w - 14 * paired;
        }
        glob[2] = paired ? 5 : 3;
        glob[25] = r; glob[26] = 1; glob[27] = 2 - nwings; glob[28] = last_w;
    } else if (first != 132) {
        int straight = (first >= 115) ? 1 : 0;
        int s = first - (straight ? 115 : 105);
        glob[2] = straight ? 6 : 7;
        glob[25] = s; glob[26] = 0; glob[27] = 1; glob[28] = s;
    } else if (plen == 1) {
        glob[2] = 8;
        return;
    } else {
        int s = prefix[1] - 93;
        if (plen == 2) {
            glob[2] = 9;
            glob[25] = s; glob[26] = 0; glob[27] = 1; glob[28] = s;
        } else {
            int n = prefix[2] - prefix[1] + 1;
            for (int r = s; r < s + n; ++r) local[r][5] = 3;
            if (plen == 3) {
                glob[2] = 10;
                glob[25] = s; glob[26] = n; glob[27] = n; glob[28] = 0;
            } else {
                int w = prefix[plen - 1];
                int paired = (w >= 15) ? 1 : 0;
                local[w - 15 * paired][5] += 1 + paired;
                glob[2] = 11 + paired;
                glob[25] = s; glob[26] = n; glob[27] = n - plen + 3; glob[28] = w - 14 * paired;
            }
        }
    }
}

struct BatchSlot {
    GameState gs;
    std::vector<int> hist_seats;
    std::vector<Move> hist_moves;
    int play_token_pos = 0;  // sum of len(hd_tokens(m)) for non-bid moves so far

    // Current turn's legal moves & token state
    std::vector<Move> legal_moves;
    std::vector<TokenSeq> legal_toks;
    std::vector<int> alive_idx;  // indices into legal_moves still matching prefix
    uint8_t prefix[8];
    int prefix_len = 0;
    int32_t cur_local[15][8];
    int32_t cur_glob[30];
    int cur_base_pos = 0;
};

struct BatchEnv {
    std::vector<BatchSlot> slots;
    explicit BatchEnv(int B) : slots(B) {}
};

inline void prepare_hd_obs(BatchSlot& st) {
    int seat = st.gs.turn;
    int first = st.gs.first_bidder;
    int n_calls = st.gs.bid_count;
    int top = (st.gs.landlord < 0) ? 3 : ((st.gs.landlord - first + 3) % 3);
    int seat_rel = (seat - first + 3) % 3;

    int calls[3] = {0, 0, 0};
    int ci = 0;
    for (size_t i = 0; i < st.hist_moves.size() && ci < 3; ++i) {
        if (st.hist_moves[i].kind == MK_BID) {
            calls[ci++] = st.hist_moves[i].rank + 1;
        }
    }

    std::memset(st.cur_local, 0, sizeof(st.cur_local));
    std::memset(st.cur_glob, 0, sizeof(st.cur_glob));

    if (st.gs.in_auction()) {
        const Hand& h = st.gs.hands[seat];
        for (int r = 0; r < NUM_RANKS; ++r) {
            st.cur_local[r][0] = h.c[r];
            st.cur_local[r][4] = 5;
            st.cur_local[r][7] = DECK_MAX[r] - h.c[r];
        }
        st.cur_glob[0] = 1;
        st.cur_glob[3] = top;
        st.cur_glob[4] = seat_rel;
        st.cur_glob[5] = 3;
        st.cur_glob[6] = calls[0];
        st.cur_glob[7] = calls[1];
        st.cur_glob[8] = calls[2];
        st.cur_glob[9] = st.gs.bid;
        st.cur_glob[13] = (st.gs.bid >= 2) ? 1 : 0;
        for (int j = 0; j < 3; ++j) st.cur_glob[14 + j] = st.gs.counts[(seat + j) % 3];
        st.cur_glob[24] = 2;
        st.cur_glob[25] = 15;
        st.cur_base_pos = n_calls;

        st.legal_moves.clear();
        st.legal_moves.push_back(make_bid(0));
        for (int b = st.gs.bid + 1; b <= 3; ++b) st.legal_moves.push_back(make_bid(b));
        st.prefix_len = 0;
        return;
    }

    // Play phase
    int role = (seat - st.gs.landlord + 3) % 3;
    int bombs[3] = {0, 0, 0};
    int played_count = 0;
    bool last_was_pass = false;
    for (size_t i = 0; i < st.hist_moves.size(); ++i) {
        const Move& m = st.hist_moves[i];
        if (m.kind == MK_BID) continue;
        int rel = (st.hist_seats[i] - seat + 3) % 3;
        for (int r = 0; r < NUM_RANKS; ++r) st.cur_local[r][1 + rel] += m.c[r];
        if (m.is_trump()) bombs[rel]++;
        played_count++;
        last_was_pass = (m.kind == MK_PASS);
    }
    for (int r = 0; r < NUM_RANKS; ++r) {
        st.cur_local[r][0] = st.gs.hands[seat].c[r];
        st.cur_local[r][4] = st.gs.bottom.c[r];
        if (st.gs.target.kind != MK_PASS) st.cur_local[r][6] = st.gs.target.c[r];
        int sum4 = st.cur_local[r][0] + st.cur_local[r][1] + st.cur_local[r][2] + st.cur_local[r][3];
        st.cur_local[r][7] = DECK_MAX[r] - sum4;
    }
    const Move& m = st.gs.target;
    bool has_tgt = (m.kind != MK_PASS);
    int run = (HD_WIDTHS[m.kind] > 0) ? (m.len / HD_WIDTHS[m.kind]) : (has_tgt ? 1 : 0);
    int rank = (m.kind == MK_ROCKET) ? 13 : (m.rank + 1 - run);
    int passes = !has_tgt ? 2 : (last_was_pass ? 1 : 0);
    int bsum = bombs[0] + bombs[1] + bombs[2];

    st.cur_glob[0] = 1;
    st.cur_glob[1] = has_tgt ? 3 : 2;
    st.cur_glob[2] = 0;
    st.cur_glob[3] = top;
    st.cur_glob[4] = seat_rel;
    st.cur_glob[5] = role;
    st.cur_glob[6] = calls[0];
    st.cur_glob[7] = calls[1];
    st.cur_glob[8] = calls[2];
    st.cur_glob[9] = st.gs.bid;
    st.cur_glob[10] = 0;
    st.cur_glob[11] = 0;
    st.cur_glob[12] = 0;
    st.cur_glob[13] = std::min(std::min(bsum, 8), 5) + (st.gs.bid >= 2 ? 1 : 0);
    for (int j = 0; j < 3; ++j) st.cur_glob[14 + j] = st.gs.counts[(seat + j) % 3];
    st.cur_glob[17] = bombs[0];
    st.cur_glob[18] = bombs[1];
    st.cur_glob[19] = bombs[2];
    st.cur_glob[20] = std::min(bsum, 8);
    st.cur_glob[21] = HD_KIND_MAP[m.kind];
    st.cur_glob[22] = rank;
    st.cur_glob[23] = run;
    st.cur_glob[24] = passes;
    st.cur_glob[25] = 15;
    st.cur_glob[26] = 0;
    st.cur_glob[27] = 0;
    st.cur_glob[28] = 0;
    st.cur_glob[29] = std::min(played_count / 3, 31);

    st.cur_base_pos = st.play_token_pos + n_calls;

    gen_legal(st.gs.hands[seat], has_tgt ? &st.gs.target : nullptr, st.legal_moves);
    st.legal_toks.resize(st.legal_moves.size());
    st.alive_idx.resize(st.legal_moves.size());
    for (size_t i = 0; i < st.legal_moves.size(); ++i) {
        st.legal_toks[i] = hd_tokens(st.legal_moves[i]);
        st.alive_idx[i] = static_cast<int>(i);
    }
    st.prefix_len = 0;
}

}  // namespace

extern "C" {

void* env_create(int B) {
    return new BatchEnv(B);
}

void env_destroy(void* ptr) {
    delete static_cast<BatchEnv*>(ptr);
}

// Reset slot idx with given 3 hands (3x15 uint8), bottom (15 uint8), first_bidder (0..2).
void env_reset(void* ptr, int idx, const uint8_t* hands3x15, const uint8_t* bottom15, int first_bidder) {
    auto* env = static_cast<BatchEnv*>(ptr);
    BatchSlot& st = env->slots[idx];
    st.gs = GameState();
    for (int s = 0; s < 3; ++s) {
        std::memcpy(st.gs.hands[s].c, hands3x15 + 15 * s, 15);
        st.gs.counts[s] = 17;
    }
    std::memcpy(st.gs.bottom.c, bottom15, 15);
    st.gs.turn = static_cast<int8_t>(first_bidder);
    st.gs.first_bidder = static_cast<uint8_t>(first_bidder);
    st.hist_seats.clear();
    st.hist_moves.clear();
    st.play_token_pos = 0;
    prepare_hd_obs(st);
}

// Gather current HyperDou inputs for all active (non-done) slots.
// Returns count M of active slots needing a forward pass.
// Writes:
//   out_slots[M], out_seats[M], out_in_auction[M], out_pos[M],
//   out_locals[M, 15, 8], out_globs[M, 30], out_tok_mask[M, 134] (uint8: 1 if legal next token)
int env_gather_hd(
    void* ptr,
    int* out_slots,
    int* out_seats,
    int* out_in_auction,
    int* out_pos,
    int32_t* out_locals,
    int32_t* out_globs,
    uint8_t* out_tok_mask
) {
    auto* env = static_cast<BatchEnv*>(ptr);
    int M = 0;
    for (int i = 0; i < static_cast<int>(env->slots.size()); ++i) {
        BatchSlot& st = env->slots[i];
        if (st.gs.done()) continue;
        out_slots[M] = i;
        out_seats[M] = st.gs.turn;
        out_in_auction[M] = st.gs.in_auction() ? 1 : 0;
        out_pos[M] = st.cur_base_pos + st.prefix_len;
        std::memcpy(out_locals + M * 120, st.cur_local, sizeof(st.cur_local));
        std::memcpy(out_globs + M * 30, st.cur_glob, sizeof(st.cur_glob));

        uint8_t* mask = out_tok_mask + M * 134;
        std::memset(mask, 0, 134);
        if (st.gs.in_auction()) {
            for (const auto& m : st.legal_moves) mask[125 + m.rank] = 1;
        } else {
            for (int ai : st.alive_idx) {
                mask[st.legal_toks[ai].tok[st.prefix_len]] = 1;
            }
        }
        M++;
    }
    return M;
}

// Advance one token for slot `idx` with chosen token `tok`.
// Returns:
//   0 = multi-token move still in progress (assembled next partial state)
//   1 = complete decision finished (move applied! out_action_idx = chosen index in legal_moves,
//       out_num_actions = len(legal_moves), out_done = 1 if game finished)
int env_step_token(
    void* ptr, int idx, int tok,
    int* out_action_idx, int* out_num_actions, int* out_done, int* out_ll_score
) {
    auto* env = static_cast<BatchEnv*>(ptr);
    BatchSlot& st = env->slots[idx];

    if (st.gs.in_auction()) {
        int b = tok - 125;
        int chosen = 0;
        for (size_t k = 0; k < st.legal_moves.size(); ++k) {
            if (st.legal_moves[k].rank == b) { chosen = static_cast<int>(k); break; }
        }
        *out_action_idx = chosen;
        *out_num_actions = static_cast<int>(st.legal_moves.size());
        st.hist_seats.push_back(st.gs.turn);
        st.hist_moves.push_back(st.legal_moves[chosen]);
        st.gs.apply_bid(b);
        *out_done = st.gs.done() ? 1 : 0;
        *out_ll_score = st.gs.done() ? st.gs.landlord_score() : 0;
        if (!st.gs.done()) prepare_hd_obs(st);
        return 1;
    }

    // Play phase: filter alive_idx by token at prefix_len
    std::vector<int> next_alive;
    next_alive.reserve(st.alive_idx.size());
    for (int ai : st.alive_idx) {
        if (st.legal_toks[ai].tok[st.prefix_len] == tok) {
            next_alive.push_back(ai);
        }
    }
    st.alive_idx.swap(next_alive);
    st.prefix[st.prefix_len++] = static_cast<uint8_t>(tok);

    int first_ai = st.alive_idx[0];
    if (st.legal_toks[first_ai].len == st.prefix_len) {
        // Complete move chosen!
        *out_action_idx = first_ai;
        *out_num_actions = static_cast<int>(st.legal_moves.size());
        st.hist_seats.push_back(st.gs.turn);
        st.hist_moves.push_back(st.legal_moves[first_ai]);
        st.play_token_pos += st.legal_toks[first_ai].len;
        st.gs.apply_play(st.legal_moves[first_ai]);
        *out_done = st.gs.done() ? 1 : 0;
        *out_ll_score = st.gs.done() ? st.gs.landlord_score() : 0;
        if (!st.gs.done()) prepare_hd_obs(st);
        return 1;
    }

    hd_assemble(st.cur_local, st.cur_glob, st.prefix, st.prefix_len);
    *out_action_idx = -1;
    *out_num_actions = static_cast<int>(st.legal_moves.size());
    *out_done = 0;
    *out_ll_score = 0;
    return 0;
}

// Compute exact mapping of each legal move's first token (and second token if same first token)
// for building exact soft probability targets over all legal moves!
int env_get_legal_toks(void* ptr, int idx, uint8_t* out_t0, uint8_t* out_t1, uint8_t* out_tlen) {
    auto* env = static_cast<BatchEnv*>(ptr);
    const BatchSlot& st = env->slots[idx];
    int n = static_cast<int>(st.legal_toks.size());
    for (int i = 0; i < n; ++i) {
        out_t0[i] = st.legal_toks[i].tok[0];
        out_t1[i] = (st.legal_toks[i].len > 1) ? st.legal_toks[i].tok[1] : 255;
        out_tlen[i] = st.legal_toks[i].len;
    }
    return n;
}

// Replay a saved game trajectory and extract V9 training features for ALL non-trivial decisions!
// Inputs:
//   hands3x15 [45], bottom15 [15], first_bidder, n_actions, actions[n_actions]
//   want_play_mask[n_actions] (1 if we want features extracted at that play step)
//   want_bid_mask[n_actions]  (1 if we want bid features extracted at that bid step)
// Outputs (pre-allocated by caller):
//   play_rank [P, 15, 40], play_glob [P, 64], play_hist [P, 16, 40], play_step_idx [P]
//   play_act_offsets [P+1], act_feat [A, 56], act_cards [A, 15], act_core [A]
//   bid_rank [Q, 15, 24], bid_glob [Q, 48], bid_step_idx [Q]
// Returns packed counts via out_counts[3] = {P, A, Q}.
void extract_game_features(
    const uint8_t* hands3x15,
    const uint8_t* bottom15,
    int first_bidder,
    int n_actions,
    const int16_t* actions,
    const uint8_t* want_play_mask,
    const uint8_t* want_bid_mask,
    float* play_rank,
    float* play_glob,
    float* play_hist,
    int32_t* play_step_idx,
    int32_t* play_act_offsets,
    float* act_feat,
    uint8_t* act_cards,
    int8_t* act_core,
    float* bid_rank,
    float* bid_glob,
    int32_t* bid_step_idx,
    int32_t* out_counts
) {
    thread_local MinLeadsCache ml_cache;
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
    h_seats.reserve(n_actions);
    h_moves.reserve(n_actions);

    std::vector<Move> legal;
    legal.reserve(256);

    int P = 0, A = 0, Q = 0;
    play_act_offsets[0] = 0;

    for (int t = 0; t < n_actions; ++t) {
        int seat = gs.turn;
        int act = actions[t];

        if (gs.in_auction()) {
            legal.clear();
            legal.push_back(make_bid(0));
            for (int b = gs.bid + 1; b <= 3; ++b) legal.push_back(make_bid(b));

            if (want_bid_mask[t]) {
                int8_t prior[2] = {-1, -1};
                int bp = 0;
                for (size_t i = 0; i < h_moves.size() && bp < 2; ++i) {
                    if (h_moves[i].kind == MK_BID) prior[bp++] = h_moves[i].rank;
                }
                extract_bid_state(
                    gs.hands[seat], bp, prior, gs.bid,
                    bid_rank + Q * (NUM_RANKS * BID_RANK_DIM),
                    bid_glob + Q * BID_GLOB_DIM
                );
                bid_step_idx[Q++] = t;
            }
            Move m = legal[act];
            h_seats.push_back(seat);
            h_moves.push_back(m);
            gs.apply_bid(m.rank);
        } else {
            bool has_tgt = (gs.target.kind != MK_PASS);
            gen_legal(gs.hands[seat], has_tgt ? &gs.target : nullptr, legal);

            if (want_play_mask[t]) {
                int abs_counts[3] = {gs.counts[0], gs.counts[1], gs.counts[2]};
                PublicState ps;
                ps.build(seat, gs.hands[seat], abs_counts, gs.landlord, gs.bottom, gs.bid,
                         static_cast<int>(h_moves.size()), h_seats.data(), h_moves.data());
                int my_len = gs.counts[seat];
                int base_leads = (my_len <= 9) ? ml_cache.eval(gs.hands[seat]) : approx_leads(gs.hands[seat]);
                extract_play_state(
                    ps, base_leads,
                    play_rank + P * (NUM_RANKS * RANK_FEAT_DIM),
                    play_glob + P * GLOB_FEAT_DIM,
                    play_hist + P * (HIST_LEN * HIST_FEAT_DIM)
                );
                ActionStateCtx actx;
                actx.init(ps, base_leads);
                for (size_t k = 0; k < legal.size(); ++k) {
                    const Move& mv = legal[k];
                    int rleads;
                    if (mv.kind == MK_PASS) {
                        rleads = base_leads;
                    } else {
                        int rlen = my_len - mv.len;
                        if (rlen == 0) rleads = 0;
                        else {
                            Hand rest = sub_hand(gs.hands[seat], mv);
                            rleads = (rlen <= 9) ? ml_cache.eval(rest) : approx_leads(rest);
                        }
                    }
                    extract_play_action(ps, actx, mv, rleads, act_feat + A * ACT_FEAT_DIM);
                    std::memcpy(act_cards + A * NUM_RANKS, mv.c, NUM_RANKS);
                    act_core[A] = (mv.kind == MK_PASS) ? -1 : mv.rank;
                    A++;
                }
                play_step_idx[P] = t;
                P++;
                play_act_offsets[P] = A;
            }
            Move m = legal[act];
            h_seats.push_back(seat);
            h_moves.push_back(m);
            gs.apply_play(m);
        }
    }
    out_counts[0] = P;
    out_counts[1] = A;
    out_counts[2] = Q;
}

}  // extern "C"
