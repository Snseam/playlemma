// First-party C++17 DDZ54-call-v1 rules, move generation, hand decomposition,
// and exact endgame / public-proof utilities.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ddz {

constexpr int NUM_RANKS = 15;
constexpr uint8_t DECK_MAX[NUM_RANKS] = {
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 1, 1
};

enum MoveKind : uint8_t {
    MK_SINGLE = 0,
    MK_PAIR = 1,
    MK_TRIPLE = 2,
    MK_TRIPLE_ONE = 3,
    MK_TRIPLE_PAIR = 4,
    MK_STRAIGHT = 5,
    MK_PAIRS = 6,
    MK_PLANE = 7,
    MK_PLANE_ONE = 8,
    MK_PLANE_PAIR = 9,
    MK_FOUR_TWO = 10,
    MK_FOUR_PAIRS = 11,
    MK_BOMB = 12,
    MK_ROCKET = 13,
    MK_PASS = 14,
    MK_BID = 15,
};

struct Hand {
    uint8_t c[NUM_RANKS] = {};

    inline int total() const {
        int s = 0;
        for (int i = 0; i < NUM_RANKS; ++i) s += c[i];
        return s;
    }

    inline uint64_t pack() const {
        uint64_t key = 0;
        for (int i = 0; i < NUM_RANKS; ++i) {
            key |= (uint64_t(c[i]) << (3 * i));
        }
        return key;
    }

    inline bool operator==(const Hand& o) const {
        return std::memcmp(c, o.c, NUM_RANKS) == 0;
    }
};

struct Move {
    uint8_t kind = MK_PASS;
    int8_t rank = -1;   // highest core rank, or bid value 0..3, or -1 for pass
    uint8_t len = 0;    // total card count
    uint8_t run = 0;    // sequence length for straight/pairs/plane, else 0/1
    uint8_t c[NUM_RANKS] = {};

    inline bool is_trump() const {
        return kind == MK_BOMB || kind == MK_ROCKET;
    }

    inline bool operator==(const Move& o) const {
        return kind == o.kind && rank == o.rank && len == o.len &&
               std::memcmp(c, o.c, NUM_RANKS) == 0;
    }
};

inline Move make_pass() {
    Move m;
    m.kind = MK_PASS;
    m.rank = -1;
    m.len = 0;
    m.run = 0;
    return m;
}

inline Move make_rocket() {
    Move m;
    m.kind = MK_ROCKET;
    m.rank = 14;
    m.len = 2;
    m.run = 1;
    m.c[13] = 1;
    m.c[14] = 1;
    return m;
}

inline Move make_bid(int b) {
    Move m;
    m.kind = MK_BID;
    m.rank = static_cast<int8_t>(b);
    m.len = 0;
    m.run = 0;
    return m;
}

inline bool beats(const Move& m, const Move& target) {
    if (target.kind == MK_ROCKET) return false;
    if (m.kind == MK_ROCKET) return true;
    if (m.kind == MK_BOMB && target.kind != MK_BOMB) return true;
    return m.kind == target.kind && m.len == target.len && m.rank > target.rank;
}

inline Hand sub_hand(const Hand& h, const Move& m) {
    Hand r = h;
    for (int i = 0; i < NUM_RANKS; ++i) r.c[i] -= m.c[i];
    return r;
}

inline void emit_wings_single_rec(
    const uint8_t* pool, int pool_len, int start_idx, int need,
    Move& cur, std::vector<Move>& out
) {
    if (need == 0) {
        out.push_back(cur);
        return;
    }
    int prev = -1;
    for (int i = start_idx; i <= pool_len - need; ++i) {
        int r = pool[i];
        if (r == prev) continue;
        prev = r;
        cur.c[r]++;
        emit_wings_single_rec(pool, pool_len, i + 1, need - 1, cur, out);
        cur.c[r]--;
    }
}

inline void emit_wings_pair_rec(
    const uint8_t* pool, int pool_len, int start_idx, int need,
    Move& cur, std::vector<Move>& out
) {
    if (need == 0) {
        out.push_back(cur);
        return;
    }
    for (int i = start_idx; i <= pool_len - need; ++i) {
        int r = pool[i];
        cur.c[r] += 2;
        emit_wings_pair_rec(pool, pool_len, i + 1, need - 1, cur, out);
        cur.c[r] -= 2;
    }
}

inline void add_wings(
    const Hand& h, int total_cards,
    int body_start, int body_end, int body_copies,
    MoveKind kind, int groups, int width,
    std::vector<Move>& out
) {
    int body_len = (body_end - body_start + 1) * body_copies;
    if (body_len + groups * width > total_cards) return;

    uint8_t pool[32];
    int pool_len = 0;
    for (int r = 0; r < NUM_RANKS; ++r) {
        if (r >= body_start && r <= body_end) continue;
        if (h.c[r] >= width) {
            if (width == 1 && groups >= 2) {
                int reps = h.c[r] >= 2 ? 2 : 1;
                for (int t = 0; t < reps; ++t) pool[pool_len++] = static_cast<uint8_t>(r);
            } else {
                pool[pool_len++] = static_cast<uint8_t>(r);
            }
        }
    }
    if (pool_len < groups) return;

    Move base;
    base.kind = kind;
    base.rank = static_cast<int8_t>(body_end);
    base.len = static_cast<uint8_t>(body_len + groups * width);
    base.run = static_cast<uint8_t>(body_end - body_start + 1);
    for (int r = body_start; r <= body_end; ++r) base.c[r] = static_cast<uint8_t>(body_copies);

    if (width == 1) {
        emit_wings_single_rec(pool, pool_len, 0, groups, base, out);
    } else {
        emit_wings_pair_rec(pool, pool_len, 0, groups, base, out);
    }
}

// Generate plays matching projects/doudizhu/rules.py plays(hand, family) exactly in content & order.
// family == 255 means all plays (lead). Otherwise restricts to target family + all trumps.
inline void gen_plays(const Hand& h, uint8_t family, std::vector<Move>& out) {
    int total = h.total();
    static constexpr MoveKind SIMPLE_KINDS[4] = {MK_SINGLE, MK_PAIR, MK_TRIPLE, MK_BOMB};

    for (int r = 0; r < NUM_RANKS; ++r) {
        uint8_t cnt = h.c[r];
        if (!cnt) continue;
        for (int n = 1; n <= 4; ++n) {
            if (cnt >= n && (family == 255 || family == SIMPLE_KINDS[n - 1] || n == 4)) {
                Move m;
                m.kind = SIMPLE_KINDS[n - 1];
                m.rank = static_cast<int8_t>(r);
                m.len = static_cast<uint8_t>(n);
                m.run = 1;
                m.c[r] = static_cast<uint8_t>(n);
                out.push_back(m);
            }
        }
        if (cnt >= 3) {
            if (family == 255 || family == MK_TRIPLE_ONE) {
                add_wings(h, total, r, r, 3, MK_TRIPLE_ONE, 1, 1, out);
            }
            if (family == 255 || family == MK_TRIPLE_PAIR) {
                add_wings(h, total, r, r, 3, MK_TRIPLE_PAIR, 1, 2, out);
            }
        }
        if (cnt == 4) {
            if (family == 255 || family == MK_FOUR_TWO) {
                add_wings(h, total, r, r, 4, MK_FOUR_TWO, 2, 1, out);
            }
            if (family == 255 || family == MK_FOUR_PAIRS) {
                add_wings(h, total, r, r, 4, MK_FOUR_PAIRS, 2, 2, out);
            }
        }
    }

    // Straights (copies=1, min=5), Consecutive Pairs (copies=2, min=3), Planes (copies=3, min=2)
    struct RunSpec { MoveKind kind; int copies; int minimum; };
    static constexpr RunSpec SPECS[3] = {
        {MK_STRAIGHT, 1, 5},
        {MK_PAIRS, 2, 3},
        {MK_PLANE, 3, 2},
    };
    for (const auto& sp : SPECS) {
        if (total < sp.copies * sp.minimum) continue;
        bool want_plane = (sp.kind == MK_PLANE) &&
            (family == MK_PLANE || family == MK_PLANE_ONE || family == MK_PLANE_PAIR);
        if (family != 255 && family != sp.kind && !want_plane) continue;

        for (int start = 0; start < 12; ++start) {
            if (h.c[start] < sp.copies) continue;
            for (int end = start; end < 12; ++end) {
                if (h.c[end] < sp.copies) break;
                int run_len = end - start + 1;
                if (run_len < sp.minimum) continue;
                if (family == 255 || family == sp.kind) {
                    Move m;
                    m.kind = sp.kind;
                    m.rank = static_cast<int8_t>(end);
                    m.len = static_cast<uint8_t>(run_len * sp.copies);
                    m.run = static_cast<uint8_t>(run_len);
                    for (int r = start; r <= end; ++r) m.c[r] = static_cast<uint8_t>(sp.copies);
                    out.push_back(m);
                }
                if (sp.kind == MK_PLANE) {
                    if (family == 255 || family == MK_PLANE_ONE) {
                        add_wings(h, total, start, end, 3, MK_PLANE_ONE, run_len, 1, out);
                    }
                    if (family == 255 || family == MK_PLANE_PAIR) {
                        add_wings(h, total, start, end, 3, MK_PLANE_PAIR, run_len, 2, out);
                    }
                }
            }
        }
    }

    if (h.c[13] && h.c[14]) {
        out.push_back(make_rocket());
    }
}

inline void gen_legal(const Hand& h, const Move* target, std::vector<Move>& out) {
    out.clear();
    if (!target || target->kind == MK_PASS) {
        gen_plays(h, 255, out);
        return;
    }
    out.push_back(make_pass());
    if (target->kind == MK_ROCKET) return;

    std::vector<Move> cand;
    cand.reserve(128);
    gen_plays(h, target->kind, cand);
    for (const auto& m : cand) {
        if (beats(m, *target)) out.push_back(m);
    }
}

// Fast exact min_leads(hand) with thread-local open-addressed memo table.
// Matches player.min_leads(hand): minimum free leads to empty the hand.
class MinLeadsCache {
public:
    static constexpr size_t MASK = (1u << 16) - 1;
    struct Entry { uint64_t key = 0; uint8_t val = 0; };
    std::array<Entry, MASK + 1> table;

    int eval(const Hand& h) {
        uint64_t key = h.pack();
        if (key == 0) return 0;
        size_t idx = (key * 11400714819323198485ULL) >> 48;
        if (table[idx].key == key) return table[idx].val;

        int first = 0;
        while (first < NUM_RANKS && h.c[first] == 0) ++first;

        std::vector<Move> moves;
        moves.reserve(64);
        gen_plays(h, 255, moves);

        int best = 32;
        for (const auto& m : moves) {
            if (m.c[first] == 0) continue;
            Hand rest = sub_hand(h, m);
            int d = 1 + eval(rest);
            if (d < best) {
                best = d;
                if (best == 1) break;
            }
        }
        table[idx] = {key, static_cast<uint8_t>(best)};
        return best;
    }
};

// Fast heuristic greedy min-leads estimate for large hands (> 10 cards) without recursion.
inline int approx_leads(const Hand& h) {
    uint8_t c[NUM_RANKS];
    std::memcpy(c, h.c, NUM_RANKS);
    int leads = 0;
    // Rocket
    if (c[13] && c[14]) { c[13] = c[14] = 0; leads++; }
    // Bombs (save or count as 1)
    int bombs = 0;
    for (int r = 0; r < 13; ++r) {
        if (c[r] == 4) { bombs++; c[r] = 0; }
    }
    // Extract straights of length >= 5 from singles/low-multiplicity ranks
    for (bool again = true; again; ) {
        again = false;
        int best_s = -1, best_len = 0;
        int cur = 0;
        for (int r = 0; r < 12; ++r) {
            if (c[r] >= 1) {
                cur++;
                if (cur >= 5 && cur > best_len) {
                    best_len = cur;
                    best_s = r - cur + 1;
                }
            } else cur = 0;
        }
        if (best_s >= 0) {
            // Only extract straight if it reduces isolated cards
            for (int r = best_s; r < best_s + best_len; ++r) c[r]--;
            leads++;
            again = true;
        }
    }
    // Extract consecutive pairs (len >= 3)
    for (bool again = true; again; ) {
        again = false;
        int cur = 0;
        for (int r = 0; r < 12; ++r) {
            if (c[r] >= 2) {
                cur++;
                if (cur >= 3) {
                    for (int k = r - cur + 1; k <= r; ++k) c[k] -= 2;
                    leads++;
                    again = true;
                    break;
                }
            } else cur = 0;
        }
    }
    int singles = 0, pairs = 0, triples = 0;
    for (int r = 0; r < NUM_RANKS; ++r) {
        if (c[r] == 1) singles++;
        else if (c[r] == 2) pairs++;
        else if (c[r] == 3) triples++;
    }
    // Triples absorb singles or pairs
    int absorb_s = std::min(triples, singles);
    singles -= absorb_s;
    int rem_t = triples - absorb_s;
    int absorb_p = std::min(rem_t, pairs);
    pairs -= absorb_p;
    leads += triples + pairs + singles + bombs;
    return leads;
}

// Fast check: can hand be emptied in a single play?
inline bool can_one_shot(const Hand& h, const Move* target, Move* out_move = nullptr) {
    int n = h.total();
    if (n == 0) return false;
    std::vector<Move> moves;
    moves.reserve(64);
    gen_legal(h, target, moves);
    for (const auto& m : moves) {
        if (m.len == n) {
            if (out_move) *out_move = m;
            return true;
        }
    }
    return false;
}

// Check if a trump move is strictly unbeatable given public unseen cards & opponent counts.
inline bool is_locked_trump(const Move& m, const Hand& unseen, int max_opp_cards) {
    if (m.kind == MK_ROCKET) return true;
    if (m.kind != MK_BOMB) return false;
    if (max_opp_cards >= 2 && unseen.c[13] && unseen.c[14]) return false;
    if (max_opp_cards >= 4) {
        for (int r = m.rank + 1; r < 13; ++r) {
            if (unseen.c[r] == 4) return false;
        }
    }
    return true;
}

// Full mutable game state for fast C++ simulation & rollouts.
struct GameState {
    Hand hands[3];
    Hand bottom;
    uint8_t counts[3] = {17, 17, 17};
    int8_t turn = 0;          // 0..2, or -1 if finished
    int8_t bid = 0;           // 0..3
    int8_t bidder = -1;       // current highest bidder
    int8_t landlord = -1;     // -1 during auction
    int8_t leader = -1;       // last non-pass player
    int8_t winner = -1;       // winning seat
    Move target = make_pass();
    uint8_t bid_count = 0;    // number of bids made (0..3)
    uint8_t first_bidder = 0;
    int8_t bid_hist[3] = {-1, -1, -1}; // bid made by seat 0,1,2 (-1 if not yet bid)
    uint8_t bombs = 0;
    uint8_t play_turns[3] = {0, 0, 0}; // non-pass plays per seat
    uint16_t step_count = 0;

    inline bool in_auction() const { return landlord < 0 && turn >= 0; }
    inline bool done() const { return turn < 0; }
    inline bool allies(int a, int b) const { return (a == landlord) == (b == landlord); }

    inline void apply_bid(int b) {
        int s = turn;
        bid_hist[s] = static_cast<int8_t>(b);
        bid_count++;
        if (b > 0) {
            bid = static_cast<int8_t>(b);
            bidder = static_cast<int8_t>(s);
        }
        bool fin = (bid == 3) || (bid_count == 3);
        if (fin) {
            if (bidder >= 0) {
                landlord = bidder;
                for (int r = 0; r < NUM_RANKS; ++r) hands[landlord].c[r] += bottom.c[r];
                counts[landlord] = 20;
                turn = landlord;
            } else {
                turn = -1;
            }
        } else {
            turn = static_cast<int8_t>((s + 1) % 3);
        }
        step_count++;
    }

    inline void apply_play(const Move& m) {
        int s = turn;
        int nxt = (s + 1) % 3;
        step_count++;
        if (m.kind == MK_PASS) {
            if (nxt == leader) {
                target = make_pass();
                leader = -1;
            }
            turn = static_cast<int8_t>(nxt);
            return;
        }
        for (int r = 0; r < NUM_RANKS; ++r) hands[s].c[r] -= m.c[r];
        counts[s] -= m.len;
        play_turns[s]++;
        if (m.is_trump()) bombs++;
        leader = static_cast<int8_t>(s);
        target = m;
        if (counts[s] == 0) {
            winner = static_cast<int8_t>(s);
            turn = -1;
        } else {
            turn = static_cast<int8_t>(nxt);
        }
    }

    // Returns landlord's net score (each farmer gets -ll_score/2; team farmers get -ll_score).
    inline int landlord_score() const {
        if (landlord < 0 || winner < 0) return 0;
        bool ll_won = (winner == landlord);
        bool spring = false;
        if (ll_won) {
            spring = (play_turns[(landlord + 1) % 3] == 0 && play_turns[(landlord + 2) % 3] == 0);
        } else {
            spring = (play_turns[landlord] == 1);
        }
        int mult = 1 << (bombs + (spring ? 1 : 0));
        int unit = bid * mult;
        return ll_won ? (2 * unit) : (-2 * unit);
    }

    // Team score from seat's perspective: landlord gets ll_score, farmers team gets -ll_score!
    // NOTE: Matches PlayLemma paired team net score (landlord: +/- 2*unit; two farmers combined: -/+ 2*unit).
    inline int team_score(int seat) const {
        int ls = landlord_score();
        return (seat == landlord) ? ls : -ls;
    }

    // Seat individual score: landlord gets +/- 2*unit, each farmer gets -/+ unit.
    inline int seat_score(int seat) const {
        int ls = landlord_score();
        return (seat == landlord) ? ls : (-ls / 2);
    }
};

}  // namespace ddz
