// First-party C++17 DDZ54 Endgame Solvers:
//   1. Fast C++ public-information forced-win proof solver (matches engines/doudizhu/proof.py).
//   2. Exact Double-Dummy Alpha-Beta solver with Transposition Table (up to 18 total cards),
//      jointly optimizing exact DDZ54 net score (with bombs & spring/counter-spring) and
//      full cooperative farmer play.
//   3. Locked-multiplier & trump-witness endgame safety checks.
#pragma once

#include "ddz_net.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace ddz {

// ---------------------------------------------------------------------------
// 1. Public-Information Forced-Win Proof Solver (fast C++ version of proof.py)
// ---------------------------------------------------------------------------
struct PublicProofKey {
    uint64_t my_hand;
    uint64_t pool;
    uint64_t reserved;
    uint32_t meta; // counts[0..2], turn, leader, target_kind, target_rank, target_len

    bool operator==(const PublicProofKey& o) const {
        return my_hand == o.my_hand && pool == o.pool && reserved == o.reserved && meta == o.meta;
    }
};

struct PublicProofKeyHash {
    size_t operator()(const PublicProofKey& k) const {
        uint64_t h = k.my_hand * 0x9e3779b97f4a7c15ULL;
        h ^= (k.pool + 0x517cc1b727220a95ULL) * 0xbf58476d1ce4e5b9ULL;
        h ^= (k.reserved + k.meta) * 0x94d049bb133111ebULL;
        return static_cast<size_t>(h ^ (h >> 31));
    }
};

struct PublicProofPos {
    Hand my_hand;
    Hand pool;
    Hand reserved; // lower bound on landlord cards known to acting farmer
    uint8_t counts[3];
    int8_t seat;
    Move target;
    int8_t leader;
};

struct PublicProofResult {
    bool ran = false;
    bool complete = false;
    int nodes = 0;
    std::vector<int8_t> values; // 1 = guaranteed win, 0 = not guaranteed, -1 = budget exceeded
    std::vector<int> winners;
};

class PublicProofSolver {
public:
    static constexpr size_t TT_SIZE = 1u << 14;
    static constexpr size_t TT_MASK = TT_SIZE - 1;
    struct Entry {
        PublicProofKey key;
        uint8_t used = 0;
        uint8_t val = 0;
    };
    std::vector<Entry> tt;
    int focus = 0;
    int landlord = 0;
    int nodes = 0;
    int budget = 2000;
    bool aborted = false;

    PublicProofSolver() : tt(TT_SIZE) {}

    inline uint32_t pack_meta(const PublicProofPos& p) const {
        uint32_t m = 0;
        m |= (p.counts[0] & 31u);
        m |= (p.counts[1] & 31u) << 5;
        m |= (p.counts[2] & 31u) << 10;
        m |= (p.seat & 3u) << 15;
        m |= ((p.leader + 1) & 3u) << 17;
        m |= (p.target.kind & 15u) << 19;
        m |= ((p.target.rank + 1) & 15u) << 23;
        m |= (p.target.len & 31u) << 27;
        return m;
    }

    bool guaranteed(const PublicProofPos& p) {
        if (budget > 0 && nodes >= budget) {
            aborted = true;
            return false;
        }
        PublicProofKey key{p.my_hand.pack(), p.pool.pack(), p.reserved.pack(), pack_meta(p)};
        size_t idx = PublicProofKeyHash{}(key) & TT_MASK;
        if (tt[idx].used && tt[idx].key == key) {
            return tt[idx].val != 0;
        }
        nodes++;

        int who = p.seat;
        bool own = (who == focus);
        Hand avail = own ? p.my_hand : p.pool;
        if (!own && who != landlord) {
            for (int r = 0; r < NUM_RANKS; ++r) avail.c[r] -= p.reserved.c[r];
        }

        std::vector<Move> moves;
        moves.reserve(64);
        gen_legal(avail, p.target.kind != MK_PASS ? &p.target : nullptr, moves);

        int after = (who + 1) % 3;
        bool res;
        if (own) {
            res = false;
            // Try longest plays first for faster win discovery
            std::vector<int> order(moves.size());
            for (size_t i = 0; i < moves.size(); ++i) order[i] = static_cast<int>(i);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                if (moves[a].len != moves[b].len) return moves[a].len > moves[b].len;
                return moves[a].rank > moves[b].rank;
            });
            for (int i : order) {
                const Move& m = moves[i];
                if (m.kind == MK_PASS) {
                    PublicProofPos np = p;
                    np.seat = static_cast<int8_t>(after);
                    if (after == p.leader) { np.target = make_pass(); np.leader = -1; }
                    if (guaranteed(np)) { res = true; break; }
                    if (aborted) return false;
                    continue;
                }
                int rem = p.counts[who] - m.len;
                if (rem == 0) { res = true; break; }
                PublicProofPos np = p;
                np.my_hand = sub_hand(p.my_hand, m);
                np.counts[who] = static_cast<uint8_t>(rem);
                np.seat = static_cast<int8_t>(after);
                np.target = m;
                np.leader = static_cast<int8_t>(who);
                if (guaranteed(np)) { res = true; break; }
                if (aborted) return false;
            }
        } else {
            res = true;
            // Try moves that might end the opponent's hand immediately first (fast refutation!)
            for (const auto& m : moves) {
                if (m.kind == MK_PASS) continue;
                int rem = p.counts[who] - m.len;
                if (rem != 0) continue;
                Hand nres = p.reserved;
                if (who == landlord) {
                    int nres_cnt = 0;
                    for (int r = 0; r < NUM_RANKS; ++r) {
                        uint8_t d = (nres.c[r] > m.c[r]) ? (nres.c[r] - m.c[r]) : 0;
                        nres.c[r] = d;
                        nres_cnt += d;
                    }
                    if (nres_cnt > 0) continue;
                }
                bool win_for_focus = ((who == landlord) == (focus == landlord));
                if (!win_for_focus) {
                    tt[idx] = {key, 1, 0};
                    return false;
                }
            }
            for (const auto& m : moves) {
                if (m.kind == MK_PASS) {
                    PublicProofPos np = p;
                    np.seat = static_cast<int8_t>(after);
                    if (after == p.leader) { np.target = make_pass(); np.leader = -1; }
                    if (!guaranteed(np)) { res = false; break; }
                    if (aborted) return false;
                    continue;
                }
                int rem = p.counts[who] - m.len;
                if (rem < 0) continue;
                Hand nres = p.reserved;
                if (who == landlord) {
                    int nres_cnt = 0;
                    for (int r = 0; r < NUM_RANKS; ++r) {
                        uint8_t d = (nres.c[r] > m.c[r]) ? (nres.c[r] - m.c[r]) : 0;
                        nres.c[r] = d;
                        nres_cnt += d;
                    }
                    if (rem < nres_cnt) continue;
                }
                if (rem == 0) {
                    bool win_for_focus = ((who == landlord) == (focus == landlord));
                    if (!win_for_focus) { res = false; break; }
                    continue;
                }
                PublicProofPos np = p;
                np.pool = sub_hand(p.pool, m);
                np.reserved = nres;
                np.counts[who] = static_cast<uint8_t>(rem);
                np.seat = static_cast<int8_t>(after);
                np.target = m;
                np.leader = static_cast<int8_t>(who);
                if (!guaranteed(np)) { res = false; break; }
                if (aborted) return false;
            }
        }
        if (!aborted) tt[idx] = {key, 1, static_cast<uint8_t>(res ? 1 : 0)};
        return res;
    }

    PublicProofResult solve(const PublicState& ps, const std::vector<Move>& legal, int node_budget) {
        PublicProofResult out;
        int tot = ps.counts[0] + ps.counts[1] + ps.counts[2];
        if (ps.landlord < 0 || legal.size() <= 1 || tot > 14) return out;

        out.ran = true;
        out.values.assign(legal.size(), -1);
        for (auto& e : tt) e.used = 0;
        focus = ps.seat;
        landlord = ps.landlord;
        nodes = 0;
        budget = node_budget;

        PublicProofPos root;
        root.my_hand = ps.my_hand;
        root.pool = ps.unseen;
        root.reserved = (ps.seat != ps.landlord) ? ps.rem_bottom : Hand{};
        for (int j = 0; j < 3; ++j) root.counts[(ps.seat + j) % 3] = static_cast<uint8_t>(ps.counts[j]);
        root.seat = static_cast<int8_t>(ps.seat);
        root.target = ps.target;
        root.leader = (ps.leader_rel >= 0) ? static_cast<int8_t>((ps.seat + ps.leader_rel) % 3) : -1;

        int after = (ps.seat + 1) % 3;
        bool all_ok = true;
        for (size_t i = 0; i < legal.size(); ++i) {
            const Move& m = legal[i];
            if (m.len == root.counts[ps.seat]) {
                out.values[i] = 1;
                out.winners.push_back(static_cast<int>(i));
                continue;
            }
            PublicProofPos np = root;
            if (m.kind == MK_PASS) {
                np.seat = static_cast<int8_t>(after);
                if (after == root.leader) { np.target = make_pass(); np.leader = -1; }
            } else {
                np.my_hand = sub_hand(root.my_hand, m);
                np.counts[ps.seat] -= m.len;
                np.seat = static_cast<int8_t>(after);
                np.target = m;
                np.leader = static_cast<int8_t>(ps.seat);
            }
            aborted = false;
            bool w = guaranteed(np);
            if (aborted) {
                out.values[i] = -1;
                all_ok = false;
            } else {
                out.values[i] = w ? 1 : 0;
                if (w) out.winners.push_back(static_cast<int>(i));
            }
        }
        out.complete = all_ok;
        out.nodes = nodes;
        return out;
    }
};

// ---------------------------------------------------------------------------
// 2. Exact Double-Dummy Alpha-Beta Endgame Solver (Landlord vs Joint Farmers)
// ---------------------------------------------------------------------------
class DoubleDummySolver {
public:
    static constexpr size_t TT_SIZE = 1u << 16;
    static constexpr size_t TT_MASK = TT_SIZE - 1;
    static constexpr int MAX_DEPTH = 96;

    struct TTEntry {
        uint64_t h1 = 0;
        uint64_t h2 = 0;
        int16_t score = 0;
        uint8_t flag = 0; // 0=empty, 1=exact, 2=lower, 3=upper
        uint8_t gen = 0;
        uint8_t best_idx = 255;
    };

    std::vector<TTEntry> tt;
    std::vector<Move> depth_moves[MAX_DEPTH];
    std::vector<int> depth_order[MAX_DEPTH];
    uint8_t cur_gen = 1;
    int nodes = 0;
    int budget = 3500;
    bool aborted = false;

    DoubleDummySolver() : tt(TT_SIZE) {
        for (int d = 0; d < MAX_DEPTH; ++d) {
            depth_moves[d].reserve(64);
            depth_order[d].reserve(64);
        }
    }

    inline void next_search(int node_budget) {
        cur_gen++;
        if (cur_gen == 0) {
            for (auto& e : tt) e.gen = 0;
            cur_gen = 1;
        }
        nodes = 0;
        budget = node_budget;
        aborted = false;
    }

    inline void hash_state(const GameState& gs, uint64_t& h1, uint64_t& h2) const {
        uint64_t p0 = gs.hands[0].pack();
        uint64_t p1 = gs.hands[1].pack();
        uint64_t p2 = gs.hands[2].pack();
        uint64_t meta = (static_cast<uint64_t>(gs.turn) & 3ULL)
                      | ((static_cast<uint64_t>(gs.leader + 1) & 3ULL) << 2)
                      | ((static_cast<uint64_t>(gs.target.kind) & 15ULL) << 4)
                      | ((static_cast<uint64_t>(gs.target.rank + 1) & 15ULL) << 8)
                      | ((static_cast<uint64_t>(gs.target.len) & 31ULL) << 12)
                      | ((static_cast<uint64_t>(gs.bombs) & 15ULL) << 17)
                      | ((static_cast<uint64_t>(gs.play_turns[gs.landlord] <= 1 ? 1 : 0)) << 21)
                      | ((static_cast<uint64_t>((gs.play_turns[(gs.landlord + 1) % 3] == 0 &&
                                                 gs.play_turns[(gs.landlord + 2) % 3] == 0) ? 1 : 0)) << 22);
        h1 = (p0 * 0x9e3779b97f4a7c15ULL) ^ (p1 * 0xbf58476d1ce4e5b9ULL) ^ (meta * 0x94d049bb133111ebULL);
        h2 = (p2 * 0xd6e8feb86659fd93ULL) ^ (p0 ^ (p1 << 7)) ^ (meta * 0x517cc1b727220a95ULL);
    }

    // Returns exact landlord net score (maximizing for landlord, minimizing for farmers).
    int alphabeta(const GameState& gs, int alpha, int beta, int depth = 0) {
        if (gs.done()) return gs.landlord_score();
        if (nodes >= budget || depth >= MAX_DEPTH - 1) {
            aborted = true;
            return 0;
        }
        nodes++;

        uint64_t h1, h2;
        hash_state(gs, h1, h2);
        size_t idx = static_cast<size_t>((h1 ^ (h2 >> 17)) & TT_MASK);
        const TTEntry& e = tt[idx];
        int tt_best = -1;
        if (e.gen == cur_gen && e.h1 == h1 && e.h2 == h2) {
            if (e.flag == 1) return e.score;
            if (e.flag == 2 && e.score >= beta) return e.score;
            if (e.flag == 3 && e.score <= alpha) return e.score;
            if (e.best_idx < 255) tt_best = e.best_idx;
        }

        int seat = gs.turn;
        bool is_ll = (seat == gs.landlord);
        bool has_tgt = (gs.target.kind != MK_PASS);

        std::vector<Move>& moves = depth_moves[depth];
        gen_legal(gs.hands[seat], has_tgt ? &gs.target : nullptr, moves);

        int n_moves = static_cast<int>(moves.size());
        if (n_moves == 1) {
            GameState nxt = gs;
            nxt.apply_play(moves[0]);
            int val = alphabeta(nxt, alpha, beta, depth + 1);
            if (!aborted) tt[idx] = {h1, h2, static_cast<int16_t>(val), 1, cur_gen, 0};
            return val;
        }

        // Order moves for rapid alpha-beta cutoffs (TT best first, then 1-move finish, big dumps, ally pass)
        int my_cnt = gs.counts[seat];
        std::vector<int>& order = depth_order[depth];
        order.resize(n_moves);
        for (int i = 0; i < n_moves; ++i) order[i] = i;
        bool ally_lead = (gs.leader >= 0) && gs.allies(seat, gs.leader);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (a == tt_best) return true;
            if (b == tt_best) return false;
            const Move& ma = moves[a];
            const Move& mb = moves[b];
            bool fa = (ma.len == my_cnt);
            bool fb = (mb.len == my_cnt);
            if (fa != fb) return fa;
            if (fa && fb) return ma.is_trump() > mb.is_trump();
            if (ally_lead) {
                bool pa = (ma.kind == MK_PASS), pb = (mb.kind == MK_PASS);
                if (pa != pb) return pa;
            } else {
                bool pa = (ma.kind == MK_PASS), pb = (mb.kind == MK_PASS);
                if (pa != pb) return !pa;
            }
            if (ma.is_trump() != mb.is_trump()) return !ma.is_trump();
            if (ma.len != mb.len) return ma.len > mb.len;
            return ma.rank < mb.rank;
        });

        int orig_alpha = alpha;
        int orig_beta = beta;
        int best = is_ll ? -100000 : 100000;
        int best_move_i = order[0];

        for (int i : order) {
            GameState nxt = gs;
            nxt.apply_play(moves[i]);
            int val = alphabeta(nxt, alpha, beta, depth + 1);
            if (aborted) return 0;
            if (is_ll) {
                if (val > best) { best = val; best_move_i = i; }
                if (best > alpha) alpha = best;
                if (alpha >= beta) break;
            } else {
                if (val < best) { best = val; best_move_i = i; }
                if (best < beta) beta = best;
                if (alpha >= beta) break;
            }
        }

        uint8_t flag = 1;
        if (best <= orig_alpha) flag = 3;
        else if (best >= orig_beta) flag = 2;
        uint8_t bi = (best_move_i >= 0 && best_move_i < 255) ? static_cast<uint8_t>(best_move_i) : 255;
        tt[idx] = {h1, h2, static_cast<int16_t>(best), flag, cur_gen, bi};
        return best;
    }

    // Solve from concrete GameState after playing candidate move `m`.
    // Returns true if solved completely within budget; writes team_score from `focus_seat` perspective.
    bool solve_after_move(const GameState& base, const Move& m, int focus_seat, int node_budget, int& out_team_score) {
        GameState nxt = base;
        nxt.apply_play(m);
        if (nxt.done()) {
            out_team_score = nxt.team_score(focus_seat);
            return true;
        }
        next_search(node_budget);
        int ll_sc = alphabeta(nxt, -100000, 100000);
        if (aborted) return false;
        out_team_score = (focus_seat == base.landlord) ? ll_sc : -ll_sc;
        return true;
    }
};

// ---------------------------------------------------------------------------
// 3. Tactical Endgame Checks (Immediate Finish & Locked Multiplier)
// ---------------------------------------------------------------------------
// Check if there is an immediate 1-move finish, or an unbeatable trump (rocket/locked bomb)
// followed immediately by a 1-move finish.
// objective_net == false ("win"): prefers immediate 1-move finish over delaying (matches test_game.py on 3333XY),
//   and still takes locked_multiplier when no 1-move finish exists!
// objective_net == true ("net"): prefers locked_multiplier over ordinary 1-move finish (takes ROCKET before 3333XY!).
inline int check_tactical_finish(
    const PublicState& ps,
    const std::vector<Move>& legal,
    bool objective_net,
    bool& out_is_locked_mult
) {
    out_is_locked_mult = false;
    int my_len = ps.counts[0];
    int max_opp = std::max(ps.counts[1], ps.counts[2]);

    // Check immediate 1-move finishes (prefer trump finish if multiple exist)
    int best_finish = -1;
    for (size_t i = 0; i < legal.size(); ++i) {
        if (legal[i].len == my_len) {
            if (best_finish < 0 || (legal[i].is_trump() && !legal[best_finish].is_trump())) {
                best_finish = static_cast<int>(i);
            }
        }
    }

    // Check locked multiplier: unbeatable trump leaving a 1-shot hand!
    int best_locked = -1;
    int best_locked_score = -1;
    for (size_t i = 0; i < legal.size(); ++i) {
        const Move& m = legal[i];
        if (!m.is_trump() || m.len >= my_len) continue;
        if (!is_locked_trump(m, ps.unseen, max_opp)) continue;
        Hand rest = sub_hand(ps.my_hand, m);
        Move follow;
        if (can_one_shot(rest, nullptr, &follow)) {
            int sc = 1 + (follow.is_trump() ? 2 : 0) + (m.kind == MK_ROCKET ? 1 : 0);
            if (sc > best_locked_score) {
                best_locked_score = sc;
                best_locked = static_cast<int>(i);
            }
        }
    }

    if (objective_net) {
        if (best_locked >= 0) {
            // Only prefer locked_multiplier over immediate trump finish if it doubles MORE
            if (best_finish >= 0 && legal[best_finish].is_trump()) return best_finish;
            out_is_locked_mult = true;
            return best_locked;
        }
        return best_finish;
    } else {
        // Win / standard mode: take immediate 1-move finish first (guarantees test_game.py 3333XY parity),
        // and when no 1-move finish exists, take locked_multiplier (e.g. XY + K or 3333 + K)!
        if (best_finish >= 0) return best_finish;
        if (best_locked >= 0) {
            out_is_locked_mult = true;
            return best_locked;
        }
        return -1;
    }
}

}  // namespace ddz
