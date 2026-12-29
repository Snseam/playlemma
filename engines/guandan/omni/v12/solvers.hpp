// GD108-V12 Exact Solvers:
// 1. Generalized 2-hand guaranteed-exit detector (works across finished = 0, 1, 2)
// 2. Upgraded Exact 2-Player Endgame Solver (up to 32 cards, 80k nodes, rank-invariant Zobrist TT,
//    2-move forced win shortcut, killer/threat ordering)
// 3. Exact 3-Player Union-Pool Solver (p.finished == 1: proves guaranteed +3 double-up when partner
//    finished 1st, AND proves guaranteed 2nd place -1 anti-double-down when opponent finished 1st!)
#pragma once
#include "decompose.hpp"

namespace v12 {
using namespace gd;

// Check if move m followed by remaining hand is a 100% guaranteed exit regardless of
// how unseen cards are split among remaining seats (conservative union-pool proof).
inline bool isGuaranteedExit12(const Public &p, const Hand &h, const Move &m) {
    if (!m.kind || p.finished >= 2 || h.size > 14) return false;
    if (m.len == h.size) return true;
    Hand left = h;
    left.play(m, p.level);
    if (!one(left)) return false;
    int maxOther = 0, sumOther = 0;
    for (int s = 0; s < 4; ++s) {
        if (s != p.seat && p.counts[s]) {
            maxOther = std::max(maxOther, int(p.counts[s]));
            sumOther += p.counts[s];
        }
    }
    if (maxOther > 14 || sumOther > 28) return false;
    Hand pool;
    for (int c = 8; c <= 64; ++c) {
        if (c > 60 && c < 64) continue;
        int rem = 2 - int(p.used[c]) - h.f[c] - (c == 4 * p.level + 1 ? h.wild : 0);
        for (int j = 0; j < rem; ++j) pool.add(c, p.level);
    }
    List replies;
    Generator12(pool, p.level, m).fill(replies);
    for (int i = 1; i < replies.count; ++i) {
        if (replies.a[i].len <= maxOther) return false;
    }
    return true;
}

// Check if move m CANNOT be beaten by hand `opp` (exact 2-player check).
inline bool oppCannotBeat(const Hand &opp, int level, const Move &m) {
    if (!m.kind) return false;
    List replies;
    Generator12(opp, level, m).fill(replies);
    return replies.count <= 1; // only PASS
}

// ============================================================================
// Upgraded Exact 2-Player Endgame Solver (p.finished == 2, split teams)
// Uses rank-invariant Zobrist hashing (with flush suit awareness) + 2-move
// forced-win shortcut -> solves up to 32 cards rapidly!
// ============================================================================
struct EndgameSolver12 {
    static constexpr int TT_BITS = 17;
    static constexpr int TT_SIZE = 1 << TT_BITS;
    static constexpr int TT_MASK = TT_SIZE - 1;

    struct Entry {
        uint64_t key = 0;
        byte winner = 255;
    };

    std::vector<Entry> tt;
    int nodes = 0;
    int maxNodes = 80000;
    bool aborted = false;
    int level = 2;

    static inline uint64_t splitmix64(uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    // Rank-invariant hash + flush-capable suit masks (collapses irrelevant suits!)
    static inline uint64_t hashHand(const Hand &h, uint64_t salt) {
        uint64_t z = splitmix64(salt ^ (uint64_t(h.wild) << 8) ^ h.size);
        for (int r = 2; r <= 16; ++r) {
            if (h.n[r]) z ^= splitmix64((uint64_t(r) << 4) ^ h.n[r] ^ salt);
        }
        // Only hash suit bitmasks if hand has >= 5 cards and a potential flush!
        if (h.size >= 5) {
            uint64_t fbits = 0;
            for (int s = 0; s < 4; ++s) {
                for (int e = 5; e <= 14; ++e) {
                    if (pop(h.suit[s] & run(e, 5)) + h.wild >= 5) {
                        fbits |= 1ULL << (s * 10 + (e - 5));
                    }
                }
            }
            if (fbits) z ^= splitmix64(fbits ^ (salt + 0x5555555555555555ULL));
        }
        return z;
    }

    static inline uint64_t hashState(const Public &p, const Hand &h0, const Hand &h1, int s0, int s1) {
        uint64_t z = hashHand(h0, 0x1111111111111111ULL) ^ hashHand(h1, 0x2222222222222222ULL);
        uint64_t meta = uint64_t(p.seat)
                      | (uint64_t(p.leader) << 3)
                      | (uint64_t(p.passes) << 6)
                      | (uint64_t(p.target.kind) << 9)
                      | (uint64_t(p.target.rank) << 14)
                      | (uint64_t(p.target.len) << 20)
                      | (uint64_t(s0) << 25)
                      | (uint64_t(s1) << 28);
        return z ^ splitmix64(meta);
    }

    int third(const Public &p, const Hand &h0, const Hand &h1, int s0, int s1) {
        if (p.finished >= 3) return p.order[2];
        if (aborted) return -1;
        if (++nodes > maxNodes) { aborted = true; return -1; }

        uint64_t key = hashState(p, h0, h1, s0, s1);
        Entry &slot = tt[key & TT_MASK];
        if (slot.key == key && slot.winner != 255) return slot.winner;

        int actor = p.seat;
        const Hand &mine = (actor == s0) ? h0 : h1;
        const Hand &foe  = (actor == s0) ? h1 : h0;
        List moves;
        Generator12(mine, level, p.target).fill(moves);

        // 1-move immediate win check
        for (int i = 0; i < moves.count; ++i) {
            if (moves.a[i].len == mine.size) {
                slot.key = key;
                slot.winner = byte(actor);
                return actor;
            }
        }

        // 2-move forced win shortcut: leaves one(rem) AND opponent cannot beat m!
        if (mine.size <= 14) {
            for (int i = 0; i < moves.count; ++i) {
                const Move &m = moves.a[i];
                if (!m.kind) continue;
                Hand rem = mine;
                rem.play(m, level);
                if (rem.size <= 10 && one(rem) && oppCannotBeat(foe, level, m)) {
                    slot.key = key;
                    slot.winner = byte(actor);
                    return actor;
                }
            }
        }

        // Fast threat-aware move ordering
        int ord[512];
        int prio[512];
        for (int i = 0; i < moves.count; ++i) {
            ord[i] = i;
            const Move &m = moves.a[i];
            if (m.kind == PASS) {
                prio[i] = -1000;
            } else {
                int sc = m.len * 14 + m.high(level);
                if (m.kind >= BOMB) sc += (foe.size <= 5 ? 60 : 10);
                // Prefer moves leaving small/one-shot hand
                int remSz = mine.size - m.len;
                if (remSz <= 5) sc += 30;
                if (m.len != foe.size && !p.target.kind && foe.size <= 2) sc += 25;
                prio[i] = sc;
            }
        }
        std::sort(ord, ord + moves.count, [&](int a, int b) { return prio[a] > prio[b]; });

        int winner = (actor == s0) ? s1 : s0;
        for (int k = 0; k < moves.count; ++k) {
            const Move &m = moves.a[ord[k]];
            Public np = p;
            Hand nh0 = h0, nh1 = h1;
            if (actor == s0) nh0.play(m, level);
            else nh1.play(m, level);
            np.play(m);
            int w = third(np, nh0, nh1, s0, s1);
            if (aborted) return -1;
            if (w == actor) {
                winner = actor;
                break;
            }
        }
        slot.key = key;
        slot.winner = byte(winner);
        return winner;
    }

    bool solve(const Public &p, const Hand &h, const List &moves, bool *winMask,
               int maxCards = 32, int nodeLimit = 80000) {
        if (p.finished != 2) return false;
        if ((p.order[0] ^ p.order[1]) == 2) return false;
        int total = p.counts[0] + p.counts[1] + p.counts[2] + p.counts[3];
        if (total > maxCards) return false;

        int s0 = p.seat, s1 = -1;
        for (int s = 0; s < 4; ++s) {
            if (s != s0 && p.counts[s] > 0) { s1 = s; break; }
        }
        if (s1 < 0) return false;

        Hand opp;
        for (int c = 8; c <= 64; ++c) {
            if (c > 60 && c < 64) continue;
            int rem = 2 - int(p.used[c]) - h.f[c] - (c == 4 * p.level + 1 ? h.wild : 0);
            for (int j = 0; j < rem; ++j) opp.add(c, p.level);
        }
        if (opp.size != p.counts[s1]) return false;

        tt.assign(TT_SIZE, Entry{0, 255});
        nodes = 0;
        maxNodes = nodeLimit;
        aborted = false;
        level = p.level;

        for (int i = 0; i < moves.count; ++i) {
            const Move &m = moves.a[i];
            if (m.len == h.size) {
                winMask[i] = true;
                continue;
            }
            Public np = p;
            Hand nh0 = h;
            nh0.play(m, level);
            np.play(m);
            int w = third(np, nh0, opp, s0, s1);
            if (aborted) return false;
            winMask[i] = (w == s0);
        }
        return true;
    }
};

// ============================================================================
// Exact 3-Player Union-Pool Minimax Solver (p.finished == 1)
//
// Proves whether `seat` can GUARANTEE finishing 2nd regardless of how the two
// opponents split the unseen card pool!
// - If partner finished 1st: guaranteed 2nd => PROVEN +3 DOUBLE-UP!
// - If opponent finished 1st (and our seat's partner is NOT out): wait —
//   when opponent finished 1st, the two other live seats are OUR PARTNER and
//   THE OTHER OPPONENT! Merging their cards into an adversarial pool is TOO
//   conservative if partner helps us, UNLESS we check whether we can beat
//   EVERY possible opponent move (which is STILL a 100% SOUND sufficient
//   proof that WE finish 2nd => guaranteed -1 instead of -3 double-down!).
//   Specifically:
//   - Partner finished 1st -> both remaining seats are enemies -> EXACT deterministic floor!
//   - Opponent finished 1st -> treating all unseen cards as hostile enemies gives a
//     SOUND sufficient proof of finishing 2nd (avoiding -3 double-down)!
// ============================================================================
struct UnionSolver12 {
    static constexpr int TT_BITS = 15;
    static constexpr int TT_SIZE = 1 << TT_BITS;
    static constexpr int TT_MASK = TT_SIZE - 1;

    struct Entry {
        uint64_t key = 0;
        byte val = 255; // 1 = me guaranteed 2nd, 0 = enemy can beat me to 2nd
    };

    std::vector<Entry> tt;
    int nodes = 0;
    int maxNodes = 25000;
    bool aborted = false;
    int level = 2;
    int mySeat = 0;

    static inline uint64_t hashUnion(const Public &p, const Hand &me, const Hand &pool) {
        uint64_t z = EndgameSolver12::hashHand(me, 0x3333333333333333ULL)
                   ^ EndgameSolver12::hashHand(pool, 0x4444444444444444ULL);
        uint64_t meta = uint64_t(p.seat)
                      | (uint64_t(p.leader) << 3)
                      | (uint64_t(p.passes) << 6)
                      | (uint64_t(p.counts[0]) << 9)
                      | (uint64_t(p.counts[1]) << 14)
                      | (uint64_t(p.counts[2]) << 19)
                      | (uint64_t(p.counts[3]) << 24)
                      | (uint64_t(p.target.kind) << 29)
                      | (uint64_t(p.target.rank) << 34)
                      | (uint64_t(p.target.len) << 40);
        return z ^ EndgameSolver12::splitmix64(meta);
    }

    // Returns 1 iff mySeat is guaranteed to finish 2nd (i.e. next finisher == mySeat)
    int canGuaranteeSecond(const Public &p, const Hand &me, const Hand &pool) {
        if (p.finished >= 2) return (p.order[1] == mySeat) ? 1 : 0;
        if (aborted) return -1;
        if (++nodes > maxNodes) { aborted = true; return -1; }

        uint64_t key = hashUnion(p, me, pool);
        Entry &slot = tt[key & TT_MASK];
        if (slot.key == key && slot.val != 255) return slot.val;

        int actor = p.seat;
        if (actor == mySeat) {
            List moves;
            Generator12(me, level, p.target).fill(moves);
            for (int i = 0; i < moves.count; ++i) {
                if (moves.a[i].len == me.size) {
                    slot.key = key; slot.val = 1; return 1;
                }
            }
            // Move ordering: try larger/stronger plays first, pass last
            int ord[512];
            for (int i = 0; i < moves.count; ++i) ord[i] = i;
            std::sort(ord, ord + moves.count, [&](int a, int b) {
                const Move &ma = moves.a[a], &mb = moves.a[b];
                int sa = ma.kind == PASS ? -100 : (ma.len * 12 + (ma.kind >= BOMB ? 20 : 0) + ma.high(level));
                int sb = mb.kind == PASS ? -100 : (mb.len * 12 + (mb.kind >= BOMB ? 20 : 0) + mb.high(level));
                return sa > sb;
            });
            for (int k = 0; k < moves.count; ++k) {
                const Move &m = moves.a[ord[k]];
                Public np = p;
                Hand nme = me;
                nme.play(m, level);
                np.play(m);
                int v = canGuaranteeSecond(np, nme, pool);
                if (aborted) return -1;
                if (v == 1) {
                    slot.key = key; slot.val = 1; return 1;
                }
            }
            slot.key = key; slot.val = 0; return 0;
        } else {
            // Hostile seat can play ANY move from union `pool` with m.len <= p.counts[actor] (or PASS)
            int capLen = p.counts[actor];
            List moves;
            Generator12(pool, level, p.target).fill(moves);
            // Quick refutation: if actor can exit in 1 move from union pool, hostile wins immediately!
            for (int i = 0; i < moves.count; ++i) {
                if (moves.a[i].kind && moves.a[i].len == capLen) {
                    slot.key = key; slot.val = 0; return 0;
                }
            }
            // Try beating plays (largest/bombs first) to refute mySeat quickly, then pass
            int ord[512], cnt = 0;
            for (int i = 0; i < moves.count; ++i) {
                if (!moves.a[i].kind || moves.a[i].len <= capLen) ord[cnt++] = i;
            }
            std::sort(ord, ord + cnt, [&](int a, int b) {
                const Move &ma = moves.a[a], &mb = moves.a[b];
                int sa = ma.kind == PASS ? -50 : (ma.len * 10 + (ma.kind >= BOMB ? 30 : 0) + ma.high(level));
                int sb = mb.kind == PASS ? -50 : (mb.len * 10 + (mb.kind >= BOMB ? 30 : 0) + mb.high(level));
                return sa > sb;
            });
            for (int k = 0; k < cnt; ++k) {
                const Move &m = moves.a[ord[k]];
                Public np = p;
                Hand npool = pool;
                if (m.kind) npool.play(m, level);
                np.play(m);
                int v = canGuaranteeSecond(np, me, npool);
                if (aborted) return -1;
                if (v == 0) {
                    slot.key = key; slot.val = 0; return 0;
                }
            }
            slot.key = key; slot.val = 1; return 1;
        }
    }

    // Check which legal moves guarantee 2nd place when p.finished == 1!
    // Returns true if at least one move proves guaranteed 2nd place (without aborting on all).
    bool solveSecond(const Public &p, const Hand &h, const List &moves, bool *winMask,
                     int maxCards = 18, int nodeLimit = 25000) {
        if (p.finished != 1) return false;
        int total = p.counts[0] + p.counts[1] + p.counts[2] + p.counts[3];
        if (total > maxCards || h.size > 11) return false;

        // Avoid breaking partner wind-pass when partner finished 1st unless we strictly prove exit
        Hand pool;
        for (int c = 8; c <= 64; ++c) {
            if (c > 60 && c < 64) continue;
            int rem = 2 - int(p.used[c]) - h.f[c] - (c == 4 * p.level + 1 ? h.wild : 0);
            for (int j = 0; j < rem; ++j) pool.add(c, p.level);
        }

        tt.assign(TT_SIZE, Entry{0, 255});
        nodes = 0;
        maxNodes = nodeLimit;
        aborted = false;
        level = p.level;
        mySeat = p.seat;

        int found = 0;
        for (int i = 0; i < moves.count; ++i) {
            winMask[i] = false;
            const Move &m = moves.a[i];
            if (m.len == h.size) {
                winMask[i] = true;
                ++found;
                continue;
            }
            // Don't waste nodes if we already aborted
            if (aborted) continue;
            Public np = p;
            Hand nme = h;
            nme.play(m, level);
            np.play(m);
            int v = canGuaranteeSecond(np, nme, pool);
            if (v == 1) {
                winMask[i] = true;
                ++found;
            }
        }
        return found > 0;
    }
};

} // namespace v12
