// Exact C++ 2-player endgame solver (AND/OR alpha-beta with transposition table)
// and 2-hand guaranteed-exit detector for GD108-v1.
#pragma once
#include "core.hpp"

namespace v11 {
using namespace gd;

// Check if move m followed by remaining hand is a 100% guaranteed exit
// regardless of how unseen cards are split among opponents (exact union pool check).
inline bool isGuaranteedExit(const Public &p, const Hand &h, const Move &m) {
    if (!m.kind || p.finished >= 2 || h.size > 12) return false;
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
    if (maxOther > 12 || sumOther > 22) return false;
    // Build conservative union hand of all unseen cards
    Hand pool;
    for (int c = 8; c <= 64; ++c) {
        if (c > 60 && c < 64) continue;
        int rem = 2 - int(p.used[c]) - h.f[c] - (c == 4 * p.level + 1 ? h.wild : 0);
        for (int j = 0; j < rem; ++j) pool.add(c, p.level);
    }
    // Check if ANY legal beat of m exists with len <= maxOther
    List replies;
    Generator11(pool, p.level, m).fill(replies);
    for (int i = 1; i < replies.count; ++i) {
        if (replies.a[i].len <= maxOther) return false;
    }
    return true;
}

// Fast exact 2-player endgame solver when p.finished == 2 and teams are split.
// Returns true if solved within node budget; fills winMask[i] = true iff moves.a[i] forces 3rd place.
struct EndgameSolver {
    static constexpr int TT_BITS = 16;
    static constexpr int TT_SIZE = 1 << TT_BITS;
    static constexpr int TT_MASK = TT_SIZE - 1;

    struct Entry {
        uint64_t key = 0;
        byte winner = 255;
    };

    std::vector<Entry> tt;
    int nodes = 0;
    int maxNodes = 60000;
    bool aborted = false;
    int level = 2;

    static inline uint64_t splitmix64(uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static inline uint64_t hashHand(const Hand &h, uint64_t salt) {
        uint64_t z = splitmix64(salt ^ (uint64_t(h.wild) << 8) ^ h.size);
        for (int c = 8; c <= 64; ++c) {
            if (h.f[c]) z ^= splitmix64((uint64_t(c) << 4) ^ h.f[c] ^ salt);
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
        List moves;
        Generator11(mine, level, p.target).fill(moves);

        // Immediate win check
        for (int i = 0; i < moves.count; ++i) {
            if (moves.a[i].len == mine.size) {
                slot.key = key;
                slot.winner = byte(actor);
                return actor;
            }
        }

        // Move ordering: try largest non-pass plays first, then bombs, then pass last
        int ord[512];
        for (int i = 0; i < moves.count; ++i) ord[i] = i;
        std::sort(ord, ord + moves.count, [&](int a, int b) {
            const Move &ma = moves.a[a], &mb = moves.a[b];
            int sa = ma.kind == PASS ? -100 : (ma.len * 10 + (ma.kind >= BOMB ? 5 : 0) + ma.high(level));
            int sb = mb.kind == PASS ? -100 : (mb.len * 10 + (mb.kind >= BOMB ? 5 : 0) + mb.high(level));
            return sa > sb;
        });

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
               int maxCards = 26, int nodeLimit = 60000) {
        if (p.finished != 2) return false;
        if ((p.order[0] ^ p.order[1]) == 2) return false;
        int total = p.counts[0] + p.counts[1] + p.counts[2] + p.counts[3];
        if (total > maxCards) return false;

        int s0 = p.seat, s1 = -1;
        for (int s = 0; s < 4; ++s) {
            if (s != s0 && p.counts[s] > 0) { s1 = s; break; }
        }
        if (s1 < 0) return false;

        // Reconstruct opponent's exact hand deterministically from public ledger!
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

} // namespace v11
