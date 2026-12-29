// Offline GD108-v1 replay. The row index is part of the policy's input, so keep
// projects/guandan/cards.py's iteration order, even for equivalent declarations.
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {
using std::uint8_t;

// Wire order from benchmarks/guandan/frontier/external.py, not cards.KINDS.
enum Kind { Pass, Single, Pair, Triple, House, Pairs, Triples, Straight, Bomb, Flush, Kings };

struct Target {
    int wanted, tier, power;

    bool valid(int level) const {
        const bool ordinary = power >= 2 && power <= 15 && power != level;
        switch (wanted) {
        case -1: return tier == 0 && power == 0;
        case Single:
        case Pair: return tier == 0 && (ordinary || power == 16 || power == 17);
        case Triple:
        case House: return tier == 0 && ordinary;
        case Pairs: return tier == 0 && power >= 3 && power <= 14;
        case Triples: return tier == 0 && power >= 2 && power <= 14;
        case Straight: return tier == 0 && power >= 5 && power <= 14;
        case Bomb:
            // Only a non-level rank can reach nine or ten cards.
            return ordinary && (tier == 4 || tier == 5 || (tier >= 7 && tier <= 11))
                   && (power != 15 || tier <= 9);
        case Flush: return tier == 6 && power >= 5 && power <= 14;
        case Kings: return tier == 12 && power == 0;
        default: return false;
        }
    }

    bool wants(Kind kind) const { return wanted == -1 || wanted == kind; }
    bool beaten_by(int t, int p) const { return t > tier || (t == tier && p > power); }
};

struct Output {
    uint8_t* data;
    int capacity;
    int size = 0;

    bool emit(Kind kind, int rank, int pair, int count, const uint8_t* cards) {
        if (size == capacity) return false;
        uint8_t* row = data + 14 * size++;
        row[0] = kind;
        row[1] = static_cast<uint8_t>(rank);
        row[2] = static_cast<uint8_t>(pair);
        row[3] = static_cast<uint8_t>(count);
        // Parts are nearly sorted except for wilds, low aces and house pairs.
        uint8_t* dest = row + 4;
        for (int i = 0; i < count; ++i) {
            int j = i;
            while (j && dest[j - 1] > cards[i]) {
                dest[j] = dest[j - 1];
                --j;
            }
            dest[j] = cards[i];
        }
        std::fill(dest + count, dest + 10, 0);
        return true;
    }
};

struct Rank {
    uint8_t cards[8];
    int size = 0;
};

struct Part {
    uint8_t cards[3];
    uint8_t wilds;
};

struct Pool {
    // At most 16 natural triples, 10 pairs + wild, and 4 singles + two wilds.
    Part parts[30];
    int size = 0;
};

// First occurrence order of dict.fromkeys(combinations(sorted_cards, needed)).
// Skip equivalent choices at this depth only, retaining pairs of equal faces.
template<class Visit>
bool combinations(const Rank& rank, int start, int needed, uint8_t* dest, const Visit& visit) {
    if (!needed) return visit();
    for (int i = start; i <= rank.size - needed; ++i) {
        if (i > start && rank.cards[i] == rank.cards[i - 1]) continue;
        *dest = rank.cards[i];
        if (!combinations(rank, i + 1, needed - 1, dest + 1, visit)) return false;
    }
    return true;
}

template<class Visit>
bool groups(const Rank& rank, int count, int wilds, uint8_t heart, const Visit& visit) {
    uint8_t cards[10];
    for (int used = std::max(0, count - rank.size); used <= std::min(count, wilds); ++used) {
        const int needed = count - used;
        std::fill(cards + needed, cards + count, heart);
        if (!combinations(rank, 0, needed, cards, [&] { return visit(cards, used); })) return false;
    }
    return true;
}

struct Run {
    Output& out;
    Kind kind;
    int copies, length, high, wilds;
    bool plain, flush;
    const Pool* pools[5];
    uint8_t cards[6];

    // Python product varies the rightmost rank fastest. Prune infeasible
    // prefixes without reordering, especially when only flushes can answer.
    bool product(int depth, int used, unsigned suits) {
        if (depth == length) {
            if (kind == Straight && std::has_single_bit(suits)) {
                if (flush && !out.emit(Flush, high, 0, 5, cards)) return false;
                if (!used) return true;
            }
            return !plain || out.emit(kind, high, 0, copies * length, cards);
        }
        const Pool& pool = *pools[depth];
        for (int i = 0; i < pool.size; ++i) {
            const Part& part = pool.parts[i];
            if (used + part.wilds > wilds) break;  // pools use nondecreasing wild counts
            unsigned next = suits;
            if (kind == Straight && !part.wilds) {
                next |= 1u << (part.cards[0] % 4);
                if (!plain && !std::has_single_bit(next)) continue;
            }
            std::copy_n(part.cards, copies, cards + depth * copies);
            if (!product(depth + 1, used + part.wilds, next)) return false;
        }
        return true;
    }
};

bool runs(Output& out, Target target, Kind kind, int copies, int length, int wilds,
          const Pool* groups) {
    for (int high = length; high <= 14; ++high) {
        const bool plain = target.wants(kind) && high > target.power;
        const bool flush = kind == Straight && target.beaten_by(6, high);
        if (!plain && !flush) continue;
        Run run{out, kind, copies, length, high, wilds, plain, flush, {}, {}};
        int i = 0;
        for (; i < length; ++i) {
            const int rank = high - length + 1 + i;
            run.pools[i] = &groups[rank == 1 ? 14 : rank];
            if (!run.pools[i]->size) break;
        }
        if (i == length && !run.product(0, 0, 0)) return false;
    }
    return true;
}

int rank_power(int rank, int level) {
    return rank > 14 ? rank + 1 : rank == level ? 15 : rank;
}

bool houses(Output& out, Target target, int level, int wilds, const Pool* pairs,
            const Pool* triples) {
    for (int r = 2; r <= 14; ++r) {
        if (rank_power(r, level) <= target.power) continue;
        for (int i = 0; i < triples[r].size; ++i) {
            const Part& triple = triples[r].parts[i];
            uint8_t cards[5];
            std::memcpy(cards, triple.cards, 3);
            for (int p = 2; p <= 16; ++p) {
                if (r == p) continue;
                for (int j = 0; j < pairs[p].size; ++j) {
                    const Part& pair = pairs[p].parts[j];
                    if (triple.wilds + pair.wilds > wilds) break;
                    std::memcpy(cards + 3, pair.cards, 2);
                    if (!out.emit(House, r, p, 5, cards)) return false;
                }
            }
        }
    }
    return true;
}
}  // namespace

// capacity counts 14-byte rows. Ignore all rows on error (-1 invalid arguments,
// -2 insufficient space). Null pointers are allowed only for zero-length spans.
extern "C" int gd_moves_v1(const std::uint8_t* hand, std::size_t n, int level, int wanted,
                           int tier, int power, std::uint8_t* out, std::size_t capacity) noexcept {
    const Target target{wanted, tier, power};
    if (n > 27 || (n && !hand) || capacity > 4096 || (capacity && !out)
        || level < 2 || level > 14 || !target.valid(level)) return -1;
    if (!n) return 0;

    const auto heart = static_cast<uint8_t>(4 * level + 1);
    Rank natural[17];
    uint8_t singles[27];
    int unique = 0, wilds = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const uint8_t c = hand[i];
        if (c < 8 || (c > 60 && c != 64) || (i && c < hand[i - 1])
            || (i >= 2 && c == hand[i - 2])) return -1;
        if (!i || c != hand[i - 1]) singles[unique++] = c;
        if (c == heart) ++wilds;
        else {
            Rank& rank = natural[c / 4];
            rank.cards[rank.size++] = c;
        }
    }

    Output rows{out, static_cast<int>(capacity)};
    if (wanted != -1 && !rows.emit(Pass, 0, 0, 0, nullptr)) return -2;
    if (wanted == Kings) return rows.size;
    if (target.wants(Single)) {
        for (int i = 0; i < unique; ++i) {
            const int rank = singles[i] / 4;
            if (rank_power(rank, level) > target.power && !rows.emit(Single, rank, 0, 1, singles + i))
                return -2;
        }
    }

    const bool house = n >= 5 && target.wants(House);
    const bool straight = n >= 5 && tier <= 6;
    const bool pairs = n >= 6 && target.wants(Pairs);
    const bool triples = n >= 6 && target.wants(Triples);
    Pool pools[3][17];  // indexed by copies - 1, then rank
    for (int r = 2; r <= 16; ++r) {
        const Rank& rank = natural[r];
        const int nw = r < 15 ? wilds : 0;
        const int available = rank.size + nw;
        const int high = rank_power(r, level);
        for (int k = 4; k <= available; ++k) {
            if (!target.beaten_by(k + (k >= 6), high)) continue;
            if (!groups(rank, k, nw, heart, [&](const uint8_t* cards, int) {
                return rows.emit(Bomb, r, 0, k, cards);
            })) return -2;
        }
        for (int k = 1; k <= std::min(3, available); ++k) {
            const Kind kind = static_cast<Kind>(k);  // single, pair, triple
            const bool emit = k > 1 && target.wants(kind) && high > target.power;
            const bool keep = k == 1 ? straight : house || (k == 2 ? pairs : triples);
            if (!emit && !keep) continue;
            Pool& pool = pools[k - 1][r];
            if (!groups(rank, k, nw, heart, [&](const uint8_t* cards, int used) {
                if (keep) {
                    Part& part = pool.parts[pool.size++];
                    part.wilds = static_cast<uint8_t>(used);
                    std::copy_n(cards, k, part.cards);
                }
                return !emit || rows.emit(kind, r, 0, k, cards);
            })) return -2;
        }
    }
    if (natural[15].size == 2 && natural[16].size == 2) {
        constexpr uint8_t kings[] = {60, 60, 64, 64};
        if (!rows.emit(Kings, 0, 0, 4, kings)) return -2;
    }
    if (house && !houses(rows, target, level, wilds, pools[1], pools[2])) return -2;
    if (straight && !runs(rows, target, Straight, 1, 5, wilds, pools[0])) return -2;
    if (pairs && !runs(rows, target, Pairs, 2, 3, wilds, pools[1])) return -2;
    if (triples && !runs(rows, target, Triples, 3, 2, wilds, pools[2])) return -2;
    return rows.size;
}
