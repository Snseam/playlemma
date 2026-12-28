// PP45 root scores only. Input comes from the original public View and converter.
#include <chalkstub/positive_mlp.hpp>
#include "../../projects/pp45/challenge/encode.hpp"

namespace {
using MLP = chalkstub::PositiveMLP<D, 128, 64, 32>;
static_assert(D == 384 && MLP::parameter_count == 59649);

bool valid(const Move& m) {
    return m.kind >= SINGLE && m.kind <= FOUR && m.rank >= 0 && m.rank < 13 &&
           m.n >= 1 && m.n <= 15 && m.k >= 1 && m.k <= 12;
}

bool subset(H cards, H hand) {
    if (cards >> 39) return false;
    for (int r = 0; r < 13; ++r)
        if (cnt(cards, r) > cnt(hand, r)) return false;
    return true;
}
}  // namespace

extern "C" int pp45_root_v1(const float* weights, int length, H hand, H pool, int enemy,
                            const Move* last, const int* pass, const Move* actions,
                            int count, double* out) {
    if (!weights || length != 59649 || !last || !pass || !actions || !out ||
        count < 1 || count > 4096 || enemy < 1 || enemy > 15 ||
        !subset(hand, DECK) || !subset(pool, DECK - hand) || sizeH(hand) > 15 ||
        (last->kind != NONE && !valid(*last))) return -1;
    Pass his;
    for (int i = 0; i < 8; ++i) {
        if (pass[i] < 0 || pass[i] > 13) return -1;
        his[i] = pass[i];
    }
    for (int i = 0; i < count; ++i) {
        const auto& m = actions[i];
        if (!valid(m) || !subset(m.cards, hand) || sizeH(m.cards) != m.n) return -1;
        float x[D]{};
        encode(x, hand, pool, enemy, *last, his, m);
        out[i] = MLP::score(x, weights);
        if (!std::isfinite(out[i])) return -1;
    }
    return count;
}
