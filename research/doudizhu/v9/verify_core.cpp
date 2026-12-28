// Verification binding for engines/doudizhu/ddz_core.hpp against Python rules.py.
#include "../../../engines/doudizhu/ddz_core.hpp"

extern "C" {

int cpp_gen_legal(const uint8_t* hand_cnt, int has_target,
                  uint8_t t_kind, int8_t t_rank, uint8_t t_len, const uint8_t* t_cnt,
                  uint8_t* out_kind, int8_t* out_rank, uint8_t* out_len, uint8_t* out_cnt) {
    ddz::Hand h;
    std::memcpy(h.c, hand_cnt, 15);
    ddz::Move tgt = ddz::make_pass();
    if (has_target) {
        tgt.kind = t_kind;
        tgt.rank = t_rank;
        tgt.len = t_len;
        std::memcpy(tgt.c, t_cnt, 15);
    }
    std::vector<ddz::Move> moves;
    moves.reserve(256);
    ddz::gen_legal(h, has_target ? &tgt : nullptr, moves);
    int n = static_cast<int>(moves.size());
    for (int i = 0; i < n; ++i) {
        out_kind[i] = moves[i].kind;
        out_rank[i] = moves[i].rank;
        out_len[i] = moves[i].len;
        std::memcpy(out_cnt + 15 * i, moves[i].c, 15);
    }
    return n;
}

int cpp_min_leads(const uint8_t* hand_cnt) {
    thread_local ddz::MinLeadsCache cache;
    ddz::Hand h;
    std::memcpy(h.c, hand_cnt, 15);
    return cache.eval(h);
}

}
