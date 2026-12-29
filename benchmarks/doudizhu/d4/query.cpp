// The only non-public inputs are simulated allocations from a public observation.
// Build against the separate, pinned V9 sources described by v9-inputs.json.
#include "../../../engines/doudizhu/ddz_v9.cpp"

namespace {
ddz::Move unpack(const int8_t* p) {
    ddz::Move m;
    m.kind = p[1];
    m.rank = p[2];
    m.len = p[3];
    m.run = p[4];
    std::memcpy(m.c, p + 5, 15);
    return m;
}

bool same(const ddz::Move& a, const ddz::Move& b) {
    return a.kind == b.kind && a.len == b.len && (!b.len || a.rank == b.rank) &&
           std::memcmp(a.c, b.c, 15) == 0;
}
}

extern "C" int query(const int* meta, const uint8_t* cards, int size, const int8_t* history,
                     int k, const int8_t* options, int n, const uint8_t* samples,
                     int budget, int* scores, int* exact) {
    using namespace ddz;
    if (!g_weights.loaded || size < 1 || size > 180 || k < 1 || k > 512 || n < 1 || n > 512)
        return -1;
    const int seat = meta[0], landlord = meta[1], bid = meta[2];
    if (seat < 0 || seat > 2 || landlord < 0 || landlord > 2 || bid < 1 || bid > 3)
        return -2;
    const int a = (seat + 1) % 3, b = (seat + 2) % 3;
    Hand hand, bottom;
    std::memcpy(hand.c, cards, 15);
    std::memcpy(bottom.c, cards + 15, 15);
    std::vector<Move> hist(size);
    std::vector<int> who(size);
    for (int i = 0; i < size; ++i) {
        who[i] = history[20 * i];
        if (who[i] < 0 || who[i] > 2) return -3;
        hist[i] = unpack(history + 20 * i);
    }
    PublicState ps;
    ps.build(seat, hand, meta + 3, landlord, bottom, bid, size, who.data(), hist.data());
    std::vector<Move> legal;
    gen_legal(hand, ps.target.kind == MK_PASS ? nullptr : &ps.target, legal);
    // Use the engine's own Move for every verified legal option. No assumption
    // about the relative order of C++ and platform action lists is necessary.
    std::vector<Move> moves(k);
    for (int j = 0; j < k; ++j) {
        const auto target = unpack(options + 20 * j);
        const auto it = std::find_if(legal.begin(), legal.end(),
                                     [&](const auto& m) { return same(m, target); });
        if (it == legal.end()) return -4;
        moves[j] = *it;
    }
    thread_local DoubleDummySolver solver;
    thread_local MinLeadsCache leads;
    GameState s;
    s.hands[seat] = ps.my_hand;
    s.bottom = ps.bottom;
    s.turn = seat;
    s.bid = bid;
    s.bidder = s.landlord = landlord;
    s.leader = ps.leader_rel < 0 ? -1 : (seat + ps.leader_rel) % 3;
    s.target = ps.target;
    s.first_bidder = ps.first_bidder;
    s.bombs = ps.bombs_total;
    for (int j = 0; j < 3; ++j) {
        const int absolute = (seat + j) % 3;
        s.counts[absolute] = ps.counts[j];
        s.play_turns[absolute] = ps.play_turns_rel[j];
        s.bid_hist[absolute] = ps.bid_rel[j];
    }
    for (int i = 0; i < n; ++i) {
        std::memcpy(s.hands[a].c, samples + 30 * i, 15);
        std::memcpy(s.hands[b].c, samples + 30 * i + 15, 15);
        int ca = 0, cb = 0;
        for (int r = 0; r < 15; ++r) {
            ca += s.hands[a].c[r];
            cb += s.hands[b].c[r];
            if (s.hands[a].c[r] + s.hands[b].c[r] != ps.unseen.c[r] ||
                s.hands[landlord].c[r] < ps.rem_bottom.c[r]) return -5;
        }
        if (ca != s.counts[a] || cb != s.counts[b]) return -6;
        for (int j = 0; j < k; ++j) {
            const int t = i * k + j;
            int net = 0;
            exact[t] = budget && solver.solve_after_move(s, moves[j], seat, budget, net);
            if (!exact[t]) {
                net = rollout_after_move(g_weights, ps, s, moves[j], seat, 72, leads, solver);
            }
            if (!net || net % (2 * bid)) return -7;
            scores[t] = net;
        }
    }
    return 0;
}
