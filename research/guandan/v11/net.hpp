// V11-Net: 560-dim explicit-card + ledger + tactical + V10-forecast Residual MLP.
// Trained by Expert Iteration from V11-Search self-play (multi-world utility + policy + outcomes).
#pragma once
#include "wide_v10.hpp"

namespace v11 {
using namespace gd;

constexpr int N11_DIMS = 560;
constexpr int N11_H1 = 192;
constexpr int N11_H2 = 112;
constexpr int N11_OUT = 12; // [0..5]=net6, [6..9]=first4, [10]=searchUtil, [11]=searchLogit

struct V11Input {
    float x[N11_DIMS] = {};
};

struct V11Output {
    float netProb[6];
    float firstProb[4];
    float searchUtil;
    float searchLogit;
    float expectedNet() const {
        return 3.f * (netProb[5] - netProb[0])
             + 2.f * (netProb[4] - netProb[1])
             + (netProb[3] - netProb[2]);
    }
    float expectedWin() const {
        float team = firstProb[0] + firstProb[2] - firstProb[1] - firstProb[3];
        float fromNet = netProb[5] + netProb[4] + netProb[3] - netProb[2] - netProb[1] - netProb[0];
        return 0.5f * (team + fromNet);
    }
    float combinedUtility(float winBonus = 1.0f) const {
        return expectedNet() + winBonus * expectedWin();
    }
};

struct V11Net {
    float w1[N11_DIMS][N11_H1];
    float b1[N11_H1];
    float wr[N11_H1][N11_H1];
    float br[N11_H1];
    float w2[N11_H1][N11_H2];
    float b2[N11_H2];
    float w3[N11_H2][N11_OUT];
    float b3[N11_OUT];

    void forward(const V11Input &in, V11Output &out) const {
        alignas(32) float h1[N11_H1];
        alignas(32) float hr[N11_H1];
        alignas(32) float h2[N11_H2];
        alignas(32) float y[N11_OUT];
        ReturnModel::layer(in.x, w1, b1, h1, true);
        ReturnModel::layer(h1, wr, br, hr, true);
        for (int i = 0; i < N11_H1; ++i) hr[i] += h1[i]; // residual skip
        ReturnModel::layer(hr, w2, b2, h2, true);
        ReturnModel::layer(h2, w3, b3, y, false);

        std::copy_n(y, 6, out.netProb);
        ten::normalize(out.netProb, 6);
        std::copy_n(y + 6, 4, out.firstProb);
        ten::normalize(out.firstProb, 4);
        out.searchUtil = y[10];
        out.searchLogit = y[11];
    }
};

constexpr int N11_PARAMS =
    N11_DIMS * N11_H1 + N11_H1 +
    N11_H1 * N11_H1 + N11_H1 +
    N11_H1 * N11_H2 + N11_H2 +
    N11_H2 * N11_OUT + N11_OUT;
static_assert(sizeof(V11Net) == N11_PARAMS * sizeof(float));

// Encode the full 560-dim feature vector for candidate index `k` inside WideChoices `w`.
// Uses precomputed FastPolicy logits/stateVal and exact card counts.
inline void encodeV11(const Public &p, const Hand &h, const student::Recent &recent,
                      const Ledger &led, const ten::Outside &o, const WideChoices &w,
                      int k, const float *fastLogits, float fastBestLogit, float fastStateVal,
                      float bestV10Margin, V11Input &out) {
    // 0..431: Full V10 432-dim features (via WideChoices helper replicated cleanly)
    out = {};
    float *x = out.x;
    std::copy_n(w.features[k].x, 288, x);

    const Move &m = w[k];
    const Move &t = m.kind ? m : p.target;
    const Move &vb = w[w.v9Best];
    const int level = p.level, s = p.seat, kind = t.kind, high = t.high(level);
    Hand left = h;
    left.play(m, level);

    double maxV9 = w.v9Score[w.v9Best], runner = -100.0, passScore = -100.0;
    for (int i = 0; i < w.n; ++i) {
        if (i != w.v9Best) runner = std::max(runner, w.v9Score[i]);
        if (!w[i].kind) passScore = w.v9Score[i];
    }
    double d = maxV9 - w.v9Score[k];
    x[288] = float(w.v9Score[k] * 0.25);
    x[289] = float(maxV9 * 0.25);
    x[290] = float(std::min(5.0, d) * 0.5);
    x[291] = float(w.v9Best == k);
    x[292] = float(std::min(4.0, maxV9 - runner) * 0.5);
    x[293] = std::min(8, w.n) / 8.f;
    x[294] = float(passScore > -99.0);
    x[295] = float(std::min(4.0, maxV9 - passScore) * 0.5);
    x[296] = float(vb.kind >= BOMB);
    x[297] = float(vb.kind == PASS);
    x[298] = vb.len * 0.2f;
    x[299] = vb.high(level) / 17.f;
    x[300] = float(vb.kind == kind);
    x[301] = float(vb.kind == SINGLE);
    x[302] = float(vb.kind == PAIR);
    x[303] = float(m.kind && m.len == vb.len);
    ten::shape(x + 304, left, m, level, o);

    int marks = 0, ng = 0, powerful = 0, flushes = 0, largest = 0, least = 20;
    int need = kind == HOUSE ? 3 : kind;
    bool standard = false, bomb = false;
    int strongest = 0;
    for (int r = 2; r <= 16; ++r) {
        int a = o.n[r] + (r < 15 ? o.wild : 0), u = power(r, level);
        if (r <= 14) {
            largest = std::max(largest, a);
            if (a >= 4) {
                Move group{BOMB, byte(r), 0, byte(a)};
                if (group.beats(t, level)) {
                    ++powerful;
                    bomb = true;
                    int minimum = 4;
                    for (; minimum < a; ++minimum)
                        if (Move{BOMB, byte(r), 0, byte(minimum)}.beats(t, level)) break;
                    least = std::min(least, minimum);
                }
            }
        }
        if (u <= high) continue;
        marks += o.n[r] + (r == level ? o.wild : 0);
        if (a >= need && need >= 1 && need <= 3) {
            standard = true;
            ++ng;
            strongest = std::max(strongest, a);
        }
    }
    if (kind == SINGLE) standard = marks > 0;
    if (kind >= STRAIGHT && kind <= PLATE) {
        int per = kind - STRAIGHT + 1, extent = per == 1 ? 5 : 6 / per;
        for (int e = high + 1; e <= 14; ++e) {
            int missing = 0;
            for (unsigned mask = run(e, extent); mask; mask &= mask - 1)
                missing += std::max(0, per - o.n[first(mask)]);
            if (missing <= o.wild) { ++ng; standard = true; }
        }
    }
    for (int j = 0; j < 4; ++j) {
        for (int e = 5; e <= 14; ++e) {
            if (pop(o.suits[j] & run(e, 5)) + o.wild < 5) continue;
            if (Move{FLUSH, byte(e), 0, 5}.beats(t, level)) {
                bomb = true;
                ++flushes;
                least = std::min(least, 5);
            }
        }
    }
    if (o.n[15] + o.n[16] == 4 && kind != KINGS) { bomb = true; least = std::min(least, 4); }
    x[336] = marks * 0.04f;
    x[337] = ng * 0.12f;
    x[338] = powerful * 0.1f;
    x[339] = flushes * 0.04f;
    x[340] = largest * 0.125f;
    x[341] = strongest * 0.125f;
    x[342] = standard;
    x[343] = bomb;
    x[344] = !standard && !bomb;
    x[345] = least <= 4;
    x[346] = least == 5;
    x[347] = least >= 6 && bomb;
    x[348] = o.maximum / 17.f;
    x[349] = o.highPair / 17.f;
    x[350] = o.highTriple / 17.f;
    x[351] = o.wild == 0;
    x[352] = o.total / 81.f;
    x[353] = high / 17.f;
    x[354] = t.len / 8.f;
    x[355] = t.tier() / 10.f;
    x[356] = (o.maximum - high) / 17.f;
    x[357] = (o.highPair - high) / 17.f;
    x[358] = m.kind && x[109] && !standard && !bomb;
    x[359] = m.kind && x[109] && !standard;
    x[360] = p.leader == (s ^ 2) && p.counts[s ^ 2] == 0;
    x[361] = p.leader < 4 && p.counts[p.leader] == 0 && p.leader != (s ^ 2);
    x[362] = m.kind && m.kind >= BOMB && p.leader == (s ^ 2);
    x[363] = !m.kind && x[179];
    x[364] = !m.kind && p.leader != (s ^ 2);
    x[365] = p.finished == 1 && p.order[0] == (s ^ 2);
    x[366] = p.finished == 1 && p.order[0] != (s ^ 2);
    x[367] = p.finished == 2;
    int firstLive = 0;
    for (int j = 1; j <= 3; ++j) {
        int seat = (s + j) & 3, count = p.counts[seat];
        if (!count) continue;
        if (!firstLive) firstLive = seat + 1;
        float *z = x + 368 + 20 * (j - 1);
        z[0] = count == 1;
        z[1] = count == 2;
        z[2] = count == t.len;
        z[3] = count < t.len;
        z[4] = count < least;
        z[5] = count == o.total;
        z[6] = standard && count >= t.len;
        z[7] = bomb && count >= least;
        z[8] = (z[6] || z[7]) && count == t.len;
        z[9] = firstLive == seat + 1;
        z[10] = p.leader == seat;
        z[11] = p.lastLead[seat] == SINGLE;
        z[12] = p.lastLead[seat] == PAIR;
        z[13] = p.lastLead[seat] >= BOMB;
        z[14] = p.shown[seat][level] * 0.25f;
        z[15] = (p.shown[seat][15] + p.shown[seat][16]) * 0.5f;
        int age = 0;
        for (auto e : recent.last) {
            ++age;
            if (e.seat != seat || (!e.kind && !e.against)) continue;
            float wt = 1.f / (1.f + 0.08f * age);
            if (!e.kind) {
                if ((e.ledBy ^ seat) == 2) z[16] += wt * 0.33f;
                else if (e.against == kind) z[17] = std::max(z[17], wt * (high - e.required) / 10.f);
            } else {
                if (e.against && (e.ledBy ^ seat) == 2) z[18] += wt * 0.5f;
                if (!e.against && e.length == t.len) z[19] = std::max(wt, z[19]);
            }
        }
    }
    bool threat = false, canCut = false;
    for (int j = 0; j < 3; j += 2) {
        float *z = x + 368 + 20 * j;
        threat |= bool(z[8]);
        canCut |= z[6] || z[7];
    }
    x[428] = threat;
    x[429] = canCut;
    x[430] = !canCut && m.kind && x[109];
    x[431] = !x[408 + 6] && !x[408 + 7] && x[388 + 8] && m.kind;

    // 432..447: Exact remaining hand rank counts (sorted by power relative to level!)
    // Index 0..12 = ordinary ranks mapped to power slot 0..12 (excluding level),
    // slot 13 = level natural cards, slot 14 = small joker, slot 15 = big joker?
    // Even cleaner: index by power(r, level) - 2 in [0..15] + wild at 447!
    // power(r, l) maps non-level 2..14 into 2..14 (with a hole at l), level -> 15, SJ -> 16, BJ -> 17.
    // Let's map strictly monotonically to 0..14:
    // non-level ranks in ascending order (12 ranks -> 0..11), level -> 12, SJ -> 13, BJ -> 14!
    auto powerSlot = [&](int r) -> int {
        if (r == 15) return 13;
        if (r == 16) return 14;
        if (r == level) return 12;
        return r < level ? (r - 2) : (r - 3); // 0..11
    };
    for (int r = 2; r <= 16; ++r) {
        int slot = powerSlot(r);
        float normHand = (r >= 15) ? 0.5f : 0.25f;
        float normPool = (r >= 15) ? 0.5f : 0.125f;
        x[432 + slot] = left.n[r] * normHand;
        x[448 + slot] = o.n[r] * normPool;
        for (int j = 0; j < 3; ++j) {
            int seat = (s + j + 1) & 3;
            x[464 + 15 * j + slot] = p.shown[seat][r] * normHand;
        }
    }
    x[447] = left.wild * 0.5f;
    x[463] = o.wild * 0.5f;

    // 509..532: Full-game Ledger signals (3 seats * 8 features)
    for (int j = 0; j < 3; ++j) {
        int seat = (s + j + 1) & 3;
        float *z = x + 509 + 8 * j;
        z[0] = led.passCeil[seat][SINGLE] ? (18 - led.passCeil[seat][SINGLE]) / 16.f : 0.f;
        z[1] = led.passCeil[seat][PAIR] ? (18 - led.passCeil[seat][PAIR]) / 16.f : 0.f;
        z[2] = led.passCeil[seat][HOUSE] ? (18 - led.passCeil[seat][HOUSE]) / 16.f : 0.f;
        z[3] = led.passCeil[seat][STRAIGHT] ? (18 - led.passCeil[seat][STRAIGHT]) / 16.f : 0.f;
        z[4] = led.passCeil[seat][BOMB] ? (220 - led.passCeil[seat][BOMB]) / 200.f : 0.f;
        z[5] = std::min(4, int(led.passUrgentNoBomb[seat])) * 0.25f;
        z[6] = std::min(4, int(led.bombsPlayed[seat])) * 0.25f;
        z[7] = std::min(8, int(led.leadsWon[seat])) * 0.125f;
    }

    // 533..544: FastPolicy + WideV10 forecast summaries
    float fl = fastLogits ? fastLogits[w.id[k]] : 0.f;
    const float *pr = w.forecast[k].prob;
    // Joint 3-bit masks: bit 0 = next (opp), bit 1 = mate, bit 2 = prev (opp)
    float oppReg = 0.f, oppBomb = 0.f, oppFin = 0.f, mateReg = 0.f;
    for (int mask = 0; mask < 8; ++mask) {
        if (mask & 5) {
            oppReg += pr[mask];
            oppBomb += pr[8 + mask];
            oppFin += pr[16 + mask];
        }
        if (mask & 2) mateReg += pr[mask];
    }
    x[533] = std::clamp(fl * 0.1f, -3.f, 3.f);
    x[534] = std::clamp((fl - fastBestLogit) * 0.2f, -3.f, 0.f);
    x[535] = float(fl >= fastBestLogit - 1e-5f);
    x[536] = std::clamp(fastStateVal * 0.25f, -1.5f, 1.5f);
    x[537] = std::clamp(w.v10Margin[k], -4.f, 4.f);
    x[538] = std::clamp(w.v10Margin[k] - bestV10Margin, -4.f, 0.f);
    x[539] = w.v10Net[k] * 0.25f;
    x[540] = w.v10Win[k];
    x[541] = float(k == w.best);
    x[542] = oppReg;
    x[543] = oppBomb;
    x[544] = oppFin;

    // 545..559: Critical Endgame / Anti-Double-Down / Wind-Pass tactical flags
    int e1 = p.counts[(s + 1) & 3], e2 = p.counts[(s + 3) & 3], ally = p.counts[s ^ 2];
    int foe = std::min(e1 ? e1 : 30, e2 ? e2 : 30);
    bool isLead = !p.target.kind;
    bool friendly = (p.leader == (s ^ 2));
    Shape s2 = profile(left, level);

    x[545] = isGuaranteedExit(p, h, m);
    x[546] = (isLead && (e1 == 1 || e2 == 1) && m.kind == SINGLE && high < o.maximum);
    x[547] = (isLead && (e1 == 2 || e2 == 2) && m.kind == PAIR && high < o.highPair);
    x[548] = (isLead && ally == 1 && e1 != 1 && e2 != 1 && m.kind == SINGLE);
    x[549] = (isLead && ally == 2 && e1 != 2 && e2 != 2 && m.kind == PAIR);
    x[550] = (!m.kind && p.target.kind && !friendly && p.counts[p.leader] == 0);
    x[551] = (!m.kind && p.target.kind && friendly && p.counts[p.leader] == 0);
    x[552] = (m.kind >= BOMB && !isLead && !friendly && foe <= 5);
    x[553] = (p.finished == 1 && p.order[0] == (s ^ 2) && m.kind > PASS);
    x[554] = (p.finished == 1 && p.order[0] != (s ^ 2) && m.kind >= BOMB);
    x[555] = (isLead && m.kind > PASS && m.kind < BOMB && !standard);
    x[556] = s2.last;
    x[557] = (s2.rounds <= 2);
    x[558] = (s2.bombs >= s2.rounds);
    x[559] = mateReg;
}

} // namespace v11
