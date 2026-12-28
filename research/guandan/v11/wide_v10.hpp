// Widened V10 evaluator built on Generator11 with zero PASS/bomb/lead-kind blindness.
// Preserves exact V9 and V10 frozen weights; only fixes candidate filtering and move generation.
#pragma once
#include "endgame.hpp"

namespace v11 {
using namespace gd;

constexpr int MAX_WIDE = 16;

struct WideChoices {
    List moves;
    int id[MAX_WIDE] = {};
    int n = 0;
    int best = 0;
    int v9Best = 0;
    student::Features features[MAX_WIDE];
    double v9Score[MAX_WIDE] = {};
    float v10Value[MAX_WIDE] = {};
    float v10Margin[MAX_WIDE] = {};
    float v10Net[MAX_WIDE] = {};
    float v10Win[MAX_WIDE] = {};
    float v8Prior[MAX_WIDE] = {};
    ten::Prediction forecast[MAX_WIDE];

    const Move &operator[](int i) const { return moves.a[id[i]]; }

    // Evaluate widened candidates using frozen V9 + V10 weights.
    // Optionally uses FastNet logits to enrich candidate recall!
    void evaluate(const ten::Prior &prior, const ten::Trained *v10nets,
                  const ten::Settings &cfg, const Public &p, const Hand &h,
                  const student::Recent &recent, const Ledger *led = nullptr,
                  const FastNet *fast = nullptr) {
        Generator11(h, p.level, p.target).fill(moves);
        Scores base;
        int fastIdx = base.eval(moves, prior.first.actor, p, h);
        n = 1;
        id[0] = fastIdx;
        v9Score[0] = 0.0;
        v10Value[0] = 0.f;
        v10Margin[0] = 0.f;
        v10Net[0] = 0.f;
        v10Win[0] = 0.f;
        v8Prior[0] = 0.f;
        best = v9Best = 0;
        if (base.n <= 1) return;

        std::vector<Row> basic(base.n);
        float qval[512], v8p[512];
        int ranking[512];
        for (int i = 0; i < base.n; ++i) {
            basic[i] = describe(p, h, moves, base, i);
            float pr[6];
            qval[i] = prior.first.value.predict(basic[i], pr);
            v8p[i] = base.logit[i] + 10.f * qval[i];
            ranking[i] = i;
        }
        std::sort(ranking, ranking + base.n, [&](int a, int b) {
            return v8p[a] != v8p[b] ? v8p[a] > v8p[b] : a < b;
        });

        float fastLogits[512];
        int fastRank[512];
        bool hasFast = (fast != nullptr && led != nullptr);
        if (hasFast) {
            fastEval(*fast, p, h, *led, moves, fastLogits, nullptr);
            for (int i = 0; i < base.n; ++i) fastRank[i] = i;
            std::sort(fastRank, fastRank + base.n, [&](int a, int b) {
                return fastLogits[a] != fastLogits[b] ? fastLogits[a] > fastLogits[b] : a < b;
            });
        }

        const int v8Best = ranking[0];
        const int remaining = p.counts[0] + p.counts[1] + p.counts[2] + p.counts[3];
        const int cap = remaining > 70 ? 12 : remaining > 42 ? 14 : MAX_WIDE;
        const float limit = remaining > 70 ? 22.f : remaining > 40 ? 28.f : 42.f;

        n = 0;
        auto add = [&](int i, bool force) {
            if (n >= cap) return;
            if (!force && v8p[v8Best] - v8p[i] > limit) return;
            const Move &m = moves.a[i];
            for (int j = 0; j < n; ++j) {
                const Move &f = moves.a[id[j]];
                if (m.kind == f.kind && m.rank == f.rank && m.len == f.len && m.pair == f.pair)
                    return;
            }
            id[n++] = i;
        };

        // 1. Always include V8 top & FastPolicy top (if available)
        add(v8Best, true);
        if (hasFast) {
            add(fastRank[0], true);
            if (base.n > 1) add(fastRank[1], true);
            if (base.n > 2) add(fastRank[2], true);
        }

        // 2. When following: NEVER drop PASS, best non-bomb follow, or top 2 distinct bombs!
        if (p.target.kind) {
            add(0, true); // PASS is ALWAYS evaluated!
            // Best non-bomb follow
            for (int j = 0; j < base.n; ++j) {
                if (moves.a[ranking[j]].kind > PASS && moves.a[ranking[j]].kind < BOMB) {
                    add(ranking[j], true);
                    break;
                }
            }
            // Top 2 bombs (highest-prior bomb + smallest-tier winning bomb)
            int bombsAdded = 0;
            for (int j = 0; j < base.n && bombsAdded < 2; ++j) {
                if (moves.a[ranking[j]].kind >= BOMB) {
                    int prevN = n;
                    add(ranking[j], true);
                    if (n > prevN) ++bombsAdded;
                }
            }
        } else {
            // 3. When leading: include best move of EACH available non-bomb kind!
            bool seenKind[11] = {};
            for (int j = 0; j < base.n && n < cap; ++j) {
                int idx = ranking[j];
                int k = moves.a[idx].kind;
                if (k >= SINGLE && k <= PLATE && !seenKind[k]) {
                    seenKind[k] = true;
                    add(idx, v8p[v8Best] - v8p[idx] <= limit + 8.f);
                }
            }
        }

        // 4. Fill remaining slots interleaving FastPolicy rank and V8 prior rank
        if (hasFast) {
            for (int j = 0; j < base.n && n < cap; ++j) {
                if (fastLogits[fastRank[0]] - fastLogits[fastRank[j]] <= 6.f)
                    add(fastRank[j], true);
                add(ranking[j], false);
            }
        } else {
            for (int j = 1; j < base.n && n < cap; ++j) add(ranking[j], false);
        }

        if (n == 1) return;

        // Score all n widened candidates with frozen V9 dual-net
        student::Context ctx(p, h, recent);
        const float *w = prior.first.weights;
        v9Best = 0;
        for (int k = 0; k < n; ++k) {
            int i = id[k];
            v8Prior[k] = v8p[i];
            features[k] = ctx.encode(moves, base, i, basic[i], qval[i], v8p[i] - v8p[v8Best], i == v8Best);
            float y1[3], y2[3];
            prior.first.net.forward(features[k], y1);
            prior.second.forward(features[k], y2);
            float win1 = 2.f / (1.f + std::exp(-y1[2])) - 1.f;
            float win2 = 2.f / (1.f + std::exp(-y2[2])) - 1.f;
            float s1 = w[0] * y1[0] + w[1] * base.logit[i] + w[2] * qval[i]
                     + w[3] * (y1[1] + 0.12f * v8p[i]) + w[4] * win1;
            float s2 = w[0] * y2[0] + w[1] * base.logit[i] + w[2] * qval[i]
                     + w[3] * (y2[1] + 0.12f * v8p[i]) + w[4] * win2;
            v9Score[k] = 0.5 * (double(s1) + double(s2));
            if (v9Score[k] > v9Score[v9Best]) v9Best = k;
        }

        // Now score all n widened candidates with frozen V10 dual-net!
        ten::Outside o(p, h);
        // Build V10-compatible input using the exact same feature layout as v10/encode.hpp
        double maxV9 = v9Score[v9Best], runner = -100.0, passScore = -100.0;
        for (int i = 0; i < n; ++i) {
            if (i != v9Best) runner = std::max(runner, v9Score[i]);
            if (!moves.a[id[i]].kind) passScore = v9Score[i];
        }
        float pred[MAX_WIDE][2];
        for (int k = 0; k < n; ++k) {
            ten::Input row;
            encodeWide(p, h, recent, o, k, maxV9, runner, passScore, row);
            forecast[k] = {};
            for (int j = 0; j < 2; ++j) {
                ten::Prediction z;
                v10nets[j].forward(row, z);
                pred[k][j] = ten::value(z, cfg.bonus);
                for (int c = 0; c < ten::OUTPUTS; ++c) forecast[k].prob[c] += 0.5f * z.prob[c];
            }
            const float *pr = forecast[k].prob;
            v10Net[k] = 3.f * (pr[37] - pr[32]) + 2.f * (pr[36] - pr[33]) + (pr[35] - pr[34]);
            float team = pr[28] + pr[30] - pr[29] - pr[31];
            float winEv = pr[37] + pr[36] + pr[35] - pr[34] - pr[33] - pr[32];
            v10Win[k] = 0.5f * (team + winEv);
            v10Value[k] = 0.5f * (pred[k][0] + pred[k][1]);
        }

        best = v9Best;
        v10Margin[v9Best] = 0.f;
        for (int k = 0; k < n; ++k) {
            if (k == v9Best) continue;
            float d0 = pred[k][0] - pred[v9Best][0];
            float d1 = pred[k][1] - pred[v9Best][1];
            v10Margin[k] = 0.5f * (d0 + d1) - cfg.disagreement * std::abs(d0 - d1)
                         + cfg.anchor * float(v9Score[k] - v9Score[v9Best]) - cfg.minimum;
            if (v10Margin[k] > v10Margin[best]) best = k;
        }
    }

private:
    void encodeWide(const Public &p, const Hand &hand, const student::Recent &trail,
                    const ten::Outside &o, int choice, double maxV9, double runner,
                    double passScore, ten::Input &row) const {
        float *x = row.x;
        std::copy_n(features[choice].x, 288, x);
        const Move &m = moves.a[id[choice]];
        const Move &t = m.kind ? m : p.target;
        const Move &vb = moves.a[id[v9Best]];
        const int level = p.level, s = p.seat, k = t.kind, high = t.high(level);
        Hand left = hand;
        left.play(m, level);
        double d = maxV9 - v9Score[choice];
        x[288] = float(v9Score[choice] * 0.25);
        x[289] = float(maxV9 * 0.25);
        x[290] = float(std::min(5.0, d) * 0.5);
        x[291] = float(v9Best == choice);
        x[292] = float(std::min(4.0, maxV9 - runner) * 0.5);
        x[293] = std::min(8, n) / 8.f; // stay in V10 training range [0, 1]
        x[294] = float(passScore > -99.0);
        x[295] = float(std::min(4.0, maxV9 - passScore) * 0.5);
        x[296] = float(vb.kind >= BOMB);
        x[297] = float(vb.kind == PASS);
        x[298] = vb.len * 0.2f;
        x[299] = vb.high(level) / 17.f;
        x[300] = float(vb.kind == k);
        x[301] = float(vb.kind == SINGLE);
        x[302] = float(vb.kind == PAIR);
        x[303] = float(m.kind && m.len == vb.len);
        ten::shape(x + 304, left, m, level, o);

        int marks = 0, ng = 0, powerful = 0, flushes = 0, largest = 0, least = 20;
        int need = k == HOUSE ? 3 : k;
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
        if (k == SINGLE) standard = marks > 0;
        if (k >= STRAIGHT && k <= PLATE) {
            int per = k - STRAIGHT + 1, extent = per == 1 ? 5 : 6 / per;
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
        if (o.n[15] + o.n[16] == 4 && k != KINGS) { bomb = true; least = std::min(least, 4); }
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
            for (auto e : trail.last) {
                ++age;
                if (e.seat != seat || (!e.kind && !e.against)) continue;
                float w = 1.f / (1.f + 0.08f * age);
                if (!e.kind) {
                    if ((e.ledBy ^ seat) == 2) z[16] += w * 0.33f;
                    else if (e.against == k) z[17] = std::max(z[17], w * (high - e.required) / 10.f);
                } else {
                    if (e.against && (e.ledBy ^ seat) == 2) z[18] += w * 0.5f;
                    if (!e.against && e.length == t.len) z[19] = std::max(w, z[19]);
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
    }
};

} // namespace v11
