// V11 Information-Set Search Engine:
// - Fixed Generator11 + Widened Candidate Pool (zero PASS/bomb/lead-kind blindness)
// - Exact C++ 2-player Endgame Solver + Proven +3 Double-Up Exit
// - Belief11 MLP MCMC Sampler over Hidden Card Allocations (independent chains)
// - Factorized FastPolicy Rollouts (with A/B toggle for V8 Actor)
// - Paired-CRN Search with Anti-Winners-Curse Guard & Late-Game Depth Focus
#include "wide_v10.hpp"

namespace v11 {
using namespace gd;

struct SearchConfig {
    int baseSamples = 48;       // Midgame worlds (early=base/2, late=2*base)
    float beta = 0.55f;         // Belief MCMC inverse temperature
    float priorWeight = 0.35f;  // Weight on neural prior margin difference
    float valueWeight = 0.20f;  // Weight on neural predicted utility difference
    float sePenalty = 0.28f;    // Standard error conservatism penalty (prevents winner's curse)
    float switchBias = 0.025f;  // Minimum advantage to override neural #1
    float winBonus = 1.0f;      // Utility = g + winBonus * sign(g)
    float skipGap = 2.0f;       // Early-exit prior gap when safe (<=0 disables)
    float leafBlend = 0.0f;     // Blend of truncated FastValue at leafPly (0 = pure full rollout)
    int leafPly = 16;           // Ply to evaluate FastValue if leafBlend > 0
    int maxPlies = 0;           // Hard truncation ply (0 = rollout to completion)
    int useEndgame = 1;         // 1 = enable exact 2-player EndgameSolver + +3 double-up check
    int chainLen = 3;           // Samples per MCMC chain (smaller = more independent chains)
    int useV8Rollout = 0;       // 0 = FastPolicy rollouts, 1 = V8 Actor rollouts (for A/B testing)
    int flatSearch = 1;         // 1 = evaluate all K candidates on all worlds (no premature pruning)
};

namespace {

inline bool resolved(const Public &p) {
    return p.finished == 3 || (p.finished == 2 && (p.order[0] ^ p.order[1]) == 2);
}

struct Allocation11 {
    Table world;
    float values[4] = {};
    byte cards[4][27] = {};
    int active[3] = {};
    int n = 0;

    static inline float seatScore(const Log &log, const Ledger &led, const Public &p,
                                  int s, const Hand &h, const BeliefNet &belief) {
        float feat[BF];
        beliefFeatures(log, led, p, h, s, feat);
        return belief.eval(feat);
    }

    Allocation11(Table t, const Log &log, const Ledger &led, const BeliefNet &belief) : world(t) {
        for (int s = 0; s < 4; ++s) {
            if (s != t.pub.seat && t.pub.counts[s]) {
                active[n++] = s;
                t.hands[s].unpack(cards[s], t.pub.level);
                values[s] = seatScore(log, led, world.pub, s, t.hands[s], belief);
            }
        }
    }

    void shuffle(const Log &log, const Ledger &led, const BeliefNet &belief,
                 Random &rng, int steps, float beta) {
        int l = world.pub.level;
        if (n < 2 || beta <= 0.f) return;
        for (int k = 0; k < steps; ++k) {
            int a = rng.pick(n);
            int b = (a + 1 + rng.pick(n - 1)) % n;
            int s = active[a], t = active[b];
            byte &u = cards[s][rng.pick(world.pub.counts[s])];
            byte &v = cards[t][rng.pick(world.pub.counts[t])];
            if (u == v) continue;
            Hand left = world.hands[s], right = world.hands[t];
            left.remove(u, l); right.remove(v, l);
            left.add(v, l);    right.add(u, l);
            float ls = seatScore(log, led, world.pub, s, left, belief);
            float rs = seatScore(log, led, world.pub, t, right, belief);
            float diff = ls + rs - values[s] - values[t];
            if (diff >= 0.f || rng.uniform() < std::exp(diff * beta)) {
                world.hands[s] = left;
                world.hands[t] = right;
                values[s] = ls;
                values[t] = rs;
                std::swap(u, v);
            }
        }
    }
};

struct RolloutResult {
    int net;
    float utility;
};

inline RolloutResult playRollout(Table t, Ledger led, const Move &firstMove,
                                 const FastNet &fast, const Model &v8actor,
                                 const SearchConfig &cfg) {
    const int root = t.pub.seat;
    led.record(t.pub, firstMove);
    t.play(firstMove);

    int plies = 1;
    float leafEst = 0.f;
    bool gotLeaf = false;
    while (!resolved(t.pub)) {
        if ((cfg.leafBlend > 0.f || cfg.maxPlies > 0) && !gotLeaf && plies == cfg.leafPly) {
            float sv = fastStateValue(fast, t.pub, t.hands[t.pub.seat], led);
            if (((t.pub.seat ^ root) & 1) != 0) sv = -sv;
            leafEst = sv;
            gotLeaf = true;
            if (cfg.maxPlies > 0 && plies >= cfg.maxPlies) {
                return {0, leafEst};
            }
        }
        const Public &p = t.pub;
        Move m = cfg.useV8Rollout
            ? decide(p, t.hands[p.seat], v8actor)
            : fastDecide(fast, p, t.hands[p.seat], led);
        led.record(p, m);
        t.play(m);
        ++plies;
    }
    int g;
    if (t.pub.finished == 2 && (t.pub.order[0] ^ t.pub.order[1]) == 2) {
        g = ((t.pub.order[0] ^ root) & 1) ? -3 : 3;
    } else {
        g = t.pub.score(root);
    }
    float util = float(g) + (g > 0 ? cfg.winBonus : -cfg.winBonus);
    if (gotLeaf && cfg.leafBlend > 0.f) {
        util = (1.f - cfg.leafBlend) * util + cfg.leafBlend * leafEst;
    }
    return {g, util};
}

} // namespace

struct SearchOutcome {
    Move chosen;
    int numCands = 0;
    int changed = 0;
    int rollouts = 0;
    int solvedEndgame = 0;
    Move cands[MAX_WIDE];
    float scores[MAX_WIDE] = {};
    float meanUtil[MAX_WIDE] = {};
    float meanNet[MAX_WIDE] = {};
    float meanWin[MAX_WIDE] = {};
    int evalCount[MAX_WIDE] = {};
};

inline void runSearch(const ten::Prior &prior, const ten::Trained *v10nets,
                      const ten::Settings &v10cfg, const FastNet &fast,
                      const BeliefNet &belief, const SearchConfig &cfg,
                      const Public &p, const Hand &h, const Log &history,
                      const student::Recent &recent, const Ledger &led,
                      Random &rng, SearchOutcome &out) {
    out = {};
    List allMoves;
    Generator11(h, p.level, p.target).fill(allMoves);
    if (allMoves.count <= 1) {
        out.chosen = allMoves.a[0];
        out.chosen.canonical();
        out.numCands = 1;
        out.cands[0] = out.chosen;
        out.scores[0] = 0.f;
        return;
    }

    // Immediate 1-hand finish!
    for (int i = 0; i < allMoves.count; ++i) {
        if (allMoves.a[i].len == h.size) {
            out.chosen = allMoves.a[i];
            out.chosen.canonical();
            out.numCands = 1;
            out.cands[0] = out.chosen;
            out.scores[0] = 0.f;
            return;
        }
    }

    // Already settled 1-2 teammates (+3 / -3 fixed)
    if (p.finished == 2 && (p.order[0] ^ p.order[1]) == 2) {
        out.chosen = allMoves.a[fastEval(fast, p, h, led, allMoves, nullptr, nullptr)];
        out.chosen.canonical();
        out.numCands = 1;
        out.cands[0] = out.chosen;
        out.scores[0] = 0.f;
        return;
    }

    // Exact 2-player Endgame Solver (up to 26 cards, 60k nodes)
    bool hasEndgameMask = false;
    bool egWin[512] = {};
    int nEgWins = 0, firstEgWin = -1;
    if (cfg.useEndgame && p.finished == 2 && (p.order[0] ^ p.order[1]) != 2) {
        EndgameSolver solver;
        if (solver.solve(p, h, allMoves, egWin, 26, 60000)) {
            out.solvedEndgame = 1;
            for (int i = 0; i < allMoves.count; ++i) {
                if (egWin[i]) { if (firstEgWin < 0) firstEgWin = i; ++nEgWins; }
            }
            if (nEgWins == 1) {
                out.chosen = allMoves.a[firstEgWin];
                out.chosen.canonical();
                out.numCands = 1;
                out.cands[0] = out.chosen;
                out.scores[0] = 0.f;
                return;
            }
            if (nEgWins > 1 && nEgWins < allMoves.count) {
                hasEndgameMask = true;
            }
        }
    }

    // Proven +3 double-up exit when partner ALREADY finished 1st!
    if (cfg.useEndgame && p.finished == 1 && p.order[0] == (p.seat ^ 2) && h.size <= 12) {
        bool partnerWindPass = (p.target.kind && p.counts[p.leader] == 0 && p.leader == (p.seat ^ 2));
        if (!partnerWindPass) {
            for (int i = 0; i < allMoves.count; ++i) {
                if (isGuaranteedExit(p, h, allMoves.a[i])) {
                    out.chosen = allMoves.a[i];
                    out.chosen.canonical();
                    out.numCands = 1;
                    out.cands[0] = out.chosen;
                    out.scores[0] = 0.f;
                    return;
                }
            }
        }
    }

    // Evaluate widened candidates with FastNet + V9 + V10
    WideChoices w;
    w.evaluate(prior, v10nets, v10cfg, p, h, recent, &led, &fast);

    int candList[MAX_WIDE], nc = 0;
    if (hasEndgameMask) {
        for (int k = 0; k < w.n; ++k) {
            if (egWin[w.id[k]]) candList[nc++] = k;
        }
        if (nc == 0) {
            out.chosen = allMoves.a[firstEgWin];
            out.chosen.canonical();
            out.numCands = 1;
            out.cands[0] = out.chosen;
            out.scores[0] = 0.f;
            return;
        }
        if (nc == 1) {
            out.chosen = w[candList[0]];
            out.chosen.canonical();
            out.numCands = 1;
            out.cands[0] = out.chosen;
            out.scores[0] = 0.f;
            return;
        }
    } else {
        for (int k = 0; k < w.n; ++k) candList[nc++] = k;
    }

    // Sort candidates by V10 margin descending
    std::sort(candList, candList + nc, [&](int a, int b) {
        return w.v10Margin[a] != w.v10Margin[b] ? w.v10Margin[a] > w.v10Margin[b] : a < b;
    });

    out.numCands = nc;
    for (int i = 0; i < nc; ++i) {
        out.cands[i] = w[candList[i]];
        out.cands[i].canonical();
        out.scores[i] = w.v10Margin[candList[i]];
    }

    if (nc <= 1 || cfg.baseSamples <= 0) {
        out.chosen = out.cands[0];
        return;
    }

    const int s = p.seat;
    const int e1 = p.counts[(s + 1) & 3], e2 = p.counts[(s + 3) & 3];
    const int ally = p.counts[s ^ 2];
    const int foe = std::min(e1 ? e1 : 30, e2 ? e2 : 30);
    const int total = p.counts[0] + p.counts[1] + p.counts[2] + p.counts[3];
    const bool friendly = (p.leader == (s ^ 2));

    // Safe early-exit on overwhelming non-critical moves
    if (cfg.skipGap > 0.f && p.finished < 2 && foe > 5 && ally > 4 && h.size > 5 && total > 44) {
        float gap = w.v10Margin[candList[0]] - w.v10Margin[candList[1]];
        bool topBomb = w[candList[0]].kind >= BOMB;
        bool dangerFollow = (p.target.kind && !friendly && foe <= 7);
        if (gap >= cfg.skipGap && !topBomb && !dangerFollow) {
            out.chosen = out.cands[0];
            return;
        }
    }

    // Phase-adaptive world budget & candidate breadth (keep top K1 by V10, ALWAYS keeping PASS + best bomb!)
    int maxK, budget;
    float marginCut;
    if (p.finished == 2) {
        maxK = 8; budget = 1; marginCut = 10.f;
    } else if (total > 72) {
        maxK = 5; budget = std::max(12, cfg.baseSamples / 2); marginCut = 1.6f;
    } else if (total > 36) {
        maxK = 7; budget = cfg.baseSamples; marginCut = 2.2f;
    } else {
        maxK = 9; budget = cfg.baseSamples * 2; marginCut = 3.5f;
    }

    int K1 = 1;
    bool picked[MAX_WIDE] = {};
    picked[0] = true;
    float topM = w.v10Margin[candList[0]];
    for (int i = 1; i < nc && K1 < maxK; ++i) {
        if (topM - w.v10Margin[candList[i]] <= marginCut) {
            picked[i] = true;
            ++K1;
        }
    }
    // Ensure PASS and best bomb are in the searched set when following!
    if (p.target.kind && p.finished < 2) {
        for (int i = 1; i < nc; ++i) {
            if (!picked[i] && w[candList[i]].kind == PASS && topM - w.v10Margin[candList[i]] <= marginCut + 1.5f) {
                picked[i] = true;
                break;
            }
        }
        for (int i = 1; i < nc; ++i) {
            if (!picked[i] && w[candList[i]].kind >= BOMB && topM - w.v10Margin[candList[i]] <= marginCut + 1.5f) {
                picked[i] = true;
                break;
            }
        }
    }
    // Compact selected candidates into activeIdx[0..numActive-1] (0 is always top V10)
    int activeIdx[MAX_WIDE], numActive = 0;
    for (int i = 0; i < nc; ++i) {
        if (picked[i]) activeIdx[numActive++] = i;
    }
    if (numActive <= 1) {
        out.chosen = out.cands[0];
        return;
    }

    Deck pool(p, h);
    float sumDiff[MAX_WIDE] = {}, sumDiffSq[MAX_WIDE] = {};
    float sumUtil[MAX_WIDE] = {}, sumNet[MAX_WIDE] = {}, sumWin[MAX_WIDE] = {};
    int evalN[MAX_WIDE] = {};
    bool alive[MAX_WIDE] = {};
    for (int a = 0; a < numActive; ++a) alive[a] = true;

    const int gapSwaps = total > 60 ? 16 : 12;
    const int burnSwaps = std::min(pool.n, 36);
    const int clen = std::max(1, cfg.chainLen);

    auto evalBatch = [&](int numWorlds) {
        int done = 0;
        while (done < numWorlds) {
            if (p.finished == 2 || cfg.beta <= 0.f) {
                Table initWorld = pool.sample(p, h, rng);
                float refU = 0.f;
                for (int a = 0; a < numActive; ++a) {
                    if (!alive[a]) continue;
                    RolloutResult r = playRollout(initWorld, led, w[candList[activeIdx[a]]],
                                                  fast, prior.first.actor, cfg);
                    ++out.rollouts;
                    if (a == 0) refU = r.utility;
                    float d = r.utility - refU;
                    sumDiff[a] += d;
                    sumDiffSq[a] += d * d;
                    sumUtil[a] += r.utility;
                    sumNet[a] += float(r.net);
                    sumWin[a] += float(r.net > 0);
                    ++evalN[a];
                }
                ++done;
                continue;
            }
            Allocation11 chain(pool.sample(p, h, rng), history, led, belief);
            int group = std::min(clen, numWorlds - done);
            for (int g = 0; g < group; ++g, ++done) {
                chain.shuffle(history, led, belief, rng, g == 0 ? burnSwaps : gapSwaps, cfg.beta);
                float refU = 0.f;
                for (int a = 0; a < numActive; ++a) {
                    if (!alive[a]) continue;
                    RolloutResult r = playRollout(chain.world, led, w[candList[activeIdx[a]]],
                                                  fast, prior.first.actor, cfg);
                    ++out.rollouts;
                    if (a == 0) refU = r.utility;
                    float d = r.utility - refU;
                    sumDiff[a] += d;
                    sumDiffSq[a] += d * d;
                    sumUtil[a] += r.utility;
                    sumNet[a] += float(r.net);
                    sumWin[a] += float(r.net > 0);
                    ++evalN[a];
                }
            }
        }
    };

    auto candAdv = [&](int a, bool withSe) -> float {
        if (a == 0) return 0.f;
        int n = evalN[a];
        if (n <= 0) return -1e9f;
        int ci = candList[activeIdx[a]], c0 = candList[activeIdx[0]];
        float diff = sumDiff[a] / float(n);
        float var = std::max(0.f, sumDiffSq[a] / float(n) - diff * diff);
        float se = std::sqrt(var / float(n));
        float pDiff = w.v10Margin[ci] - w.v10Margin[c0];
        float vDiff = w.v10Value[ci] - w.v10Value[c0];
        float sc = diff + cfg.priorWeight * pDiff + cfg.valueWeight * vDiff;
        if (withSe) sc -= cfg.sePenalty * se + cfg.switchBias;
        return sc;
    };

    if (p.finished == 2 || cfg.flatSearch || numActive <= 4) {
        evalBatch(budget);
    } else {
        int W1 = std::max(12, budget / 2);
        evalBatch(W1);
        int rem = budget - W1;
        if (rem > 0) {
            int ord[MAX_WIDE], rn = 0;
            for (int a = 1; a < numActive; ++a) ord[rn++] = a;
            std::sort(ord, ord + rn, [&](int x, int y) { return candAdv(x, false) > candAdv(y, false); });
            for (int a = 1; a < numActive; ++a) alive[a] = false;
            int keep = std::min(rn, 3);
            for (int j = 0; j < keep; ++j) alive[ord[j]] = true;
            evalBatch(rem);
        }
    }

    int pickA = 0;
    float bestAdv = 0.f;
    for (int a = 0; a < numActive; ++a) {
        int idx = activeIdx[a];
        out.evalCount[idx] = evalN[a];
        if (evalN[a] > 0) {
            out.meanUtil[idx] = sumUtil[a] / float(evalN[a]);
            out.meanNet[idx] = sumNet[a] / float(evalN[a]);
            out.meanWin[idx] = sumWin[a] / float(evalN[a]);
        }
        if (a > 0 && alive[a] && evalN[a] > 0) {
            float adv = candAdv(a, p.finished < 2);
            out.scores[idx] = adv;
            if (adv > bestAdv) {
                bestAdv = adv;
                pickA = a;
            }
        }
    }
    out.scores[0] = 0.f;
    out.chosen = out.cands[activeIdx[pickA]];
    out.changed = (pickA != 0);
}

} // namespace v11

extern "C" int search11(const ten::Prior *prior, const ten::Trained *v10nets,
                        const ten::Settings *v10cfg, const v11::FastNet *fast,
                        const v11::BeliefNet *belief, const v11::SearchConfig *cfg,
                        int level, int start, const gd::Move *past, int length,
                        const gd::byte *hand, int count, int seat, uint64_t key,
                        gd::Move *outMove, gd::Move *candsOut, float *scoresOut,
                        int *numOut, int *infoOut) {
    if (level < 2 || level > 14 || start < 0 || start >= 4 || length < 0 || length >= 440 ||
        count <= 0 || count > 27 || seat < 0 || seat >= 4) return -1;
    gd::Public p;
    p.level = gd::byte(level);
    p.seat = gd::byte(start);
    gd::Log history;
    student::Recent recent;
    v11::Ledger led;
    for (int i = 0; i < length; ++i) {
        if (p.seat >= 4 || past[i].kind > gd::KINGS || past[i].len > 10) return -2;
        history.record(p, past[i]);
        recent.record(p, past[i]);
        led.record(p, past[i]);
        p.play(past[i]);
    }
    if (p.seat != seat || p.counts[seat] != count) return -3;
    gd::Hand h;
    for (int i = 0; i < count; ++i) h.add(hand[i], level);
    gd::Random rng{key ? key : 1ULL};
    v11::SearchOutcome res;
    v11::runSearch(*prior, v10nets, *v10cfg, *fast, *belief, *cfg,
                   p, h, history, recent, led, rng, res);
    *outMove = res.chosen;
    if (numOut) *numOut = res.numCands;
    if (candsOut && scoresOut) {
        for (int i = 0; i < res.numCands; ++i) {
            candsOut[i] = res.cands[i];
            scoresOut[i] = res.scores[i];
        }
    }
    if (infoOut) {
        infoOut[0] = res.changed;
        infoOut[1] = res.rollouts;
        infoOut[2] = res.solvedEndgame;
    }
    return 0;
}
