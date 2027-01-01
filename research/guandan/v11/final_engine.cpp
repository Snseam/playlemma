// V11 Production Engine:
// - Fixed Generator11 + Widened Candidate Pool (zero V8 blindness, never drops PASS/bombs)
// - 2-member 560-dim Explicit-Card Residual Belief-Bottleneck CoreNet Ensemble
// - Exact C++ 2-Player Endgame Solver (up to 26 cards) + Proven +3 Double-Up Exit
// - Surgical Belief-Guided CRN Rollout Search (ReLU FastPolicy + ReLU Belief11)
//   focusing rollouts on close & tactical mid/late-game decisions for high strength at low latency!
#include "corenet.hpp"

namespace v11 {
using namespace gd;

struct FinalConfig {
    // CoreNet scoring parameters
    float anchor = 0.35f;        // Anchor weight on WideV10 margin
    float bonus = 2.0f;          // Head-finisher bonus in utility = E[net] + bonus * E[win]
    float disagreement = 0.14f;  // Ensemble disagreement penalty |d0 - d1|
    float minimum = 0.01f;       // Minimum margin to override V10 #1

    // Surgical online search parameters (baseSamples = 0 => pure CoreNet + EndgameSolver!)
    int baseSamples = 32;        // Midgame worlds (early=earlySamples, late=lateSamples)
    int earlySamples = 0;        // Worlds when total > 72 (0 = trust CoreNet in opening!)
    int lateSamples = 64;        // Worlds when total <= 36 (rollouts are tiny & decisive!)
    float beta = 0.55f;          // Belief MCMC inverse temperature
    float searchPriorW = 0.45f;  // Weight on CoreNet margin difference in search decision
    float searchValW = 0.15f;    // Weight on CoreNet utility difference in search decision
    float sePenalty = 0.30f;     // Anti-winner's-curse SE guard
    float switchBias = 0.03f;    // Minimum search advantage to override CoreNet #1
    float searchWinBonus = 1.2f; // Utility = g + searchWinBonus * sign(g) in rollouts
    float skipGap = 1.25f;       // Skip rollouts if CoreNet #1 beats #2 by >= skipGap in calm states
    float candCut = 1.40f;       // Only roll out candidates within candCut of CoreNet #1
    int maxSearchK = 5;          // Max candidates rolled out (focused = zero winner's curse + low latency!)
    int chainLen = 3;            // Samples per MCMC chain
    int useEndgame = 1;          // Exact C++ 2-player EndgameSolver + +3 check
};

namespace {

inline bool fResolved(const Public &p) {
    return p.finished == 3 || (p.finished == 2 && (p.order[0] ^ p.order[1]) == 2);
}

struct FAlloc {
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

    FAlloc(Table t, const Log &log, const Ledger &led, const BeliefNet &belief) : world(t) {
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

inline float fRollout(Table t, Ledger led, const Move &firstMove,
                      const FastNet &fast, float winBonus) {
    const int root = t.pub.seat;
    led.record(t.pub, firstMove);
    t.play(firstMove);
    while (!fResolved(t.pub)) {
        const Public &p = t.pub;
        Move m = fastDecide(fast, p, t.hands[p.seat], led);
        led.record(p, m);
        t.play(m);
    }
    int g;
    if (t.pub.finished == 2 && (t.pub.order[0] ^ t.pub.order[1]) == 2) {
        g = ((t.pub.order[0] ^ root) & 1) ? -3 : 3;
    } else {
        g = t.pub.score(root);
    }
    return float(g) + (g > 0 ? winBonus : -winBonus);
}

} // namespace

struct FinalResult {
    Move chosen;
    int numCands = 0;
    int changed = 0;
    int rollouts = 0;
    int solvedEndgame = 0;
    Move cands[MAX_WIDE];
    float scores[MAX_WIDE] = {};
};

inline void runFinal(const ten::Prior &prior, const ten::Trained *v10nets,
                     const ten::Settings &v10cfg, const FastNet &fast,
                     const BeliefNet &belief, const CoreNet *coreNets,
                     const FinalConfig &cfg, const Public &p, const Hand &h,
                     const Log &history, const student::Recent &recent,
                     const Ledger &led, Random &rng, FinalResult &out) {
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

    // Immediate 1-hand exit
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

    // Exact C++ 2-player Endgame Solver (up to 26 cards, 60k nodes)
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

    // Proven +3 double-up exit when partner ALREADY finished 1st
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

    // CoreNet evaluation over ALL widened candidates!
    CoreSettings ccfg{cfg.anchor, cfg.bonus, cfg.disagreement, cfg.minimum};
    CoreChoices cc;
    cc.evaluate(prior, v10nets, v10cfg, fast, coreNets, ccfg, p, h, recent, led);

    int candList[MAX_WIDE], nc = 0;
    if (hasEndgameMask) {
        for (int k = 0; k < cc.w.n; ++k) {
            if (egWin[cc.w.id[k]]) candList[nc++] = k;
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
            out.chosen = cc.w[candList[0]];
            out.chosen.canonical();
            out.numCands = 1;
            out.cands[0] = out.chosen;
            out.scores[0] = 0.f;
            return;
        }
    } else {
        for (int k = 0; k < cc.w.n; ++k) candList[nc++] = k;
    }

    // Sort candidates by CoreNet score descending
    std::sort(candList, candList + nc, [&](int a, int b) {
        return cc.score[a] != cc.score[b] ? cc.score[a] > cc.score[b] : a < b;
    });

    out.numCands = nc;
    float topSc = cc.score[candList[0]];
    for (int i = 0; i < nc; ++i) {
        out.cands[i] = cc.w[candList[i]];
        out.cands[i].canonical();
        out.scores[i] = cc.score[candList[i]] - topSc;
    }

    if (nc <= 1 || (cfg.baseSamples <= 0 && cfg.lateSamples <= 0 && cfg.earlySamples <= 0)) {
        out.chosen = out.cands[0];
        return;
    }

    const int s = p.seat;
    const int e1 = p.counts[(s + 1) & 3], e2 = p.counts[(s + 3) & 3];
    const int ally = p.counts[s ^ 2];
    const int foe = std::min(e1 ? e1 : 30, e2 ? e2 : 30);
    const int total = p.counts[0] + p.counts[1] + p.counts[2] + p.counts[3];
    const bool friendly = (p.leader == (s ^ 2));

    int budget = 0;
    if (p.finished == 2) budget = 1;
    else if (total > 72) budget = cfg.earlySamples;
    else if (total > 54) budget = std::min(cfg.baseSamples, 32);
    else if (total > 36) budget = cfg.baseSamples;
    else budget = cfg.lateSamples;

    if (budget <= 0) {
        out.chosen = out.cands[0];
        return;
    }

    // Tactical danger check: NEVER skip search when opponent/partner is close to exiting or bombing!
    bool bombInvolved = (cc.w[candList[0]].kind >= BOMB) ||
                        (nc > 1 && cc.w[candList[1]].kind >= BOMB && (topSc - cc.score[candList[1]]) < 0.8f);
    bool critical = (foe <= 5 || ally <= 4 || h.size <= 5 ||
                     (p.target.kind && !friendly && (foe <= 7 || p.counts[p.leader] == 0)) ||
                     bombInvolved);
    // In early game (total > 72), ONLY run rollouts if critical/bomb or razor-close (< 0.25)!
    if (total > 72 && p.finished < 2 && !critical && (topSc - cc.score[candList[1]]) >= 0.25f) {
        out.chosen = out.cands[0];
        return;
    }
    if (!critical && cfg.skipGap > 0.f && p.finished < 2 && (topSc - cc.score[candList[1]]) >= cfg.skipGap) {
        out.chosen = out.cands[0];
        return;
    }

    // Select focused active candidate set (top maxSearchK within candCut + PASS/bomb if close)
    int maxK = (p.finished == 2) ? 6 : (critical ? std::min(nc, cfg.maxSearchK + 1) : std::min(nc, cfg.maxSearchK));
    float cut = critical ? (cfg.candCut + 0.8f) : cfg.candCut;
    bool picked[MAX_WIDE] = {};
    picked[0] = true;
    int K1 = 1;
    for (int i = 1; i < nc && K1 < maxK; ++i) {
        if (topSc - cc.score[candList[i]] <= cut) {
            picked[i] = true;
            ++K1;
        }
    }
    if (p.target.kind && p.finished < 2) {
        for (int i = 1; i < nc; ++i) {
            if (!picked[i] && cc.w[candList[i]].kind == PASS && topSc - cc.score[candList[i]] <= cut + 1.0f) {
                picked[i] = true; break;
            }
        }
        for (int i = 1; i < nc; ++i) {
            if (!picked[i] && cc.w[candList[i]].kind >= BOMB && topSc - cc.score[candList[i]] <= cut + 1.0f) {
                picked[i] = true; break;
            }
        }
    } else if (!p.target.kind && p.finished < 2 && (e1 == 1 || e2 == 1 || e1 == 2 || e2 == 2)) {
        // When leading against a 1-card or 2-card opponent, always let search evaluate a safe non-matching lead!
        int dangerLen = (e1 == 1 || e2 == 1) ? 1 : 2;
        for (int i = 1; i < nc; ++i) {
            int mlen = cc.w[candList[i]].len;
            if (!picked[i] && mlen != dangerLen && cc.w[candList[i]].kind < BOMB) {
                picked[i] = true; break;
            }
        }
    }
    int activeIdx[MAX_WIDE], numActive = 0;
    for (int i = 0; i < nc; ++i) {
        if (picked[i]) activeIdx[numActive++] = i;
    }
    if (numActive <= 1) {
        out.chosen = out.cands[0];
        return;
    }

    // Paired CRN belief-guided rollouts with safe midgame 2-stage pruning (keeps p95 low with zero W1 noise!)
    Deck pool(p, h);
    float sumDiff[MAX_WIDE] = {}, sumDiffSq[MAX_WIDE] = {};
    int evalN[MAX_WIDE] = {};
    bool alive[MAX_WIDE] = {};
    for (int a = 0; a < numActive; ++a) alive[a] = true;

    const int gapSwaps = total > 60 ? 16 : 12;
    const int burnSwaps = std::min(pool.n, 36);
    const int clen = std::max(1, cfg.chainLen);
    const int c0 = candList[activeIdx[0]];

    auto runWorlds = [&](int numWorlds) {
        int done = 0;
        while (done < numWorlds) {
            if (p.finished == 2 || cfg.beta <= 0.f) {
                Table initWorld = pool.sample(p, h, rng);
                float refU = 0.f;
                for (int a = 0; a < numActive; ++a) {
                    if (!alive[a]) continue;
                    float u = fRollout(initWorld, led, cc.w[candList[activeIdx[a]]], fast, cfg.searchWinBonus);
                    ++out.rollouts;
                    if (a == 0) refU = u;
                    float d = u - refU;
                    sumDiff[a] += d;
                    sumDiffSq[a] += d * d;
                    ++evalN[a];
                }
                ++done;
                continue;
            }
            FAlloc chain(pool.sample(p, h, rng), history, led, belief);
            int group = std::min(clen, numWorlds - done);
            for (int g = 0; g < group; ++g, ++done) {
                chain.shuffle(history, led, belief, rng, g == 0 ? burnSwaps : gapSwaps, cfg.beta);
                float refU = 0.f;
                for (int a = 0; a < numActive; ++a) {
                    if (!alive[a]) continue;
                    float u = fRollout(chain.world, led, cc.w[candList[activeIdx[a]]], fast, cfg.searchWinBonus);
                    ++out.rollouts;
                    if (a == 0) refU = u;
                    float d = u - refU;
                    sumDiff[a] += d;
                    sumDiffSq[a] += d * d;
                    ++evalN[a];
                }
            }
        }
    };

    auto candScore = [&](int a, bool withSe) -> float {
        if (a == 0) return 0.f;
        int n = evalN[a];
        if (n <= 0) return -1e9f;
        int ci = candList[activeIdx[a]];
        float diff = sumDiff[a] / float(n);
        float var = std::max(0.f, sumDiffSq[a] / float(n) - diff * diff);
        float se = std::sqrt(var / float(n));
        float adv = diff
                  + cfg.searchPriorW * (cc.score[ci] - cc.score[c0])
                  + cfg.searchValW * (cc.util[ci] - cc.util[c0]);
        if (withSe) adv -= cfg.sePenalty * se + cfg.switchBias;
        return adv;
    };

    if (p.finished < 2 && total > 36 && numActive > 4 && budget >= 24) {
        int W1 = budget / 2;
        runWorlds(W1);
        int ord[MAX_WIDE], rn = 0;
        for (int a = 1; a < numActive; ++a) ord[rn++] = a;
        std::sort(ord, ord + rn, [&](int x, int y) { return candScore(x, false) > candScore(y, false); });
        for (int a = 1; a < numActive; ++a) alive[a] = false;
        int keep = std::min(rn, 3);
        for (int j = 0; j < keep; ++j) alive[ord[j]] = true;
        runWorlds(budget - W1);
    } else {
        runWorlds(budget);
    }

    int pickA = 0;
    float bestAdv = 0.f;
    for (int a = 1; a < numActive; ++a) {
        if (!alive[a] || evalN[a] <= 0) continue;
        int idx = activeIdx[a];
        float adv = candScore(a, p.finished < 2);
        out.scores[idx] = adv;
        if (adv > bestAdv) {
            bestAdv = adv;
            pickA = a;
        }
    }
    out.scores[0] = 0.f;
    // Normalize scores relative to chosen move (chosen gets 0.0, others <= 0.0)
    int chosenIdx = activeIdx[pickA];
    float chosenSc = out.scores[chosenIdx];
    for (int i = 0; i < nc; ++i) out.scores[i] -= chosenSc;
    out.chosen = out.cands[chosenIdx];
    out.changed = (pickA != 0);
}

} // namespace v11

extern "C" int final_core_params() { return v11::CORE_PARAMS; }

extern "C" int choose_v11(const ten::Prior *prior, const ten::Trained *v10nets,
                          const ten::Settings *v10cfg, const v11::FastNet *fast,
                          const v11::BeliefNet *belief, const v11::CoreNet *coreNets,
                          const v11::FinalConfig *cfg, int level, int start,
                          const gd::Move *past, int length, const gd::byte *hand,
                          int count, int seat, uint64_t key, gd::Move *outMove,
                          gd::Move *candsOut, float *scoresOut, int *numOut, int *infoOut) {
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
    v11::FinalResult res;
    v11::runFinal(*prior, v10nets, *v10cfg, *fast, *belief, coreNets, *cfg,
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
