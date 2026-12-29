// GD108-V12 Production Engine:
// - Generator12 + WideChoices12 (distinct-suit flush preservation, zero V8 blindness)
// - Exact C++ 2-Player EndgameSolver12 (up to 32 cards, rank-invariant TT, 2-move forced win)
// - Exact C++ 3-Player UnionSolver12 (+3 double-up & -2/-1 anti-double-down proof) + Guaranteed 1st Exit
// - CardBeliefNet12 (per-seat card posterior & threat predictor, runs ONCE per turn)
// - 3-Member Set-Aware Cross-Candidate Attention Residual Network (SetCoreNet12)
// - Guided-Posterior + BeliefEnergyNet12 MCMC World Sampler
// - Hybrid FastNet12 + OmniValNet12 (4-Hand Omniscient Value Leaf) Surgical CRN Search
#include "models.hpp"

namespace v12 {
using namespace gd;

struct V12Config {
    // SetCoreNet scoring parameters
    float anchor = 0.25f;         // Anchor weight on WideV10 margin (higher if numCore==0)
    float bonus = 0.70f;          // Head-finisher bonus in utility = E[net] + bonus * E[win]
    float qWeight = 0.50f;        // Weight on direct search-distilled (qNet + bonus*qWin) vs dist head
    float policyWeight = 0.18f;   // Weight on listwise search policy logit head
    float disagreement = 0.14f;   // Ensemble std/disagreement penalty
    float minimum = 0.01f;        // Minimum margin to override reference #1

    // Online search budgets by phase
    int earlySamples = 20;        // Worlds when total > 72 (fast truncated OmniVal leaf!)
    int earlyMidSamples = 36;     // Worlds when 54 < total <= 72
    int midSamples = 48;          // Worlds when 36 < total <= 54
    int lateSamples = 96;         // Worlds when total <= 36 (full rollouts + solvers!)

    // Hybrid FastNet12 + OmniValNet12 rollout depth & blend
    int earlyPlies = 12;          // Truncation ply in opening (total > 72)
    float earlyLeafBlend = 1.0f;  // 1.0 = pure OmniVal leaf at earlyPlies (5x faster + low variance!)
    int midPlies = 18;            // Leaf ply in midgame (36 < total <= 72)
    float midLeafBlend = 0.75f;   // 1.0 = pure leaf at midPlies; <1.0 = hybrid blend with terminal!
    int latePlies = 16;           // Optional leaf blend in late game (0 = pure terminal rollout)
    float lateLeafBlend = 0.0f;

    // Belief sampling parameters
    float guidedAlpha = 0.85f;    // Strength of CardBeliefNet12 guided world initialization
    float beta = 0.55f;           // BeliefEnergyNet12 MCMC inverse temperature
    int burnSwaps = 28;           // MH burn-in swaps (smaller needed thanks to guided init!)
    int gapSwaps = 12;            // MH swaps between samples in a chain
    int chainLen = 3;             // Samples per MCMC chain

    // Surgical CRN aggregation & anti-winner's-curse guards
    float searchPriorW = 0.42f;   // Weight on SetCoreNet margin difference
    float searchValW = 0.14f;     // Weight on SetCoreNet utility difference
    float sePenalty = 0.30f;      // Anti-winner's-curse SE penalty
    float switchBias = 0.025f;    // Minimum search advantage to override #1
    float searchWinBonus = 0.65f; // Rollout utility = net + searchWinBonus * win
    float skipGap = 1.25f;        // Skip rollouts in calm states if #1 leads #2 by >= skipGap
    float candCut = 1.40f;        // Only search candidates within candCut of #1
    int maxSearchK = 5;           // Focused candidate set (prevents winner's curse)
    int flatSearch = 1;           // 0 = safe 2-stage; 1 = CRN-Racing + Bayes-SIR; 2 = stratified hybrid
    int useEndgame = 1;           // Exact 2P + 3P Union + Guaranteed Exit solvers

    // Phase-adaptive Bayesian Backward-Hand Particle Filter (Bayes-SIR) + CRN-Racing
    int bayesEarlyK = 2;          // Informative past snaps/seat when total > 72
    int bayesEarlyMidK = 4;       // Informative past snaps/seat when 54 < total <= 72
    int bayesMidK = 6;            // Informative past snaps/seat when total <= 54
    int bayesEarlyMult = 2;       // SIR oversampling factor when total > 72
    int bayesEarlyMidMult = 3;    // SIR oversampling factor when 54 < total <= 72
    int bayesMidMult = 3;         // SIR oversampling factor when total <= 54
    float bayesInvTemp = 0.45f;   // Softmax inverse temperature for historical action likelihood
    float bayesScale = 0.80f;     // Tempered log-likelihood scale (prevents particle collapse)
    float bayesClip = -3.5f;      // Per-snap log-likelihood floor
    int bayesPruneHouse = 1;      // Prune dominated high-pair houses on >=12-card leads in LL
    int raceMinW = 16;            // Initial CRN-Racing worlds before pairwise-SE pruning
    int raceStep = 8;             // Worlds per CRN-Racing step (poolN = raceStep * sirMult)
    float raceZ = 2.8f;           // Pairwise-SE pruning Z threshold
    float raceMargin = 0.12f;     // Pairwise-SE pruning safety margin
    int rollUseBayesFast = 1;     // 1 = shared L1-hot BayesFastNet12 rollouts; 0 = FastNet12
};

// Public-only action history reconstructed cleanly from past[0..length-1] for Bayesian particle filtering.
struct BayesHistory12 {
    std::vector<Public> pubs;
    std::vector<Ledger12> leds;
    std::vector<Move> moves;

    void reserve(int n) { pubs.reserve(n); leds.reserve(n); moves.reserve(n); }
    void push(const Public &p, const Ledger12 &l, const Move &m) {
        pubs.push_back(p);
        leds.push_back(l);
        moves.push_back(m);
    }

    void buildSnaps(const BayesFastNet12 &bf, int rootSeat, const Public &curPub,
                    int maxPerSeat, std::vector<BayesSnap12> &snaps) const {
        snaps.clear();
        int T = int(moves.size());
        if (T == 0 || maxPerSeat <= 0) return;
        byte after[4][27];
        int nAfter[4] = {}, picked[4] = {};
        for (int t = T - 1; t >= 0; --t) {
            const Public &pt = pubs[t];
            int s = pt.seat;
            const Move &m = moves[t];
            for (int i = 0; i < m.len; ++i) {
                if (nAfter[s] < 27) after[s][nAfter[s]++] = m.card[i];
            }
            if (s == rootSeat || curPub.counts[s] == 0 || picked[s] >= maxPerSeat) continue;
            bool isPass = (m.kind == PASS);
            bool enemyLead = (pt.target.kind && pt.leader != (s ^ 2));
            bool urgent = (enemyLead && (pt.counts[pt.leader] <= 8 || pt.counts[(s + 1) & 3] <= 6 || pt.counts[(s + 3) & 3] <= 6));
            if (T - t > 16 && !(isPass && enemyLead) && m.kind < BOMB) continue;
            float wt = ((T - t <= 12) ? 1.0f : 0.75f) * (urgent ? 1.4f : (isPass && enemyLead ? 1.15f : 0.85f));
            snaps.emplace_back();
            snaps.back().init(bf, pt, leds[t], m, after[s], nAfter[s], wt);
            ++picked[s];
        }
    }
};

namespace {

inline bool v12Resolved(const Public &p) {
    return p.finished == 3 || (p.finished == 2 && (p.order[0] ^ p.order[1]) == 2);
}

// Fast Guided-Posterior World Initializer:
// Respects exact hand sizes p.counts[s] with ZERO rejections while aligning
// marginal card placements to CardBeliefNet12 posterior in O(unseen) time!
inline Table sampleGuidedWorld(const Deck &pool, const Public &p, const Hand &h,
                               const CardBeliefOut *cb, float guidedAlpha, Random &rng) {
    if (cb == nullptr || guidedAlpha <= 0.f || p.finished >= 2) {
        Deck tmp = pool;
        return tmp.sample(p, h, rng);
    }
    int s = p.seat, l = p.level;
    int seats[3] = {(s + 1) & 3, s ^ 2, (s + 3) & 3};
    int remCap[3] = {p.counts[seats[0]], p.counts[seats[1]], p.counts[seats[2]]};
    int activeCnt = (remCap[0] > 0) + (remCap[1] > 0) + (remCap[2] > 0);
    if (activeCnt <= 1) {
        Deck tmp = pool;
        return tmp.sample(p, h, rng);
    }

    byte order[108];
    std::copy_n(pool.cards, pool.n, order);
    rng.shuffle(order, pool.n);

    Table t;
    t.pub = p;
    t.hands[s] = h;
    int wc = 4 * l + 1;
    float baseMix = 1.f - guidedAlpha;
    float scale = guidedAlpha * float(activeCnt);

    for (int i = 0; i < pool.n; ++i) {
        byte c = order[i];
        int slot = (c == wc) ? 15 : powerSlot(c / 4, l);
        float w[3], sum = 0.f;
        for (int j = 0; j < 3; ++j) {
            if (remCap[j] <= 0) { w[j] = 0.f; continue; }
            float pr = std::max(0.03f, cb->cardProb[slot][j]);
            w[j] = float(remCap[j]) * (baseMix + scale * pr);
            sum += w[j];
        }
        float r = rng.uniform() * sum;
        int pick = 2;
        if (r < w[0]) pick = 0;
        else if (r < w[0] + w[1]) pick = 1;
        else if (remCap[2] <= 0) pick = (remCap[1] > 0 ? 1 : 0);
        t.hands[seats[pick]].add(c, l);
        --remCap[pick];
    }
    return t;
}

struct GuidedAlloc12 {
    Table world;
    float values[4] = {};
    byte cards[4][27] = {};
    int active[3] = {};
    int n = 0;

    static inline float seatScore(const BECache12 &cache, const Ledger12 &led, const Public &p,
                                  int s, const Hand &h, const CardBeliefOut *cb,
                                  const BeliefEnergyNet12 &belief) {
        float feat[BE_IN];
        encodeBeliefEnergyFast(cache, led, p, h, s, cb, feat);
        return belief.eval(feat);
    }

    GuidedAlloc12(Table t, const BECache12 &cache, const Ledger12 &led,
                  const CardBeliefOut *cb, const BeliefEnergyNet12 &belief) : world(t) {
        for (int s = 0; s < 4; ++s) {
            if (s != t.pub.seat && t.pub.counts[s]) {
                active[n++] = s;
                t.hands[s].unpack(cards[s], t.pub.level);
                values[s] = seatScore(cache, led, world.pub, s, t.hands[s], cb, belief);
            }
        }
    }

    void shuffle(const BECache12 &cache, const Ledger12 &led, const CardBeliefOut *cb,
                 const BeliefEnergyNet12 &belief, Random &rng, int steps, float beta) {
        int l = world.pub.level;
        if (n < 2 || beta <= 0.f || steps <= 0) return;
        for (int k = 0; k < steps; ++k) {
            int a = rng.pick(n);
            int b = (a + 1 + rng.pick(n - 1)) % n;
            int s = active[a], ts = active[b];
            byte &u = cards[s][rng.pick(world.pub.counts[s])];
            byte &v = cards[ts][rng.pick(world.pub.counts[ts])];
            if (u == v) continue;
            Hand left = world.hands[s], right = world.hands[ts];
            left.remove(u, l); right.remove(v, l);
            left.add(v, l);    right.add(u, l);
            float ls = seatScore(cache, led, world.pub, s, left, cb, belief);
            float rs = seatScore(cache, led, world.pub, ts, right, cb, belief);
            float diff = ls + rs - values[s] - values[ts];
            if (diff >= 0.f || rng.uniform() < std::exp(diff * beta)) {
                world.hands[s] = left;
                world.hands[ts] = right;
                values[s] = ls;
                values[ts] = rs;
                std::swap(u, v);
            }
        }
    }
};

inline float worldBayesLL12(const BayesFastNet12 &bf, const Table &w, int rootSeat,
                            const std::vector<BayesSnap12> &snaps, float invTemp,
                            float clipMin, bool pruneLeadHouse) {
    float tot = 0.f;
    for (int s = 0; s < 4; ++s) {
        if (s == rootSeat || !w.pub.counts[s]) continue;
        for (const auto &sn : snaps) {
            if (sn.s != s) continue;
            Hand ht = w.hands[s];
            for (int i = 0; i < sn.nAfter; ++i) ht.add(sn.playedAfter[i], sn.l);
            List legal;
            bool mayFl = false, maySt = false;
            int khr = (sn.action.kind == HOUSE) ? sn.action.rank : -1;
            int khp = (sn.action.kind == HOUSE) ? sn.action.pair : -1;
            genMovesFast12(ht, sn.l, sn.pub.target, mayFl, maySt, legal, pruneLeadHouse, khr, khp);
            if (legal.count <= 1) continue;
            int actIdx = -1;
            for (int i = 0; i < legal.count; ++i) {
                if (legal.a[i].kind == sn.action.kind && legal.a[i].rank == sn.action.rank &&
                    legal.a[i].len == sn.action.len && legal.a[i].pair == sn.action.pair) {
                    actIdx = i;
                    break;
                }
            }
            if (actIdx < 0) continue;
            tot += sn.weight * evalBayesSnap12(bf, sn, ht, mayFl, maySt, legal, actIdx, invTemp, clipMin);
        }
    }
    return tot;
}

struct RollOut12 {
    float net;
    float win;   // in [-1, +1]
    float util;
};

inline RollOut12 rolloutV12(Table t, Ledger12 led, const Move &firstMove,
                            const FastNet12 &fast, const BayesFastNet12 *bayesFast,
                            bool useBayesFastRoll, const OmniValNet12 *omni,
                            int leafPly, float leafBlend, float winBonus) {
    const int root = t.pub.seat;
    led.record(t.pub, firstMove);
    t.play(firstMove);

    int plies = 1;
    bool gotLeaf = false;
    float leafNet = 0.f, leafWin = 0.f;
    bool useOmni = (omni != nullptr && leafPly > 0 && leafBlend > 0.f);
    bool useBF = (useBayesFastRoll && bayesFast != nullptr);

    while (!v12Resolved(t.pub)) {
        if (useOmni && !gotLeaf && plies >= leafPly) {
            float ovx[OV_IN];
            encodeOmniVal(t, ovx);
            OmniValOut ov;
            omni->forward(ovx, ov);
            float sign = ((t.pub.seat ^ root) & 1) ? -1.f : 1.f;
            leafNet = sign * ov.expectedNet();
            leafWin = sign * ov.expectedWin();
            gotLeaf = true;
            if (leafBlend >= 0.999f) {
                return {leafNet, leafWin, leafNet + winBonus * leafWin};
            }
        }
        const Public &p = t.pub;
        Move m = useBF ? fastDecideBayes12(*bayesFast, p, t.hands[p.seat], led)
                       : fastDecide12(fast, p, t.hands[p.seat], led);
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
    float termNet = float(g);
    float termWin = (g > 0 ? 1.f : -1.f);
    if (gotLeaf && leafBlend > 0.f) {
        float net = leafBlend * leafNet + (1.f - leafBlend) * termNet;
        float win = leafBlend * leafWin + (1.f - leafBlend) * termWin;
        return {net, win, net + winBonus * win};
    }
    return {termNet, termWin, termNet + winBonus * termWin};
}

} // namespace

struct V12Result {
    Move chosen;
    int numCands = 0;
    int changed = 0;
    int rollouts = 0;
    int solvedEndgame = 0;
    Move cands[MAX_WIDE12];
    float scores[MAX_WIDE12] = {};
    float meanNet[MAX_WIDE12] = {};
    float meanWin[MAX_WIDE12] = {};
    float meanUtil[MAX_WIDE12] = {};
    int evalCount[MAX_WIDE12] = {};
};

inline void runV12(const ten::Prior &prior, const ten::Trained *v10nets,
                   const ten::Settings &v10cfg, const FastNet12 &fast,
                   const CardBeliefNet12 *cardBelief, const BeliefEnergyNet12 *beliefEnergy,
                   const OmniValNet12 *omniVal, const SetCoreNet12 *coreNets, int numCore,
                   const V12Config &cfg, const Public &p, const Hand &h,
                   const Log &history, const student::Recent &recent,
                   const Ledger12 &led, Random &rng, V12Result &out,
                   const BayesFastNet12 *bayesFast = nullptr,
                   const BayesHistory12 *bh = nullptr) {
    out = {};
    List allMoves;
    Generator12(h, p.level, p.target).fill(allMoves);
    if (allMoves.count <= 1) {
        out.chosen = allMoves.a[0];
        out.chosen.canonical();
        out.numCands = 1;
        out.cands[0] = out.chosen;
        out.scores[0] = 0.f;
        return;
    }

    // 1. Immediate 1-hand finish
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

    // 2. Already settled 1-2 teammates (+3 / -3 fixed)
    if (p.finished == 2 && (p.order[0] ^ p.order[1]) == 2) {
        out.chosen = allMoves.a[fastEval12(fast, p, h, led, allMoves, nullptr, nullptr)];
        out.chosen.canonical();
        out.numCands = 1;
        out.cands[0] = out.chosen;
        out.scores[0] = 0.f;
        return;
    }

    // 3. Exact C++ Solvers (2-player EndgameSolver12 + 3-player UnionSolver12 + Guaranteed Exit)
    bool hasExactMask = false;
    bool exactWin[512] = {};
    int nExactWins = 0, firstExactWin = -1;

    if (cfg.useEndgame) {
        if (p.finished == 2 && (p.order[0] ^ p.order[1]) != 2) {
            EndgameSolver12 solver;
            if (solver.solve(p, h, allMoves, exactWin, 32, 80000)) {
                out.solvedEndgame = 1;
                for (int i = 0; i < allMoves.count; ++i) {
                    if (exactWin[i]) { if (firstExactWin < 0) firstExactWin = i; ++nExactWins; }
                }
                if (nExactWins == 1) {
                    out.chosen = allMoves.a[firstExactWin];
                    out.chosen.canonical();
                    out.numCands = 1; out.cands[0] = out.chosen; out.scores[0] = 0.f;
                    return;
                }
                if (nExactWins > 1 && nExactWins < allMoves.count) hasExactMask = true;
            }
        } else if (p.finished == 1) {
            // Exact 3-player Union-Pool 2nd-place proof (+3 when partner 1st, anti-(-3) when opp 1st!)
            UnionSolver12 usolver;
            if (usolver.solveSecond(p, h, allMoves, exactWin, 18, 25000)) {
                out.solvedEndgame = 2;
                for (int i = 0; i < allMoves.count; ++i) {
                    if (exactWin[i]) { if (firstExactWin < 0) firstExactWin = i; ++nExactWins; }
                }
                if (nExactWins == 1) {
                    out.chosen = allMoves.a[firstExactWin];
                    out.chosen.canonical();
                    out.numCands = 1; out.cands[0] = out.chosen; out.scores[0] = 0.f;
                    return;
                }
                if (nExactWins > 1 && nExactWins < allMoves.count) hasExactMask = true;
            } else if (h.size <= 14) {
                // Fast 2-hand guaranteed-exit check when union solver is outside card budget
                bool partnerWindPass = (p.target.kind && p.counts[p.leader] == 0 && p.leader == (p.seat ^ 2));
                if (!partnerWindPass) {
                    for (int i = 0; i < allMoves.count; ++i) {
                        if (isGuaranteedExit12(p, h, allMoves.a[i])) {
                            out.solvedEndgame = 3;
                            out.chosen = allMoves.a[i];
                            out.chosen.canonical();
                            out.numCands = 1; out.cands[0] = out.chosen; out.scores[0] = 0.f;
                            return;
                        }
                    }
                }
            }
        } else if (p.finished == 0 && h.size <= 14) {
            // Guaranteed 1st-place 2-hand exit when partner is not trivially about to exit first
            int allyCnt = p.counts[p.seat ^ 2];
            if (allyCnt > 3) {
                for (int i = 0; i < allMoves.count; ++i) {
                    if (isGuaranteedExit12(p, h, allMoves.a[i])) {
                        out.solvedEndgame = 4;
                        out.chosen = allMoves.a[i];
                        out.chosen.canonical();
                        out.numCands = 1; out.cands[0] = out.chosen; out.scores[0] = 0.f;
                        return;
                    }
                }
            }
        }
    }

    // 4. Evaluate CardBeliefNet12 ONCE per turn!
    ten::Outside o(p, h);
    CardBeliefOut cbOut;
    bool hasCB = (cardBelief != nullptr);
    if (hasCB) {
        float cbx[CB_IN];
        encodeCardBelief(p, h, led, o, cbx);
        cardBelief->forward(cbx, p, o, cbOut);
    }

    // 5. Evaluate WideChoices12 + SetCoreNet12 ensemble (or WideV10 fallback if numCore == 0)
    WideChoices12 w;
    w.evaluate(prior, v10nets, v10cfg, p, h, recent, &led, &fast);

    float rootScore[MAX_WIDE12] = {};
    float rootUtil[MAX_WIDE12] = {};
    if (w.n > 1) {
        if (coreNets != nullptr && numCore > 0) {
            HandPlan basePlan = decomposeHand(h, p.level, o.maximum, o.highPair, o.highTriple);
            double maxV9 = w.v9Score[w.v9Best], runnerV9 = -100.0, passV9 = -100.0;
            for (int i = 0; i < w.n; ++i) {
                if (i != w.v9Best) runnerV9 = std::max(runnerV9, w.v9Score[i]);
                if (!w[i].kind) passV9 = w.v9Score[i];
            }
            float bestV10M = w.v10Margin[w.best];
            SetCoreInput scIn[MAX_WIDE12];
            for (int k = 0; k < w.n; ++k) {
                encodeSetCore12(p, h, recent, led, o, basePlan, cbOut, w, k,
                                maxV9, runnerV9, passV9, bestV10M, scIn[k]);
            }
            float memberVal[4][MAX_WIDE12] = {};
            int M = std::min(numCore, 4);
            for (int m = 0; m < M; ++m) {
                SetCorePred preds[MAX_WIDE12];
                coreNets[m].forwardSet(scIn, w.n, preds);
                for (int k = 0; k < w.n; ++k) {
                    float distU = preds[k].distNet() + cfg.bonus * preds[k].distWin();
                    float qU = preds[k].qNet + cfg.bonus * preds[k].qWin;
                    memberVal[m][k] = (1.f - cfg.qWeight) * distU + cfg.qWeight * qU
                                    + cfg.policyWeight * preds[k].policyLogit;
                }
            }
            int ref = w.best;
            for (int k = 0; k < w.n; ++k) {
                float meanU = 0.f;
                for (int m = 0; m < M; ++m) meanU += memberVal[m][k];
                meanU /= float(M);
                rootUtil[k] = meanU;
            }
            rootScore[ref] = 0.f;
            for (int k = 0; k < w.n; ++k) {
                if (k == ref) continue;
                float meanD = 0.f, varD = 0.f;
                for (int m = 0; m < M; ++m) meanD += (memberVal[m][k] - memberVal[m][ref]);
                meanD /= float(M);
                if (M > 1) {
                    for (int m = 0; m < M; ++m) {
                        float dm = (memberVal[m][k] - memberVal[m][ref]) - meanD;
                        varD += dm * dm;
                    }
                    varD = std::sqrt(varD / float(M));
                }
                rootScore[k] = meanD - cfg.disagreement * varD
                             + cfg.anchor * (w.v10Margin[k] - w.v10Margin[ref]) - cfg.minimum;
            }
        } else {
            // Bootstrap mode (no SetCoreNet yet): use calibrated WideV10 utility directly!
            int ref = w.v9Best;
            for (int k = 0; k < w.n; ++k) {
                rootUtil[k] = w.v10Net[k] + cfg.bonus * w.v10Win[k];
            }
            rootScore[ref] = 0.f;
            for (int k = 0; k < w.n; ++k) {
                if (k == ref) continue;
                rootScore[k] = (rootUtil[k] - rootUtil[ref])
                             + cfg.anchor * float(w.v9Score[k] - w.v9Score[ref]) - cfg.minimum;
            }
        }
    }

    int candList[MAX_WIDE12], nc = 0;
    if (hasExactMask) {
        for (int k = 0; k < w.n; ++k) {
            if (exactWin[w.id[k]]) candList[nc++] = k;
        }
        if (nc == 0) {
            out.chosen = allMoves.a[firstExactWin];
            out.chosen.canonical();
            out.numCands = 1; out.cands[0] = out.chosen; out.scores[0] = 0.f;
            return;
        }
        if (nc == 1) {
            out.chosen = w[candList[0]];
            out.chosen.canonical();
            out.numCands = 1; out.cands[0] = out.chosen; out.scores[0] = 0.f;
            return;
        }
    } else {
        for (int k = 0; k < w.n; ++k) candList[nc++] = k;
    }

    std::sort(candList, candList + nc, [&](int a, int b) {
        return rootScore[a] != rootScore[b] ? rootScore[a] > rootScore[b] : a < b;
    });

    out.numCands = nc;
    float topSc = rootScore[candList[0]];
    for (int i = 0; i < nc; ++i) {
        out.cands[i] = w[candList[i]];
        out.cands[i].canonical();
        out.scores[i] = rootScore[candList[i]] - topSc;
    }

    if (nc <= 1 || (cfg.earlySamples <= 0 && cfg.earlyMidSamples <= 0 &&
                    cfg.midSamples <= 0 && cfg.lateSamples <= 0)) {
        out.chosen = out.cands[0];
        return;
    }

    // 6. Phase-adaptive budget & hybrid OmniVal leaf settings
    const int s = p.seat;
    const int e1 = p.counts[(s + 1) & 3], e2 = p.counts[(s + 3) & 3];
    const int ally = p.counts[s ^ 2];
    const int foe = std::min(e1 ? e1 : 30, e2 ? e2 : 30);
    const int total = p.counts[0] + p.counts[1] + p.counts[2] + p.counts[3];
    const bool friendly = (p.leader == (s ^ 2));

    int budget = 0, leafPly = 0;
    float leafBlend = 0.f;
    if (p.finished == 2) {
        budget = 1;
        leafPly = 8;
        leafBlend = (omniVal != nullptr) ? 0.50f : 0.f;
    } else if (total > 72) {
        budget = cfg.earlySamples;
        leafPly = cfg.earlyPlies;
        leafBlend = cfg.earlyLeafBlend;
    } else if (total > 54) {
        budget = cfg.earlyMidSamples;
        leafPly = cfg.midPlies;
        leafBlend = cfg.midLeafBlend;
    } else if (total > 36) {
        budget = cfg.midSamples;
        leafPly = cfg.midPlies;
        leafBlend = cfg.midLeafBlend;
    } else if (total > 24) {
        budget = (cfg.midSamples + cfg.lateSamples) / 2;
        leafPly = cfg.latePlies;
        leafBlend = cfg.lateLeafBlend;
    } else {
        budget = cfg.lateSamples;
        leafPly = cfg.latePlies;
        leafBlend = cfg.lateLeafBlend;
    }

    if (budget <= 0) {
        out.chosen = out.cands[0];
        return;
    }

    // Tactical criticality check (never skip search on close/bomb/endgame-danger turns!)
    bool bombInvolved = (w[candList[0]].kind >= BOMB) ||
                        (nc > 1 && w[candList[1]].kind >= BOMB && (topSc - rootScore[candList[1]]) < 0.85f);
    bool critical = (foe <= 5 || ally <= 4 || h.size <= 5 ||
                     (p.target.kind && !friendly && (foe <= 7 || p.counts[p.leader] == 0)) ||
                     bombInvolved);
    if (!critical && cfg.skipGap > 0.f && p.finished < 2) {
        float effSkip = (total > 72) ? std::min(cfg.skipGap, 0.70f) : cfg.skipGap;
        if ((topSc - rootScore[candList[1]]) >= effSkip) {
            out.chosen = out.cands[0];
            return;
        }
    }

    // Focused candidate selection (anti-winner's-curse!)
    int maxK = (p.finished == 2) ? 6
             : (total > 72) ? std::min(nc, std::max(3, cfg.maxSearchK - 1))
             : (critical ? std::min(nc, cfg.maxSearchK + 1) : std::min(nc, cfg.maxSearchK));
    float cut = critical ? (cfg.candCut + 0.75f) : cfg.candCut;
    bool picked[MAX_WIDE12] = {};
    picked[0] = true;
    int K1 = 1;
    for (int i = 1; i < nc && K1 < maxK; ++i) {
        if (topSc - rootScore[candList[i]] <= cut) {
            picked[i] = true;
            ++K1;
        }
    }
    if (p.target.kind && p.finished < 2) {
        for (int i = 1; i < nc; ++i) {
            if (!picked[i] && w[candList[i]].kind == PASS && topSc - rootScore[candList[i]] <= cut + 1.0f) {
                picked[i] = true; break;
            }
        }
        for (int i = 1; i < nc; ++i) {
            if (!picked[i] && w[candList[i]].kind >= BOMB && topSc - rootScore[candList[i]] <= cut + 1.0f) {
                picked[i] = true; break;
            }
        }
    } else if (!p.target.kind && p.finished < 2 && (e1 == 1 || e2 == 1 || e1 == 2 || e2 == 2)) {
        int dangerLen = (e1 == 1 || e2 == 1) ? 1 : 2;
        for (int i = 1; i < nc; ++i) {
            if (!picked[i] && w[candList[i]].len != dangerLen && w[candList[i]].kind < BOMB) {
                picked[i] = true; break;
            }
        }
    }

    int activeIdx[MAX_WIDE12], numActive = 0;
    for (int i = 0; i < nc; ++i) {
        if (picked[i]) activeIdx[numActive++] = i;
    }
    if (numActive <= 1) {
        out.chosen = out.cands[0];
        return;
    }

    // 7. Paired CRN Guided-Posterior + BeliefEnergy MCMC + Phase-Adaptive Bayes-SIR & CRN-Racing!
    Deck pool(p, h);
    const int burn = std::min(pool.n, cfg.burnSwaps);
    const int gap = std::min(pool.n, cfg.gapSwaps);
    const int clen = std::max(1, cfg.chainLen);
    const int c0 = candList[activeIdx[0]];
    const CardBeliefOut *cbPtr = hasCB ? &cbOut : nullptr;
    BECache12 beCache;
    beCache.init(history, cbPtr);

    if (cfg.flatSearch == 1 && cfg.raceMinW > 0 && cfg.raceStep > 0) {
        constexpr int MAX_ACT = 8;
        if (numActive > MAX_ACT) numActive = MAX_ACT;

        int curK    = (total > 72) ? cfg.bayesEarlyK    : (total > 54 ? cfg.bayesEarlyMidK    : cfg.bayesMidK);
        int curMult = (total > 72) ? cfg.bayesEarlyMult : (total > 54 ? cfg.bayesEarlyMidMult : cfg.bayesMidMult);

        std::vector<BayesSnap12> snaps;
        bool useBayes = (bayesFast != nullptr && bh != nullptr && curK > 0 &&
                         p.finished < 2 && int(bh->moves.size()) >= 4);
        if (useBayes) bh->buildSnaps(*bayesFast, p.seat, p, curK, snaps);
        if (snaps.empty()) useBayes = false;

        double sumW[MAX_ACT] = {}, sumW2[MAX_ACT] = {}, sumWU[MAX_ACT] = {};
        double sumWNet[MAX_ACT] = {}, sumWWin[MAX_ACT] = {};
        double pairW[MAX_ACT][MAX_ACT] = {}, pairW2[MAX_ACT][MAX_ACT] = {};
        double pairWD[MAX_ACT][MAX_ACT] = {}, pairWD2[MAX_ACT][MAX_ACT] = {};
        int evalN[MAX_ACT] = {};
        bool alive[MAX_ACT] = {};
        float priorTerm[MAX_ACT] = {};
        for (int a = 0; a < numActive; ++a) {
            alive[a] = true;
            int ci = candList[activeIdx[a]];
            priorTerm[a] = cfg.searchPriorW * (rootScore[ci] - rootScore[c0])
                         + cfg.searchValW * (rootUtil[ci] - rootUtil[c0]);
        }

        auto evalBatch = [&](const std::vector<Table> &batch, const std::vector<double> &wts) {
            for (size_t wi = 0; wi < batch.size(); ++wi) {
                double wt = wts[wi];
                if (wt <= 1e-6) continue;
                double u[MAX_ACT] = {};
                for (int a = 0; a < numActive; ++a) {
                    if (!alive[a]) continue;
                    RollOut12 r = rolloutV12(batch[wi], led, w[candList[activeIdx[a]]], fast,
                                             bayesFast, cfg.rollUseBayesFast != 0, omniVal,
                                             leafPly, leafBlend, cfg.searchWinBonus);
                    ++out.rollouts;
                    u[a] = r.util;
                    sumW[a] += wt;
                    sumW2[a] += wt * wt;
                    sumWU[a] += wt * u[a];
                    sumWNet[a] += wt * r.net;
                    sumWWin[a] += wt * r.win;
                    ++evalN[a];
                }
                for (int a = 0; a < numActive; ++a) {
                    if (!alive[a]) continue;
                    for (int b = a + 1; b < numActive; ++b) {
                        if (!alive[b]) continue;
                        double d = u[a] - u[b];
                        pairW[a][b] += wt;   pairW2[a][b] += wt * wt;
                        pairWD[a][b] += wt * d;  pairWD2[a][b] += wt * d * d;
                        pairW[b][a] += wt;   pairW2[b][a] += wt * wt;
                        pairWD[b][a] -= wt * d;  pairWD2[b][a] += wt * d * d;
                    }
                }
            }
        };

        auto sampleStep = [&](int needW) {
            int mult = (useBayes && curMult > 1) ? curMult : 1;
            int poolN = needW * mult;
            std::vector<Table> candW;
            candW.reserve(poolN);
            while (int(candW.size()) < poolN) {
                if (p.finished == 2 || beliefEnergy == nullptr || cfg.beta <= 0.f) {
                    candW.push_back(sampleGuidedWorld(pool, p, h, cbPtr, cfg.guidedAlpha, rng));
                    continue;
                }
                GuidedAlloc12 chain(sampleGuidedWorld(pool, p, h, cbPtr, cfg.guidedAlpha, rng),
                                    beCache, led, cbPtr, *beliefEnergy);
                int grp = std::min(clen, poolN - int(candW.size()));
                for (int g = 0; g < grp; ++g) {
                    chain.shuffle(beCache, led, cbPtr, *beliefEnergy, rng, g == 0 ? burn : gap, cfg.beta);
                    candW.push_back(chain.world);
                }
            }
            if (!useBayes) {
                std::vector<double> ones(candW.size(), 1.0);
                evalBatch(candW, ones);
                return;
            }
            std::vector<double> lls(poolN);
            double maxLL = -1e30;
            for (int i = 0; i < poolN; ++i) {
                lls[i] = double(cfg.bayesScale) *
                         worldBayesLL12(*bayesFast, candW[i], p.seat, snaps,
                                        cfg.bayesInvTemp, cfg.bayesClip, cfg.bayesPruneHouse != 0);
                if (lls[i] > maxLL) maxLL = lls[i];
            }
            std::vector<double> wts(poolN);
            double sumE = 0.0;
            for (int i = 0; i < poolN; ++i) {
                wts[i] = std::exp(lls[i] - maxLL);
                sumE += wts[i];
            }
            if (mult <= 1) {
                double sc = double(needW) / std::max(1e-12, sumE);
                for (int i = 0; i < poolN; ++i) wts[i] *= sc;
                evalBatch(candW, wts);
            } else {
                std::vector<double> rmult(poolN, 0.0);
                double step = sumE / double(needW);
                double u = rng.uniform() * step, cum = 0.0;
                int idx = 0;
                for (int k = 0; k < needW; ++k) {
                    double target = u + k * step;
                    while (idx + 1 < poolN && cum + wts[idx] < target) {
                        cum += wts[idx];
                        ++idx;
                    }
                    rmult[idx] += 1.0;
                }
                evalBatch(candW, rmult);
            }
        };

        auto candAdvVs = [&](int a, int b, double &seOut) -> double {
            double W = pairW[a][b];
            if (W <= 1e-6) { seOut = 10.0; return -1e9; }
            double md = pairWD[a][b] / W;
            double var = std::max(0.0, pairWD2[a][b] / W - md * md);
            double neff = (W * W) / std::max(1e-12, pairW2[a][b]);
            seOut = std::sqrt(var / std::max(1.0, neff));
            return md + (priorTerm[a] - priorTerm[b]);
        };

        int done = 0;
        while (done < budget) {
            int aliveCnt = 0;
            for (int a = 0; a < numActive; ++a) aliveCnt += alive[a];
            if (aliveCnt <= 1) break;
            int step = (p.finished < 2 && budget >= cfg.raceMinW + 4)
                     ? std::min(budget - done, done == 0 ? cfg.raceMinW : cfg.raceStep)
                     : (budget - done);
            sampleStep(step);
            done += step;
            if (p.finished < 2 && done >= cfg.raceMinW && done < budget) {
                int bestA = -1;
                double bestVal = -1e9;
                for (int a = 0; a < numActive; ++a) {
                    if (!alive[a] || sumW[a] <= 1e-6) continue;
                    double val = sumWU[a] / sumW[a] + priorTerm[a];
                    if (val > bestVal) { bestVal = val; bestA = a; }
                }
                for (int a = 0; a < numActive; ++a) {
                    if (!alive[a] || a == bestA) continue;
                    double se = 0.0;
                    if (candAdvVs(bestA, a, se) > double(cfg.raceZ) * se + double(cfg.raceMargin)) {
                        alive[a] = false;
                    }
                }
            }
        }

        int pickA = 0;
        double bestVal = -1e9;
        for (int a = 0; a < numActive; ++a) {
            if (!alive[a] || sumW[a] <= 1e-6) continue;
            double val = sumWU[a] / sumW[a] + priorTerm[a];
            if (val > bestVal) { bestVal = val; pickA = a; }
        }
        if (alive[0] && pickA != 0 && p.finished < 2) {
            double se = 0.0;
            if (candAdvVs(pickA, 0, se) - double(cfg.sePenalty) * se - double(cfg.switchBias) <= 0.0) {
                pickA = 0;
            }
        }

        // Fill calibrated scores guaranteeing exact invariant: scores[chosenIdx] == 0.0f == max(scores)
        int chosenIdx = activeIdx[pickA];
        for (int i = 0; i < nc; ++i) {
            out.scores[i] = std::min(-0.01f, rootScore[candList[i]] - topSc);
        }
        for (int a = 0; a < numActive; ++a) {
            int idx = activeIdx[a];
            out.evalCount[idx] = evalN[a];
            if (sumW[a] > 1e-6) {
                out.meanNet[idx] = float(sumWNet[a] / sumW[a]);
                out.meanWin[idx] = float(sumWWin[a] / sumW[a]);
                out.meanUtil[idx] = float(sumWU[a] / sumW[a]);
            }
            if (a == pickA) {
                out.scores[idx] = 0.f;
            } else if (sumW[a] > 1e-6 && sumW[pickA] > 1e-6) {
                double se = 0.0;
                double adv = candAdvVs(a, pickA, se);
                if (pickA == 0 && p.finished < 2) {
                    adv -= double(cfg.sePenalty) * se + double(cfg.switchBias);
                }
                float sc = float(adv);
                if (!alive[a] && sc > -0.15f) sc = -0.15f;
                if (sc > 0.f) sc = 0.f;
                out.scores[idx] = sc;
            }
        }
        out.chosen = out.cands[chosenIdx];
        out.changed = (pickA != 0);
        return;
    }

    float sumDiff[MAX_WIDE12] = {}, sumDiffSq[MAX_WIDE12] = {};
    float sumNet[MAX_WIDE12] = {}, sumWin[MAX_WIDE12] = {}, sumUtil[MAX_WIDE12] = {};
    int evalN[MAX_WIDE12] = {};
    bool alive[MAX_WIDE12] = {};
    for (int a = 0; a < numActive; ++a) alive[a] = true;

    auto evalWorld = [&](const Table &world, float curBlend) {
        float refU = 0.f;
        for (int a = 0; a < numActive; ++a) {
            if (!alive[a]) continue;
            RollOut12 r = rolloutV12(world, led, w[candList[activeIdx[a]]], fast,
                                     bayesFast, cfg.rollUseBayesFast != 0, omniVal,
                                     leafPly, curBlend, cfg.searchWinBonus);
            ++out.rollouts;
            if (a == 0) refU = r.util;
            float d = r.util - refU;
            sumDiff[a] += d;
            sumDiffSq[a] += d * d;
            sumNet[a] += r.net;
            sumWin[a] += r.win;
            sumUtil[a] += r.util;
            ++evalN[a];
        }
    };

    auto runWorlds = [&](int numWorlds, float curBlend) {
        int done = 0;
        while (done < numWorlds) {
            if (p.finished == 2 || beliefEnergy == nullptr || cfg.beta <= 0.f) {
                Table w0 = sampleGuidedWorld(pool, p, h, cbPtr, cfg.guidedAlpha, rng);
                evalWorld(w0, curBlend);
                ++done;
                continue;
            }
            Table initW = sampleGuidedWorld(pool, p, h, cbPtr, cfg.guidedAlpha, rng);
            GuidedAlloc12 chain(initW, beCache, led, cbPtr, *beliefEnergy);
            int group = std::min(clen, numWorlds - done);
            for (int g = 0; g < group; ++g, ++done) {
                chain.shuffle(beCache, led, cbPtr, *beliefEnergy, rng, g == 0 ? burn : gap, cfg.beta);
                evalWorld(chain.world, curBlend);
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
                  + cfg.searchPriorW * (rootScore[ci] - rootScore[c0])
                  + cfg.searchValW * (rootUtil[ci] - rootUtil[c0]);
        if (withSe) adv -= cfg.sePenalty * se + cfg.switchBias;
        return adv;
    };

    if (cfg.flatSearch == 2 && p.finished < 2 && total > 36 && budget >= 24) {
        int W1 = budget / 2;
        float s1Blend = (omniVal != nullptr && leafPly > 0 && leafBlend > 0.f) ? 1.0f : leafBlend;
        runWorlds(W1, s1Blend);
        if (numActive > 4) {
            int ord[MAX_WIDE12], rn = 0;
            for (int a = 1; a < numActive; ++a) ord[rn++] = a;
            std::sort(ord, ord + rn, [&](int x, int y) { return candScore(x, false) > candScore(y, false); });
            for (int a = 1; a < numActive; ++a) alive[a] = false;
            int keep = std::min(rn, 3);
            for (int j = 0; j < keep; ++j) alive[ord[j]] = true;
        }
        runWorlds(budget - W1, leafBlend);
    } else if (cfg.flatSearch == 0 && p.finished < 2 && total > 36 && numActive > 4 && budget >= 24) {
        int W1 = budget / 2;
        runWorlds(W1, leafBlend);
        int ord[MAX_WIDE12], rn = 0;
        for (int a = 1; a < numActive; ++a) ord[rn++] = a;
        std::sort(ord, ord + rn, [&](int x, int y) { return candScore(x, false) > candScore(y, false); });
        for (int a = 1; a < numActive; ++a) alive[a] = false;
        int keep = std::min(rn, 3);
        for (int j = 0; j < keep; ++j) alive[ord[j]] = true;
        runWorlds(budget - W1, leafBlend);
    } else {
        runWorlds(budget, leafBlend);
    }

    int pickA = 0;
    float bestAdv = 0.f;
    for (int a = 0; a < numActive; ++a) {
        int idx = activeIdx[a];
        out.evalCount[idx] = evalN[a];
        if (evalN[a] > 0) {
            out.meanNet[idx] = sumNet[a] / float(evalN[a]);
            out.meanWin[idx] = sumWin[a] / float(evalN[a]);
            out.meanUtil[idx] = sumUtil[a] / float(evalN[a]);
        }
        if (a > 0 && alive[a] && evalN[a] > 0) {
            float adv = candScore(a, p.finished < 2);
            out.scores[idx] = adv;
            if (adv > bestAdv) {
                bestAdv = adv;
                pickA = a;
            }
        }
    }
    out.scores[0] = 0.f;
    int chosenIdx = activeIdx[pickA];
    float chosenSc = out.scores[chosenIdx];
    for (int i = 0; i < nc; ++i) out.scores[i] -= chosenSc;
    out.chosen = out.cands[chosenIdx];
    out.changed = (pickA != 0);
}

} // namespace v12

extern "C" int v12_cb_params()         { return v12::CB_PARAMS; }
extern "C" int v12_be_params()         { return v12::BE_PARAMS; }
extern "C" int v12_fast_params()       { return v12::FAST12_PARAMS; }
extern "C" int v12_bayes_fast_params() { return v12::BF_PARAMS; }
extern "C" int v12_omni_params()       { return v12::OV_PARAMS; }
extern "C" int v12_setcore_params()    { return v12::SETCORE_PARAMS; }

extern "C" int choose_v12(const ten::Prior *prior, const ten::Trained *v10nets,
                          const ten::Settings *v10cfg, const v12::FastNet12 *fast,
                          const v12::BayesFastNet12 *bayesFast,
                          const v12::CardBeliefNet12 *cardBelief, const v12::BeliefEnergyNet12 *beliefEnergy,
                          const v12::OmniValNet12 *omniVal,
                          const v12::SetCoreNet12 *coreNets, int numCore,
                          const v12::V12Config *cfg, int level, int start,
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
    v12::Ledger12 led;
    v12::BayesHistory12 bh;
    bh.reserve(length);
    for (int i = 0; i < length; ++i) {
        if (p.seat >= 4 || past[i].kind > gd::KINGS || past[i].len > 10) return -2;
        bh.push(p, led, past[i]);
        history.record(p, past[i]);
        recent.record(p, past[i]);
        led.record(p, past[i]);
        p.play(past[i]);
    }
    if (p.seat != seat || p.counts[seat] != count) return -3;
    gd::Hand h;
    for (int i = 0; i < count; ++i) h.add(hand[i], level);
    gd::Random rng{key ? key : 1ULL};
    v12::V12Result res;
    v12::runV12(*prior, v10nets, *v10cfg, *fast, cardBelief, beliefEnergy, omniVal,
                coreNets, numCore, *cfg, p, h, history, recent, led, rng, res,
                bayesFast, &bh);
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
