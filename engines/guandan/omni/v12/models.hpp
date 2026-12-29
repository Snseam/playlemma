// GD108-V12 Neural Models & Feature Encoders:
// 1. CardBeliefNet12:   224 -> 128 -> 96 -> 66 (per-seat rank posterior + threat probs, runs ONCE/turn)
// 2. BeliefEnergyNet12: 112 -> 32 -> 1 + linear (joint-hand MCMC energy with CardBelief anchor & DP coherence)
// 3. FastNet12:         FS=128, FA=80 -> 80 -> 32 -> 1 + skip + sv (upgraded factorized rollout policy)
// 4. OmniValNet12:      144 -> 160 -> 96 -> 10 (4-hand omniscient value net for low-variance hybrid rollouts!)
// 5. WideChoices12:     Generator12 + distinct-suit flush preservation + DP & FastNet12 candidate recall
// 6. SetCoreNet12:      672-dim Set-Aware Cross-Candidate Attention Residual Network (3-member ensemble)
#pragma once
#include "solvers.hpp"

namespace v12 {
using namespace gd;

// Fast ReLU dense layer (auto-vectorizes cleanly with NEON / AVX2)
template <int N, int M>
inline void reluLayer(const float * __restrict__ x, const float (&w)[N][M],
                      const float * __restrict__ b, float * __restrict__ y, bool relu) {
    std::copy_n(b, M, y);
    for (int i = 0; i < N; ++i) {
        float v = x[i];
        if (v != 0.f) {
            const float * __restrict__ row = w[i];
            for (int j = 0; j < M; ++j) y[j] += v * row[j];
        }
    }
    if (relu) {
        for (int j = 0; j < M; ++j) y[j] = y[j] > 0.f ? y[j] : 0.f;
    }
}

inline float sigmoidf(float x) {
    return 1.f / (1.f + std::exp(-std::clamp(x, -20.f, 20.f)));
}

// ============================================================================
// 1. CardBeliefNet12 (224 -> 128 -> 96 -> 66)
// Predicts marginal posterior P(seat j holds unseen rank slot s) and 6 threats per seat!
// ============================================================================
constexpr int CB_IN = 224;
constexpr int CB_H1 = 128;
constexpr int CB_H2 = 96;
constexpr int CB_OUT = 66; // 16*3 card logits + 3*6 threat logits

struct CardBeliefOut {
    float cardProb[16][3] = {}; // [slot 0..14=ranks, 15=wild][j=0(LHO),1(Mate),2(RHO)]
    float threat[3][6] = {};    // [j][0=bomb4, 1=strongBomb, 2=flush, 3=highSingle, 4=highPair, 5=closeExit]
};

struct CardBeliefNet12 {
    float w1[CB_IN][CB_H1];
    float b1[CB_H1];
    float w2[CB_H1][CB_H2];
    float b2[CB_H2];
    float w3[CB_H2][CB_OUT];
    float b3[CB_OUT];

    void forward(const float *x, const Public &p, const ten::Outside &o, CardBeliefOut &out) const {
        alignas(32) float h1[CB_H1];
        alignas(32) float h2[CB_H2];
        alignas(32) float y[CB_OUT];
        reluLayer(x, w1, b1, h1, true);
        reluLayer(h1, w2, b2, h2, true);
        reluLayer(h2, w3, b3, y, false);

        out = {};
        int active[3];
        for (int j = 0; j < 3; ++j) active[j] = (p.counts[(p.seat + j + 1) & 3] > 0);
        int unseenSlot[16] = {};
        for (int r = 2; r <= 16; ++r) unseenSlot[powerSlot(r, p.level)] = o.n[r];
        unseenSlot[15] = o.wild;

        for (int s = 0; s < 16; ++s) {
            if (unseenSlot[s] <= 0) continue;
            float mx = -1e30f;
            for (int j = 0; j < 3; ++j) {
                if (active[j]) mx = std::max(mx, y[s * 3 + j]);
            }
            float sum = 0.f;
            for (int j = 0; j < 3; ++j) {
                if (active[j]) {
                    float e = std::exp(y[s * 3 + j] - mx);
                    out.cardProb[s][j] = e;
                    sum += e;
                }
            }
            if (sum > 0.f) {
                for (int j = 0; j < 3; ++j) out.cardProb[s][j] /= sum;
            }
        }
        for (int j = 0; j < 3; ++j) {
            if (!active[j]) continue;
            for (int t = 0; t < 6; ++t) {
                out.threat[j][t] = sigmoidf(y[48 + j * 6 + t]);
            }
        }
    }
};
constexpr int CB_PARAMS = CB_IN * CB_H1 + CB_H1 + CB_H1 * CB_H2 + CB_H2 + CB_H2 * CB_OUT + CB_OUT;
static_assert(sizeof(CardBeliefNet12) == CB_PARAMS * sizeof(float));

inline void encodeCardBelief(const Public &p, const Hand &h, const Ledger12 &led,
                             const ten::Outside &o, float *x) {
    std::memset(x, 0, CB_IN * sizeof(float));
    int s = p.seat, l = p.level;
    // 0..15: unseen pool rank counts + wild
    for (int r = 2; r <= 16; ++r) {
        int slot = powerSlot(r, l);
        x[slot] = o.n[r] * (r >= 15 ? 0.5f : 0.125f);
        x[16 + slot] = h.n[r] * (r >= 15 ? 0.5f : 0.25f);
        for (int j = 0; j < 3; ++j) {
            int other = (s + j + 1) & 3;
            x[32 + j * 16 + slot] = p.shown[other][r] * (r >= 15 ? 0.5f : 0.25f);
        }
    }
    x[15] = o.wild * 0.5f;
    x[31] = h.wild * 0.5f;
    for (int j = 0; j < 3; ++j) {
        int other = (s + j + 1) & 3;
        x[32 + j * 16 + 15] = led.shownWilds[other] * 0.5f;
    }

    // 80..151: 3 seats x 24 public ledger signals
    float invUnseen = o.total > 0 ? 1.f / float(o.total) : 0.f;
    for (int j = 0; j < 3; ++j) {
        int other = (s + j + 1) & 3;
        int cnt = p.counts[other];
        float *z = x + 80 + j * 24;
        z[0] = cnt / 27.f;
        z[1] = (cnt == 0);
        z[2] = (cnt == 1);
        z[3] = (cnt == 2);
        z[4] = (cnt > 0 && cnt <= 5);
        z[5] = cnt * invUnseen;
        z[6] = led.passCeil[other][SINGLE] ? (18 - led.passCeil[other][SINGLE]) / 16.f : 0.f;
        z[7] = led.passCeil[other][PAIR] ? (18 - led.passCeil[other][PAIR]) / 16.f : 0.f;
        z[8] = led.passCeil[other][TRIPLE] ? (18 - led.passCeil[other][TRIPLE]) / 16.f : 0.f;
        z[9] = led.passCeil[other][HOUSE] ? (18 - led.passCeil[other][HOUSE]) / 16.f : 0.f;
        z[10] = led.passCeil[other][STRAIGHT] ? (18 - led.passCeil[other][STRAIGHT]) / 16.f : 0.f;
        z[11] = led.passCeil[other][BOMB] ? (220 - led.passCeil[other][BOMB]) / 200.f : 0.f;
        z[12] = led.passLateCeil[other][SINGLE] ? (18 - led.passLateCeil[other][SINGLE]) / 16.f : 0.f;
        z[13] = led.passLateCeil[other][PAIR] ? (18 - led.passLateCeil[other][PAIR]) / 16.f : 0.f;
        z[14] = led.passLateCeil[other][HOUSE] ? (18 - led.passLateCeil[other][HOUSE]) / 16.f : 0.f;
        z[15] = led.passLateCeil[other][BOMB] ? (220 - led.passLateCeil[other][BOMB]) / 200.f : 0.f;
        z[16] = std::min(4, int(led.passUrgentNoBomb[other])) * 0.25f;
        z[17] = std::min(4, int(led.bombsPlayed[other])) * 0.25f;
        z[18] = std::min(8, int(led.leadsWon[other])) * 0.125f;
        z[19] = std::min(4, int(led.partnerTakeover[other])) * 0.25f;
        z[20] = std::min(4, int(led.leadKindCnt[other][SINGLE])) * 0.25f;
        z[21] = std::min(4, int(led.leadKindCnt[other][PAIR])) * 0.25f;
        z[22] = std::min(4, int(led.leadKindCnt[other][HOUSE])) * 0.25f;
        z[23] = std::min(4, int(led.leadKindCnt[other][STRAIGHT])) * 0.25f;
    }

    // 152..175: Global table state (24 dims)
    int total = o.total + h.size;
    x[152] = total / 108.f;
    x[153] = p.finished * 0.5f;
    x[154] = (!p.target.kind);
    x[155] = (p.leader == (s ^ 2));
    if (p.target.kind && p.leader < 4) x[156 + ((p.leader + 4 - s) & 3)] = 1.f; // 156..159
    x[160] = p.passes * 0.333f;
    if (p.target.kind > 0 && p.target.kind <= 10) x[160 + p.target.kind] = 1.f; // 161..170
    x[171] = p.target.kind ? p.target.high(l) / 17.f : 0.f;
    x[172] = p.target.len / 10.f;
    x[173] = (p.finished > 0 && !((p.order[0] ^ s) & 1));
    x[174] = (p.finished > 0 && ((p.order[0] ^ s) & 1));
    x[175] = o.total / 81.f;

    // 176..223: 8 most recent actions x 6 features = 48 dims
    int nRec = std::min(8, led.ringCount);
    for (int i = 0; i < nRec; ++i) {
        const ActionRec &a = led.ring[i];
        float *z = x + 176 + i * 6;
        int rel = (a.seat + 4 - s) & 3;
        z[0] = (rel == 1);
        z[1] = (rel == 2);
        z[2] = (rel == 3);
        z[3] = (a.kind == PASS);
        z[4] = a.power / 17.f;
        z[5] = a.len / 10.f;
    }
}

// ============================================================================
// 2. BeliefEnergyNet12 (112 -> 32 -> 1 + linear)
// Full-history joint-hand energy model anchored to CardBeliefNet12 posterior!
// ============================================================================
constexpr int BE_IN = 112;
constexpr int BE_H = 32;

struct BeliefEnergyNet12 {
    float w1[BE_IN][BE_H];
    float b1[BE_H];
    float w2[BE_H];
    float linear[BE_IN];

    float eval(const float * __restrict__ x) const {
        float q = 0.f;
        alignas(64) float h[BE_H];
        std::copy_n(b1, BE_H, h);
        float * __restrict__ hp = h;
        for (int i = 0; i < BE_IN; ++i) {
            float v = x[i];
            if (v != 0.f) {
                q += linear[i] * v;
                const float * __restrict__ row = w1[i];
                for (int j = 0; j < BE_H; ++j) hp[j] += v * row[j];
            }
        }
        for (int j = 0; j < BE_H; ++j) {
            float act = hp[j] > 0.f ? hp[j] : 0.f;
            q += w2[j] * act;
        }
        return q;
    }
};
constexpr int BE_PARAMS = BE_IN * BE_H + BE_H + BE_H + BE_IN;
static_assert(sizeof(BeliefEnergyNet12) == BE_PARAMS * sizeof(float));

inline void encodeBeliefEnergy(const Log &log, const Ledger12 &led, const Public &p,
                               const Hand &h, int s, const CardBeliefOut *cb, float *x) {
    std::memset(x, 0, BE_IN * sizeof(float));
    if (!h.size) return;

    // 0..47: Proven V8 belief features
    Evidence ev;
    log.features(ev, p, h, s);
    std::copy_n(ev.x, 48, x);

    int l = p.level;
    Shape z = profile(h, l);
    int pcS = led.passCeil[s][SINGLE], pcP = led.passCeil[s][PAIR];
    int pcT = led.passCeil[s][TRIPLE], pcH = led.passCeil[s][HOUSE];
    int pcSt = led.passCeil[s][STRAIGHT], pcB = led.passCeil[s][BOMB];
    int lpS = led.passLateCeil[s][SINGLE], lpP = led.passLateCeil[s][PAIR];
    int lpT = led.passLateCeil[s][TRIPLE], lpH = led.passLateCeil[s][HOUSE];
    int lpSt = led.passLateCeil[s][STRAIGHT], lpB = led.passLateCeil[s][BOMB];

    int aboveS = 0, aboveCheapS = 0, aboveP = 0, aboveCheapP = 0, aboveT = 0, aboveH = 0;
    int lateAboveS = 0, lateAboveP = 0, lateAboveT = 0, lateAboveH = 0;
    int maxBombTier = 0, nBombs = z.bombs;
    int maxSinglePow = 0, maxPairPow = 0;
    for (int r = 2; r <= 16; ++r) {
        int c = h.n[r];
        if (!c) continue;
        int v = power(r, l);
        maxSinglePow = std::max(maxSinglePow, v);
        if (c >= 2 || (r < 15 && c + h.wild >= 2)) maxPairPow = std::max(maxPairPow, v);
        if (pcS && v > pcS) {
            if (c == 1) { ++aboveS; if (v < 15) ++aboveCheapS; }
            else if (v >= 15) ++aboveS;
        }
        if (lpS && v > lpS) {
            if (c == 1 || v >= 15) ++lateAboveS;
        }
        if (pcP && v > pcP && c >= 2) {
            if (c == 2) { ++aboveP; if (v < 15) ++aboveCheapP; }
            else ++aboveP;
        }
        if (lpP && v > lpP && c >= 2) ++lateAboveP;
        if (pcT && v > pcT && c == 3) ++aboveT;
        if (lpT && v > lpT && c == 3) ++lateAboveT;
        if (pcH && v > pcH && c == 3) ++aboveH;
        if (lpH && v > lpH && c == 3) ++lateAboveH;
        if (c >= 4) {
            int tier = c + (c >= 6);
            maxBombTier = std::max(maxBombTier, tier * 18 + v);
        }
    }
    if (h.n[15] + h.n[16] == 4) maxBombTier = 12 * 18;
    // Also check wild-assisted 4-bomb or flush for maxBombTier
    if (h.wild > 0) {
        for (int r = 2; r <= 14; ++r) {
            if (h.n[r] + h.wild >= 4) {
                int len = h.n[r] + h.wild;
                int tier = len + (len >= 6);
                maxBombTier = std::max(maxBombTier, tier * 18 + power(r, l));
            }
        }
    }
    bool hasStraightAbove = false, hasLateStraightAbove = false, hasFlush = false;
    if (h.size >= 5) {
        unsigned m = 0;
        for (int r = 2; r <= 14; ++r) if (h.n[r]) m |= 1u << r;
        if (pcSt) {
            for (int e = pcSt + 1; e <= 14; ++e) {
                if (pop(m & run(e, 5)) + h.wild >= 5) { hasStraightAbove = true; break; }
            }
        }
        if (lpSt) {
            for (int e = lpSt + 1; e <= 14; ++e) {
                if (pop(m & run(e, 5)) + h.wild >= 5) { hasLateStraightAbove = true; break; }
            }
        }
        for (int su = 0; su < 4 && !hasFlush; ++su) {
            if (pop(h.suit[su]) + h.wild < 5) continue;
            for (int e = 5; e <= 14; ++e) {
                if (pop(h.suit[su] & run(e, 5)) + h.wild >= 5) {
                    hasFlush = true;
                    maxBombTier = std::max(maxBombTier, 6 * 18 + e);
                    break;
                }
            }
        }
    }

    // 48..71: Proven V11 Ledger features
    float urg = std::min(4, int(led.passUrgentNoBomb[s])) * 0.25f;
    x[48] = aboveS * 0.33f;
    x[49] = aboveCheapS * 0.5f;
    x[50] = aboveP * 0.5f;
    x[51] = aboveCheapP * 0.5f;
    x[52] = aboveT * 0.5f;
    x[53] = aboveH * 0.5f;
    x[54] = hasStraightAbove;
    x[55] = (pcB > 0 && maxBombTier > pcB);
    x[56] = urg * (nBombs > 0);
    x[57] = urg * nBombs;
    x[58] = urg * (z.strong > 0);
    x[59] = urg * (h.n[16] + h.n[15]) * 0.5f;
    x[60] = (h.size <= 5 && z.last);
    x[61] = (h.size <= 5 && !z.last);
    x[62] = (h.size <= 8 && z.rounds <= 2);
    x[63] = (led.bombsPlayed[s] > 0) * z.burden * 0.15f;
    x[64] = (led.bombsPlayed[s] > 0) * z.loose * 0.2f;
    x[65] = (led.bombsPlayed[s] > 0) * z.last;
    x[66] = (led.lastKind[s] == SINGLE) * (z.loose * 0.2f);
    x[67] = (led.lastKind[s] == PAIR) * (z.pairs * 0.25f);
    x[68] = (led.lastKind[s] == HOUSE) * (z.triples * 0.33f);
    x[69] = (h.wild > 0) * (1.f - h.size / 27.f);
    x[70] = (h.wild == 2);
    x[71] = (p.counts[s] <= 3) * (h.n[16] + h.n[15] + h.wild) * 0.33f;

    // 72..77: Late-game pass-ceiling violations (much sharper evidence!)
    x[72] = lateAboveS * 0.5f;
    x[73] = lateAboveP * 0.5f;
    x[74] = lateAboveT * 0.5f;
    x[75] = lateAboveH * 0.5f;
    x[76] = hasLateStraightAbove;
    x[77] = (lpB > 0 && maxBombTier > lpB);

    // 78..85: CardBeliefNet12 posterior alignment (if available)
    if (cb != nullptr) {
        int relJ = ((s + 4 - p.seat) & 3) - 1; // 0=LHO, 1=Mate, 2=RHO
        if (relJ >= 0 && relJ < 3) {
            float logLik = 0.f;
            for (int r = 2; r <= 16; ++r) {
                if (h.n[r]) {
                    float pr = cb->cardProb[powerSlot(r, l)][relJ];
                    logLik += float(h.n[r]) * std::log(std::max(0.02f, pr));
                }
            }
            float wildLik = h.wild ? float(h.wild) * std::log(std::max(0.02f, cb->cardProb[15][relJ])) : 0.f;
            x[78] = std::clamp(logLik * 0.05f, -4.f, 0.f);
            x[79] = std::clamp(wildLik * 0.25f, -2.f, 0.f);
            x[80] = ((nBombs > 0) ? 1.f : -1.f) * (cb->threat[relJ][0] - 0.5f);
            x[81] = ((z.strong > 0) ? 1.f : -1.f) * (cb->threat[relJ][1] - 0.5f);
            x[82] = (hasFlush ? 1.f : -1.f) * (cb->threat[relJ][2] - 0.5f);
            x[83] = ((maxSinglePow >= 15) ? 1.f : -1.f) * (cb->threat[relJ][3] - 0.5f);
            x[84] = ((maxPairPow >= 14) ? 1.f : -1.f) * (cb->threat[relJ][4] - 0.5f);
            x[85] = ((z.rounds <= 2) ? 1.f : -1.f) * (cb->threat[relJ][5] - 0.5f);
        }
    }

    // 86..97: Lead preference & partner-takeover consistency
    x[86] = (led.leadKindCnt[s][SINGLE] > 0) * (z.loose * 0.2f);
    x[87] = (led.leadKindCnt[s][PAIR] > 0) * (z.pairs * 0.25f);
    x[88] = (led.leadKindCnt[s][HOUSE] > 0) * (z.triples * 0.33f);
    x[89] = (led.leadKindCnt[s][STRAIGHT] > 0) * (z.sequences * 0.5f);
    x[90] = (led.partnerTakeover[s] > 0) * (z.rounds * 0.12f);
    x[91] = (led.partnerTakeover[s] > 0) * (z.bombs * 0.5f);
    x[92] = (led.partnerTakeover[s] > 0) * z.last;
    x[93] = (led.passMateCeil[s][SINGLE] > 0 && maxSinglePow > led.passMateCeil[s][SINGLE]);
    x[94] = (led.passMateCeil[s][PAIR] > 0 && maxPairPow > led.passMateCeil[s][PAIR]);
    x[95] = (led.leadsWon[s] >= 2) * (z.controls * 0.25f);
    x[96] = (led.leadsWon[s] == 0 && led.totalSteps >= 24) * (z.bombs * 0.5f);
    x[97] = (led.leadsWon[s] == 0 && led.totalSteps >= 24) * (z.powerSum * 0.2f);

    // 98..111: Deeper hand-coherence & card distribution features (14 dims)
    int distinctRanks = 0, singleLow = 0, highSingles = 0, highPairs = 0;
    for (int r = 2; r <= 16; ++r) {
        if (!h.n[r]) continue;
        ++distinctRanks;
        int v = power(r, l);
        if (h.n[r] == 1 && v <= 9) ++singleLow;
        if (h.n[r] == 1 && v >= 15) ++highSingles;
        if (h.n[r] >= 2 && v >= 14) ++highPairs;
    }
    x[98] = distinctRanks / 15.f;
    x[99] = singleLow * 0.25f;
    x[100] = highSingles * 0.33f;
    x[101] = highPairs * 0.33f;
    x[102] = hasFlush;
    x[103] = (h.n[15] + h.n[16] == 4);
    x[104] = (h.n[16] == 2);
    x[105] = (h.n[15] == 2);
    x[106] = (h.n[l] >= 3);
    x[107] = (z.rounds <= z.bombs + 1);
    x[108] = (z.rounds <= z.bombs + 2 && h.size <= 12);
    x[109] = urg * (h.wild > 0);
    x[110] = (p.counts[s] <= 6 && z.loose >= 3);
    x[111] = (p.counts[s] == 1 && maxSinglePow >= 15);
}

// ============================================================================
// 2b. Fast Exact Belief-Energy Cache (0.00e+00 bit-exact vs encodeBeliefEnergy)
// Precomputes last 7 public events per seat + log(cardProb) LUT ONCE per turn!
// ============================================================================
struct BECache12 {
    Event ev[4][7];
    int nEv[4] = {};
    float logProb[16][3] = {};

    void init(const Log &log, const CardBeliefOut *cb) {
        for (int s = 0; s < 4; ++s) nEv[s] = 0;
        for (int i = log.n - 1; i >= 0; --i) {
            int s = log.event[i].seat;
            if (nEv[s] < 7) ev[s][nEv[s]++] = log.event[i];
        }
        if (cb != nullptr) {
            for (int slot = 0; slot < 16; ++slot) {
                for (int j = 0; j < 3; ++j) {
                    logProb[slot][j] = std::log(std::max(0.02f, cb->cardProb[slot][j]));
                }
            }
        }
    }
};

// ============================================================================
// 3. FastNet12: Upgraded Factorized Rollout Policy + State Value
// FS = 128, FA = 80, FH1 = 80, FH2 = 32 (pure ReLU SIMD, ~2.8 us/ply!)
// ============================================================================
constexpr int FS12 = 128;
constexpr int FA12 = 80;
constexpr int FH1_12 = 80;
constexpr int FH2_12 = 32;

struct FastNet12 {
    float ws[FS12][FH1_12];
    float b1[FH1_12];
    float wa[FA12][FH1_12];
    float w2[FH1_12][FH2_12];
    float b2[FH2_12];
    float w3[FH2_12];
    float b3;
    float skip[FA12];
    float wv[FH1_12];
    float bv;
};
constexpr int FAST12_PARAMS =
    FS12 * FH1_12 + FH1_12 + FA12 * FH1_12 + FH1_12 * FH2_12 + FH2_12 + FH2_12 + 1 + FA12 + FH1_12 + 1;
static_assert(sizeof(FastNet12) == FAST12_PARAMS * sizeof(float));

inline Shape profileFast12(const Hand &h, int l, bool mayFlush, bool mayStraight) {
    Shape z;
    if (!h.size) return z;
    int w = h.wild;
    byte n[17];
    std::memcpy(n, h.n, sizeof n);
    if (h.size <= 10) z.last = one(h);
    auto reserve = [&](int p, int k) {
        ++z.bombs; ++z.rounds;
        z.strong += k >= 6;
        z.controls += 1.0f;
        z.burden -= .65f + .018f * p + .12f * (k - 4);
    };
    if (n[15] + n[16] == 4) { reserve(17, 10); n[15] = n[16] = 0; }
    for (int r = 2; r <= 14; ++r) if (n[r] >= 4) {
        reserve(power(r, l), n[r]); n[r] = 0;
    }
    if (mayFlush && h.size >= 5) {
        unsigned have = 0;
        for (int r = 2; r <= 14; ++r) have |= unsigned(n[r] > 0) << r;
        for (int need = 0; need <= std::min(w, 1); ++need) {
            for (int s = 0; s < 4 && need <= w; ++s) {
                unsigned avail = h.suit[s] & have;
                if (pop(avail) + need < 5 || (!need && !sequence(avail, 5))) continue;
                for (int e = 14; e >= 5 && need <= w; --e) {
                    unsigned match = avail & run(e, 5);
                    if (pop(match) != 5 - need) continue;
                    w -= need; reserve(e, 6); avail &= ~match;
                    for (; match; match &= match - 1) {
                        int r = first(match);
                        if (!--n[r]) have &= ~(1u << r);
                    }
                }
            }
        }
    }
    if (w > 0) {
        for (int k = 3; k >= 2 && w >= 4 - k; --k)
            for (int r = 2; r <= 14 && w >= 4 - k; ++r)
                if (n[r] == k) { reserve(power(r, l), 4); n[r] = 0; w -= 4 - k; }
    }
    if (mayStraight && h.size >= 5) {
        unsigned m = 0, single = 0;
        for (int r = 2; r <= 14; ++r) if (n[r]) {
            m |= 1u << r; single |= unsigned(n[r] == 1) << r;
        }
        if (sequence(m, 5)) for (int e = 5; e <= 14; ++e) {
            unsigned a = run(e, 5);
            if ((a & m) != a || pop(a & single) < 3) continue;
            ++z.sequences; ++z.rounds; z.burden += .79f - .025f * e;
            for (; a; a &= a - 1) {
                int r = first(a); --n[r];
                if (!n[r]) m &= ~(1u << r);
                else if (n[r] == 1) single |= 1u << r;
            }
        }
    }
    unsigned pairs = 0, trips = 0;
    float paircost[16]; int np = 0;
    for (int r = 2; r <= 16; ++r) if (n[r]) {
        int v = power(r, l);
        float strength = std::max(0, v - 9) * .07f + std::max(0, v - 13) * .12f;
        z.powerSum += strength * n[r];
        ++z.rounds;
        if (n[r] == 1) {
            z.loose++; z.small += v < 11;
            z.burden += 1.27f - .026f * v - strength;
            z.controls += v >= 15 ? .5f : 0;
        } else if (n[r] == 2) {
            ++z.pairs; pairs |= 1u << r;
            float cost = 1.16f - .035f * v - strength * .99f;
            z.burden += cost; paircost[np++] = cost;
            z.controls += v >= 14 ? .6f : 0;
        } else {
            ++z.triples; trips |= 1u << r;
            z.burden += .94f - .035f * v - .75f * strength;
            z.controls += v >= 13 ? .6f : 0;
        }
    }
    int houses = std::min(z.triples, np);
    for (int i = 0; i < houses; ++i) {
        int p = i;
        for (int j = i + 1; j < np; ++j) if (paircost[j] > paircost[p]) p = j;
        std::swap(paircost[p], paircost[i]);
        z.burden -= std::max(0.f, paircost[i]); --z.rounds;
    }
    if (np - houses >= 2 && sequence(pairs & 0x7ffcu, 3)) {
        z.burden -= houses ? .55f : 1.08f; z.rounds -= houses ? 1 : 2; z.sequences++;
    }
    if (z.triples > houses && sequence(trips, 2)) {
        z.burden -= .54f; --z.rounds; z.sequences++;
    }
    if (w) { z.burden -= .59f * w; z.controls += .60f * w; z.powerSum += w; }
    if (z.last) { z.rounds = 1; z.burden = std::min(.53f, z.burden); }
    z.rounds = std::max(z.rounds, 1);
    return z;
}

inline Shape fastProfileExact(const Hand &h, int l) {
    if (h.size < 5) return profileFast12(h, l, false, false);
    int w = h.wild;
    bool mayFlush = false;
    for (int su = 0; su < 4; ++su) {
        if (pop(h.suit[su]) + w >= 5) { mayFlush = true; break; }
    }
    int distinct = 0;
    for (int r = 2; r <= 14; ++r) distinct += (h.n[r] > 0);
    return profileFast12(h, l, mayFlush, distinct + w >= 5);
}

// Zero-Hand-copy bit-exact profileFast12 when !mayFlush && size > 10.
inline Shape profileFast12NoFlush(const byte nIn[17], int w, int size, int l, bool mayStraight) {
    Shape z;
    if (!size) return z;
    byte n[17];
    std::memcpy(n, nIn, 17);
    auto reserve = [&](int p, int k) {
        ++z.bombs; ++z.rounds;
        z.strong += k >= 6;
        z.controls += 1.0f;
        z.burden -= .65f + .018f * p + .12f * (k - 4);
    };
    if (n[15] + n[16] == 4) { reserve(17, 10); n[15] = n[16] = 0; }
    for (int r = 2; r <= 14; ++r) if (n[r] >= 4) { reserve(power(r, l), n[r]); n[r] = 0; }
    if (w > 0) {
        for (int k = 3; k >= 2 && w >= 4 - k; --k)
            for (int r = 2; r <= 14 && w >= 4 - k; ++r)
                if (n[r] == k) { reserve(power(r, l), 4); n[r] = 0; w -= 4 - k; }
    }
    if (mayStraight && size >= 5) {
        unsigned m = 0, single = 0;
        for (int r = 2; r <= 14; ++r) if (n[r]) {
            m |= 1u << r; single |= unsigned(n[r] == 1) << r;
        }
        if (sequence(m, 5)) for (int e = 5; e <= 14; ++e) {
            unsigned a = run(e, 5);
            if ((a & m) != a || pop(a & single) < 3) continue;
            ++z.sequences; ++z.rounds; z.burden += .79f - .025f * e;
            for (; a; a &= a - 1) {
                int r = first(a); --n[r];
                if (!n[r]) m &= ~(1u << r);
                else if (n[r] == 1) single |= 1u << r;
            }
        }
    }
    unsigned pairs = 0, trips = 0;
    float paircost[16]; int np = 0;
    for (int r = 2; r <= 16; ++r) if (n[r]) {
        int v = power(r, l);
        float strength = std::max(0, v - 9) * .07f + std::max(0, v - 13) * .12f;
        z.powerSum += strength * n[r]; ++z.rounds;
        if (n[r] == 1) {
            z.loose++; z.small += v < 11;
            z.burden += 1.27f - .026f * v - strength;
            z.controls += v >= 15 ? .5f : 0;
        } else if (n[r] == 2) {
            ++z.pairs; pairs |= 1u << r;
            float cost = 1.16f - .035f * v - strength * .99f;
            z.burden += cost; paircost[np++] = cost;
            z.controls += v >= 14 ? .6f : 0;
        } else {
            ++z.triples; trips |= 1u << r;
            z.burden += .94f - .035f * v - .75f * strength;
            z.controls += v >= 13 ? .6f : 0;
        }
    }
    int houses = std::min(z.triples, np);
    for (int i = 0; i < houses; ++i) {
        int p = i;
        for (int j = i + 1; j < np; ++j) if (paircost[j] > paircost[p]) p = j;
        std::swap(paircost[p], paircost[i]);
        z.burden -= std::max(0.f, paircost[i]); --z.rounds;
    }
    if (np - houses >= 2 && sequence(pairs & 0x7ffcu, 3)) {
        z.burden -= houses ? .55f : 1.08f; z.rounds -= houses ? 1 : 2; z.sequences++;
    }
    if (z.triples > houses && sequence(trips, 2)) {
        z.burden -= .54f; --z.rounds; z.sequences++;
    }
    if (w) { z.burden -= .59f * w; z.controls += .60f * w; z.powerSum += w; }
    z.rounds = std::max(z.rounds, 1);
    return z;
}

// Fast exact move generator skipping flush-protection sort when !mayFlush.
// Optional pruneLeadHouse prunes dominated high-pair houses on >=12-card free leads inside Bayes LL.
inline void genMovesFast12(const Hand &h, int l, const Move &t, bool &mayFlushOut, bool &mayStraightOut,
                           List &out, bool pruneLeadHouse = false, int keepHouseRank = -1, int keepHousePair = -1) {
    mayFlushOut = false;
    mayStraightOut = false;
    if (h.size >= 5) {
        int w = h.wild;
        for (int su = 0; su < 4 && !mayFlushOut; ++su) {
            if (pop(h.suit[su]) + w >= 5) {
                for (int e = 5; e <= 14; ++e) {
                    if (pop(h.suit[su] & run(e, 5)) + w >= 5) { mayFlushOut = true; break; }
                }
            }
        }
        unsigned rm = 0;
        for (int r = 2; r <= 14; ++r) if (h.n[r]) rm |= 1u << r;
        mayStraightOut = sequence(rm, 5);
    }
    if (mayFlushOut) {
        Generator12(h, l, t).fill(out);
        if (pruneLeadHouse && !t.kind && h.size >= 12) {
            int lowPairs[2] = {-1, -1}, lowPow[2] = {99, 99};
            for (int p = 2; p <= 16; ++p) {
                if (h.n[p] + (p < 15 ? h.wild : 0) < 2) continue;
                int pw = power(p, l);
                if (pw < lowPow[0]) { lowPow[1] = lowPow[0]; lowPairs[1] = lowPairs[0]; lowPow[0] = pw; lowPairs[0] = p; }
                else if (pw < lowPow[1]) { lowPow[1] = pw; lowPairs[1] = p; }
            }
            int widx = 0;
            for (int i = 0; i < out.count; ++i) {
                const Move &m = out.a[i];
                if (m.kind == HOUSE && !(m.pair == lowPairs[0] || m.pair == lowPairs[1] ||
                    (m.rank == keepHouseRank && m.pair == keepHousePair))) continue;
                out.a[widx++] = m;
            }
            out.count = widx;
        }
        return;
    }

    const int w = h.wild, wc = 4 * l + 1;
    byte cards[17][8];
    for (int r = 2; r <= 16; ++r) {
        if (!h.n[r]) continue;
        int k = 0, maxS = (r >= 15 ? 1 : 4);
        for (int s = 0; s < maxS; ++s) {
            int c = 4 * r + s;
            for (int j = 0; j < h.f[c]; ++j) cards[r][k++] = byte(c);
        }
    }
    auto take = [&](Move &m, int r, int n) {
        for (int j = 0; j < n; ++j) m.push(j < h.n[r] ? cards[r][j] : wc);
    };
    bool doPruneH = (pruneLeadHouse && !t.kind && h.size >= 12);
    int pairOrder[16], nPairOrd = 0;
    if (doPruneH) {
        int tmpR[16], tmpP[16];
        for (int p = 2; p <= 16; ++p) {
            if (h.n[p] + (p < 15 ? w : 0) < 2) continue;
            int pw = power(p, l), pos = nPairOrd++;
            while (pos > 0 && tmpP[pos - 1] > pw) { tmpP[pos] = tmpP[pos - 1]; tmpR[pos] = tmpR[pos - 1]; --pos; }
            tmpP[pos] = pw; tmpR[pos] = p;
        }
        for (int i = 0; i < nPairOrd; ++i) pairOrder[i] = tmpR[i];
    }

    out.count = 0;
    if (t.kind) out.emit({});
    if (t.kind == KINGS) return;
    if (h.n[15] + h.n[16] == 4) out.emit({KINGS, 0, 0, 4, {60, 60, 64, 64}});
    if (!t.kind || t.kind == SINGLE) {
        for (int r = 2; r <= 16; ++r) {
            int card = h.n[r] > 0 ? int(cards[r][0]) : ((r == l && w > 0) ? wc : -1);
            if (card < 0) continue;
            Move m{SINGLE, byte(r), 0, 1, {byte(card)}};
            if (m.beats(t, l)) out.emit(m);
        }
    }
    for (int r = 2; r <= 16; ++r) {
        int n = h.n[r], total = n + (r < 15 ? w : 0);
        if (total < 2) continue;
        for (int k = PAIR; k <= TRIPLE && k <= total; ++k) {
            if (!t.kind || t.kind == k) {
                Move m{byte(k), byte(r)};
                if (m.beats(t, l)) { take(m, r, k); out.emit(m); }
            }
        }
        if (total >= 3 && (!t.kind || t.kind == HOUSE) && h.size >= 5) {
            Move pre{HOUSE, byte(r)};
            if (pre.beats(t, l)) {
                take(pre, r, 3);
                int rest = w - std::max(0, 3 - n);
                if (doPruneH) {
                    int emitted = 0;
                    bool emittedKeep = false;
                    for (int pi = 0; pi < nPairOrd && emitted < 2; ++pi) {
                        int p = pairOrder[pi];
                        if (p == r) continue;
                        if (h.n[p] + (p < 15 ? rest : 0) >= 2) {
                            Move m = pre; m.pair = byte(p); take(m, p, 2); out.emit(m);
                            ++emitted;
                            if (r == keepHouseRank && p == keepHousePair) emittedKeep = true;
                        }
                    }
                    if (!emittedKeep && r == keepHouseRank && keepHousePair >= 2 && keepHousePair != r &&
                        h.n[keepHousePair] + (keepHousePair < 15 ? rest : 0) >= 2) {
                        Move m = pre; m.pair = byte(keepHousePair); take(m, keepHousePair, 2); out.emit(m);
                    }
                } else {
                    for (int p = 2; p <= 16; ++p) {
                        if (p != r && h.n[p] + (p < 15 ? rest : 0) >= 2) {
                            Move m = pre; m.pair = byte(p); take(m, p, 2); out.emit(m);
                        }
                    }
                }
            }
        }
        for (int k = 4; k <= total; ++k) {
            Move m{BOMB, byte(r)}; take(m, r, k);
            if (m.beats(t, l)) out.emit(m);
        }
    }
    if (h.size < 5 || t.kind >= BOMB) return;
    for (int k = STRAIGHT; k <= PLATE; ++k) {
        if (!t.kind || k == t.kind) {
            int each = k - STRAIGHT + 1, len = each == 1 ? 5 : 6 / each;
            for (int e = len; e <= 14; ++e) {
                Move m{byte(k), byte(e)};
                if (!m.beats(t, l)) continue;
                int need = 0; unsigned mask = run(e, len);
                for (unsigned a = mask; a && need <= w; a &= a - 1) need += std::max(0, each - h.n[first(a)]);
                if (need > w) continue;
                for (; mask; mask &= mask - 1) take(m, first(mask), each);
                out.emit(m);
            }
        }
    }
}

// 100% Bit-Exact Fast BeliefEnergy Encoder (reuses BECache12 + single fastProfileExact!)
inline void encodeBeliefEnergyFast(const BECache12 &cache, const Ledger12 &led, const Public &p,
                                   const Hand &h, int s, const CardBeliefOut *cb, float *x) {
    std::memset(x, 0, BE_IN * sizeof(float));
    if (!h.size) return;
    const int l = p.level;
    Shape z = fastProfileExact(h, l);
    x[0]=z.loose; x[1]=z.small; x[2]=z.pairs; x[3]=z.triples;
    x[4]=z.sequences; x[5]=z.bombs; x[6]=z.last; x[7]=z.burden;
    x[8]=z.controls; x[9]=z.powerSum; x[10]=z.rounds;
    for (int r = 2; r <= 16; ++r) if (h.n[r]) {
        int seen = p.shown[s][r], v = power(r, l);
        x[11]+=seen>0; x[12]+=seen>1; x[13]+=(seen>0&&h.n[r]==1); x[14]+=(seen>0&&v<13);
        x[15]+=(h.n[r]==1&&v>=15); x[16]+=(h.n[r]>=4&&seen==0); x[17]+=(h.n[r]>=2&&v>=14);
    }
    float phase = 1.f - h.size / 27.f;
    x[18]=phase*z.burden; x[19]=phase*z.loose; x[20]=phase*z.powerSum;
    x[21]=phase*h.wild; x[22]=phase*z.bombs; x[23]=phase*z.small;

    Hand before = h;
    int ne = cache.nEv[s];
    for (int d = 0; d < ne; ++d) {
        const Event &e = cache.ev[s][d];
        int decisions = d + 1, k = e.move.kind, tk = e.target.kind;
        float w = 1.f / (.8f + .2f * decisions);
        if (!k) {
            if (one(before) && before.size <= e.target.len + 5) {
                List options; bool mf = false, ms = false;
                genMovesFast12(before, l, e.target, mf, ms, options, false);
                for (int j = 1; j < options.count; ++j) if (options.a[j].len == before.size) { x[24] += w; break; }
            }
            if ((e.leader ^ s) == 2) continue;
            if (tk >= SINGLE && tk <= TRIPLE) {
                bool possible = false, cheap = false, top = false; int b = e.target.high(l);
                for (int r = 2; r <= 16; ++r) if (power(r, l) > b && before.n[r] >= tk) {
                    possible = true; cheap |= (before.n[r] == tk && power(r, l) < 14); top |= (before.n[r] == tk && power(r, l) >= 14);
                }
                x[24 + tk] += w * possible; x[27 + tk] += w * cheap; x[30 + tk] += w * top;
            }
            if (z.bombs && tk < BOMB) x[34] += w;
            if (z.bombs && tk >= BOMB) x[35] += w;
            continue;
        }
        if (k == SINGLE || k == PAIR || k == TRIPLE || k == HOUSE) {
            int v = e.move.high(l), r = e.move.rank, a = before.n[r];
            x[36] += w * (a > 0); x[37] += w * (a > 0 && v <= 12);
            if (k == SINGLE && v >= 15) x[38] += w * a;
            int left = 0, lower = 0, need = (k == HOUSE ? 3 : k), th = tk ? e.target.high(l) : 0;
            for (int j = 2; j <= 16; ++j) {
                int u = power(j, l);
                if (before.n[j] == need && u < v) { lower++; if (!tk || u > th) left++; }
            }
            x[39] += w * (left > 0); x[40] += w * (lower > 0 && !tk); x[41] += w * (left > 0 && tk && v <= 13);
        }
        if (!tk && k < BOMB) { x[42] += w * z.small; x[43] += w * z.bombs; }
        if (k >= BOMB) { x[44] += w * z.last; x[45] += w * z.bombs; }
        if (decisions == 1) { x[46] += z.last * (k >= BOMB || e.move.high(l) >= 14); x[47] += z.bombs * (!tk); }
        for (int j = 0; j < e.move.len; ++j) before.add(e.move.card[j], l);
        if (before.size > 22) break;
    }

    int pcS=led.passCeil[s][SINGLE], pcP=led.passCeil[s][PAIR], pcT=led.passCeil[s][TRIPLE], pcH=led.passCeil[s][HOUSE], pcSt=led.passCeil[s][STRAIGHT], pcB=led.passCeil[s][BOMB];
    int lpS=led.passLateCeil[s][SINGLE], lpP=led.passLateCeil[s][PAIR], lpT=led.passLateCeil[s][TRIPLE], lpH=led.passLateCeil[s][HOUSE], lpSt=led.passLateCeil[s][STRAIGHT], lpB=led.passLateCeil[s][BOMB];
    int aboveS=0, aboveCheapS=0, aboveP=0, aboveCheapP=0, aboveT=0, aboveH=0;
    int lateAboveS=0, lateAboveP=0, lateAboveT=0, lateAboveH=0, maxBombTier=0, nBombs=z.bombs, maxSinglePow=0, maxPairPow=0;
    int distinctRanks=0, singleLow=0, highSingles=0, highPairs=0;
    for (int r = 2; r <= 16; ++r) {
        int c = h.n[r]; if (!c) continue; ++distinctRanks; int v = power(r, l);
        maxSinglePow = std::max(maxSinglePow, v);
        if (c >= 2 || (r < 15 && c + h.wild >= 2)) maxPairPow = std::max(maxPairPow, v);
        if (c == 1 && v <= 9) ++singleLow;
        if (c == 1 && v >= 15) ++highSingles;
        if (c >= 2 && v >= 14) ++highPairs;
        if (pcS && v > pcS) { if (c == 1) { ++aboveS; if (v < 15) ++aboveCheapS; } else if (v >= 15) ++aboveS; }
        if (lpS && v > lpS) { if (c == 1 || v >= 15) ++lateAboveS; }
        if (pcP && v > pcP && c >= 2) { if (c == 2) { ++aboveP; if (v < 15) ++aboveCheapP; } else ++aboveP; }
        if (lpP && v > lpP && c >= 2) ++lateAboveP;
        if (pcT && v > pcT && c == 3) ++aboveT; if (lpT && v > lpT && c == 3) ++lateAboveT;
        if (pcH && v > pcH && c == 3) ++aboveH; if (lpH && v > lpH && c == 3) ++lateAboveH;
        if (c >= 4) maxBombTier = std::max(maxBombTier, (c + (c >= 6)) * 18 + v);
    }
    if (h.n[15] + h.n[16] == 4) maxBombTier = 12 * 18;
    if (h.wild > 0) for (int r = 2; r <= 14; ++r) if (h.n[r] + h.wild >= 4) { int len = h.n[r] + h.wild; maxBombTier = std::max(maxBombTier, (len + (len >= 6)) * 18 + power(r, l)); }
    bool hasStraightAbove=false, hasLateStraightAbove=false, hasFlush=false;
    if (h.size >= 5) {
        if (pcSt || lpSt) {
            unsigned m = 0; for (int r = 2; r <= 14; ++r) if (h.n[r]) m |= 1u << r;
            if (pcSt) for (int e = pcSt + 1; e <= 14; ++e) if (pop(m & run(e, 5)) + h.wild >= 5) { hasStraightAbove = true; break; }
            if (lpSt) for (int e = lpSt + 1; e <= 14; ++e) if (pop(m & run(e, 5)) + h.wild >= 5) { hasLateStraightAbove = true; break; }
        }
        for (int su = 0; su < 4 && !hasFlush; ++su) {
            if (pop(h.suit[su]) + h.wild < 5) continue;
            for (int e = 5; e <= 14; ++e) if (pop(h.suit[su] & run(e, 5)) + h.wild >= 5) { hasFlush = true; maxBombTier = std::max(maxBombTier, 6 * 18 + e); break; }
        }
    }
    float urg = std::min(4, int(led.passUrgentNoBomb[s])) * 0.25f;
    x[48]=aboveS*0.33f; x[49]=aboveCheapS*0.5f; x[50]=aboveP*0.5f; x[51]=aboveCheapP*0.5f;
    x[52]=aboveT*0.5f; x[53]=aboveH*0.5f; x[54]=hasStraightAbove; x[55]=(pcB>0&&maxBombTier>pcB);
    x[56]=urg*(nBombs>0); x[57]=urg*nBombs; x[58]=urg*(z.strong>0); x[59]=urg*(h.n[16]+h.n[15])*0.5f;
    x[60]=(h.size<=5&&z.last); x[61]=(h.size<=5&&!z.last); x[62]=(h.size<=8&&z.rounds<=2);
    x[63]=(led.bombsPlayed[s]>0)*z.burden*0.15f; x[64]=(led.bombsPlayed[s]>0)*z.loose*0.2f; x[65]=(led.bombsPlayed[s]>0)*z.last;
    x[66]=(led.lastKind[s]==SINGLE)*(z.loose*0.2f); x[67]=(led.lastKind[s]==PAIR)*(z.pairs*0.25f); x[68]=(led.lastKind[s]==HOUSE)*(z.triples*0.33f);
    x[69]=(h.wild>0)*(1.f-h.size/27.f); x[70]=(h.wild==2); x[71]=(p.counts[s]<=3)*(h.n[16]+h.n[15]+h.wild)*0.33f;
    x[72]=lateAboveS*0.5f; x[73]=lateAboveP*0.5f; x[74]=lateAboveT*0.5f; x[75]=lateAboveH*0.5f;
    x[76]=hasLateStraightAbove; x[77]=(lpB>0&&maxBombTier>lpB);
    if (cb != nullptr) {
        int relJ = ((s + 4 - p.seat) & 3) - 1;
        if (relJ >= 0 && relJ < 3) {
            float logLik = 0.f;
            for (int r = 2; r <= 16; ++r) if (h.n[r]) logLik += float(h.n[r]) * cache.logProb[powerSlot(r, l)][relJ];
            float wildLik = h.wild ? float(h.wild) * cache.logProb[15][relJ] : 0.f;
            x[78]=std::clamp(logLik*0.05f,-4.f,0.f); x[79]=std::clamp(wildLik*0.25f,-2.f,0.f);
            x[80]=((nBombs>0)?1.f:-1.f)*(cb->threat[relJ][0]-0.5f); x[81]=((z.strong>0)?1.f:-1.f)*(cb->threat[relJ][1]-0.5f);
            x[82]=(hasFlush?1.f:-1.f)*(cb->threat[relJ][2]-0.5f); x[83]=((maxSinglePow>=15)?1.f:-1.f)*(cb->threat[relJ][3]-0.5f);
            x[84]=((maxPairPow>=14)?1.f:-1.f)*(cb->threat[relJ][4]-0.5f); x[85]=((z.rounds<=2)?1.f:-1.f)*(cb->threat[relJ][5]-0.5f);
        }
    }
    x[86]=(led.leadKindCnt[s][SINGLE]>0)*(z.loose*0.2f); x[87]=(led.leadKindCnt[s][PAIR]>0)*(z.pairs*0.25f);
    x[88]=(led.leadKindCnt[s][HOUSE]>0)*(z.triples*0.33f); x[89]=(led.leadKindCnt[s][STRAIGHT]>0)*(z.sequences*0.5f);
    x[90]=(led.partnerTakeover[s]>0)*(z.rounds*0.12f); x[91]=(led.partnerTakeover[s]>0)*(z.bombs*0.5f); x[92]=(led.partnerTakeover[s]>0)*z.last;
    x[93]=(led.passMateCeil[s][SINGLE]>0&&maxSinglePow>led.passMateCeil[s][SINGLE]);
    x[94]=(led.passMateCeil[s][PAIR]>0&&maxPairPow>led.passMateCeil[s][PAIR]);
    x[95]=(led.leadsWon[s]>=2)*(z.controls*0.25f);
    x[96]=(led.leadsWon[s]==0&&led.totalSteps>=24)*(z.bombs*0.5f); x[97]=(led.leadsWon[s]==0&&led.totalSteps>=24)*(z.powerSum*0.2f);
    x[98]=distinctRanks/15.f; x[99]=singleLow*0.25f; x[100]=highSingles*0.33f; x[101]=highPairs*0.33f;
    x[102]=hasFlush; x[103]=(h.n[15]+h.n[16]==4); x[104]=(h.n[16]==2); x[105]=(h.n[15]==2);
    x[106]=(h.n[l]>=3); x[107]=(z.rounds<=z.bombs+1); x[108]=(z.rounds<=z.bombs+2&&h.size<=12);
    x[109]=urg*(h.wild>0); x[110]=(p.counts[s]<=6&&z.loose>=3); x[111]=(p.counts[s]==1&&maxSinglePow>=15);
}

// ============================================================================
// 3b. Compact L1-Resident Action-Likelihood & Shared-Cache Rollout Network
// Exact binary layout matching pinned benchmarks/guandan/v11/fast.bin (62 KB).
// Precomputes world-invariant public state projection h1Pub[64] ONCE per snap!
// ============================================================================
constexpr int BF_DS = 96;
constexpr int BF_DA = 64;
constexpr int BF_H1 = 64;
constexpr int BF_H2 = 24;

struct BayesFastNet12 {
    float ws[BF_DS][BF_H1];
    float b1[BF_H1];
    float wa[BF_DA][BF_H1];
    float w2[BF_H1][BF_H2];
    float b2[BF_H2];
    float w3[BF_H2];
    float b3;
    float skip[BF_DA];
    float wv[BF_H1];
    float bv;
};
constexpr int BF_PARAMS =
    BF_DS * BF_H1 + BF_H1 + BF_DA * BF_H1 + BF_H1 * BF_H2 + BF_H2 + BF_H2 + 1 + BF_DA + BF_H1 + 1;
static_assert(sizeof(BayesFastNet12) == BF_PARAMS * sizeof(float));

struct BayesSnap12 {
    Public pub;
    Ledger12 led;
    Move action;
    byte playedAfter[27];
    int nAfter = 0;
    float weight = 1.f;
    int l = 2, s = 0, next = 1, mate = 2, prev = 3;
    int ally = 0, e1 = 0, e2 = 0, foe = 0, t = 0;
    bool lead = false, friendly = false;
    int pubRem[17] = {};
    int pubWildRem = 0;
    alignas(64) float h1Pub[BF_H1] = {};

    void init(const BayesFastNet12 &net, const Public &p, const Ledger12 &ld, const Move &act,
              const byte *after, int na, float wt) {
        pub = p; led = ld; action = act; nAfter = na; weight = wt;
        std::copy_n(after, na, playedAfter);
        l = p.level; s = p.seat; next = (s + 1) & 3; mate = s ^ 2; prev = (s + 3) & 3;
        ally = p.counts[mate]; e1 = p.counts[next]; e2 = p.counts[prev];
        foe = std::min(e1 ? e1 : 30, e2 ? e2 : 30);
        t = p.target.high(l);
        lead = !p.target.kind;
        friendly = (p.leader == mate);
        pubWildRem = 2 - p.used[4 * l + 1];
        for (int r = 2; r <= 16; ++r) {
            int rem = (r >= 15 ? 2 : 8);
            for (int c = 4 * r; c < 4 * r + (r >= 15 ? 1 : 4); ++c) rem -= p.used[c];
            pubRem[r] = rem;
        }
        float x[BF_DS] = {};
        int n = p.counts[s];
        int totalCards = p.counts[0] + p.counts[1] + p.counts[2] + p.counts[3];
        int alive = (p.counts[0] > 0) + (p.counts[1] > 0) + (p.counts[2] > 0) + (p.counts[3] > 0);
        bool leaderOut = !lead && p.counts[p.leader] == 0;
        bool lastToPass = !lead && (p.passes + 1 == alive - int(!leaderOut));
        int tk = p.target.kind;
        x[0]=1.f; x[1]=lead; x[2]=friendly; x[3]=leaderOut; x[4]=leaderOut&&friendly; x[5]=leaderOut&&!friendly; x[6]=lastToPass;
        x[7]=p.passes*0.5f; x[8]=p.finished*0.5f; x[9]=p.finished>0&&!((p.order[0]^s)&1); x[10]=p.finished>0&&((p.order[0]^s)&1);
        x[11]=p.finished==2; x[12]=totalCards/108.f; x[13]=n/27.f; x[14]=ally/27.f; x[15]=e1/27.f; x[16]=e2/27.f; x[17]=foe/27.f;
        x[18]=(ally==0); x[19]=(ally==1); x[20]=(ally==2); x[21]=(ally>0&&ally<=5);
        x[22]=(e1==1); x[23]=(e1==2); x[24]=(e1>0&&e1<=5); x[25]=(e2==1); x[26]=(e2==2); x[27]=(e2>0&&e2<=5);
        x[28]=(foe<=5); x[29]=std::max(0,9-foe)/8.f; x[30]=std::max(0,8-ally)/8.f; x[31]=(p.leader==next); x[32]=(p.leader==prev);
        if (tk > 0 && tk <= 10) x[32 + tk] = 1.f;
        x[43]=t/17.f; x[44]=p.target.tier()/12.f; x[45]=p.target.len/10.f; x[46]=(tk>=BOMB);
        x[71]=(n<=6); x[72]=(n<=10); x[73]=(e1==0);
        for (int j = 0; j < 3; ++j) {
            int seat = (s + j + 1) & 3;
            float *z = x + 74 + 7 * j;
            z[0]=(tk>0&&tk<BOMB&&led.passCeil[seat][tk]>0)?(18-led.passCeil[seat][tk])/16.f:0.f;
            z[1]=(led.passCeil[seat][SINGLE]>0)?(18-led.passCeil[seat][SINGLE])/16.f:0.f;
            z[2]=(led.passCeil[seat][PAIR]>0)?(18-led.passCeil[seat][PAIR])/16.f:0.f;
            z[3]=std::min(4,int(led.passUrgentNoBomb[seat]))*0.25f;
            z[4]=std::min(4,int(led.bombsPlayed[seat]))*0.25f;
            z[5]=(p.lastLead[seat]==tk&&tk>0); z[6]=(p.counts[seat]==p.target.len&&!lead);
        }
        x[95]=(e2==0);
        std::copy_n(net.b1, BF_H1, h1Pub);
        for (int i = 0; i < BF_DS; ++i) {
            float v = x[i]; if (v == 0.f) continue;
            const float * __restrict__ row = net.ws[i];
            for (int j = 0; j < BF_H1; ++j) h1Pub[j] += v * row[j];
        }
    }
};

inline float evalBayesSnap12(const BayesFastNet12 &net, const BayesSnap12 &sn, const Hand &h,
                             bool mayFlush, bool mayStraight, const List &moves, int actIdx,
                             float invTemp, float clipMin) {
    int n = moves.count;
    for (int i = 0; i < n; ++i) {
        if (moves.a[i].len == h.size) return (i == actIdx) ? 0.f : clipMin;
    }
    const int l = sn.l, t = sn.t, tk = sn.pub.target.kind, wc = 4 * l + 1;
    Shape base = profileFast12(h, l, mayFlush, mayStraight);

    int higher[18] = {}, maybePair[18] = {}, maybeTriple[18] = {};
    int unseenWild = sn.pubWildRem - h.wild, unseenJokers = 0, unseenLevel = 0;
    int maxUnseenSingle = 0, maxUnseenPair = 0;
    for (int r = 2; r <= 16; ++r) {
        int rem = sn.pubRem[r] - h.n[r] - (r == l ? h.wild : 0), v = power(r, l);
        int natRem = rem - (r == l ? unseenWild : 0);
        int withWild = natRem + (r < 15 ? unseenWild : 0);
        higher[v - 1] = rem; maybePair[v - 1] = withWild >= 2; maybeTriple[v - 1] = withWild >= 3;
        if (r >= 15) unseenJokers += rem;
        if (r == l) unseenLevel = rem;
        if (rem > 0) maxUnseenSingle = std::max(maxUnseenSingle, v);
        if (withWild >= 2) maxUnseenPair = std::max(maxUnseenPair, v);
    }
    for (int i = 15; i >= 1; --i) { higher[i]+=higher[i+1]; maybePair[i]+=maybePair[i+1]; maybeTriple[i]+=maybeTriple[i+1]; }

    float xd[24];
    xd[0]=(!sn.lead&&tk==SINGLE&&higher[t]==0)||(!sn.lead&&tk==PAIR&&maybePair[t]==0);
    xd[1]=base.burden*0.15f; xd[2]=base.rounds*0.12f; xd[3]=base.bombs*0.5f; xd[4]=base.strong*0.5f;
    xd[5]=base.controls*0.25f; xd[6]=base.powerSum*0.2f; xd[7]=base.loose*0.2f; xd[8]=base.small*0.25f;
    xd[9]=base.pairs*0.25f; xd[10]=base.triples*0.33f; xd[11]=base.sequences*0.5f; xd[12]=h.wild*0.5f;
    xd[13]=base.last; xd[14]=(base.rounds<=base.bombs+1); xd[15]=h.n[16]*0.5f; xd[16]=h.n[15]*0.5f;
    xd[17]=unseenWild*0.5f; xd[18]=unseenJokers*0.25f; xd[19]=unseenLevel*0.125f;
    xd[20]=maxUnseenSingle/17.f; xd[21]=maxUnseenPair/17.f; xd[22]=higher[14]*0.1f; xd[23]=higher[13]*0.05f;

    alignas(64) float h1base[BF_H1];
    std::copy_n(sn.h1Pub, BF_H1, h1base);
    for (int i = 0; i < 24; ++i) {
        float v = xd[i]; if (v == 0.f) continue;
        const float * __restrict__ row = net.ws[47 + i];
        for (int j = 0; j < BF_H1; ++j) h1base[j] += v * row[j];
    }

    auto encMove = [&](const Move &m, float *a) {
        std::memset(a, 0, BF_DA * sizeof(float));
        int k = m.kind; a[k] = 1.f;
        if (!k) {
            a[11]=sn.friendly; a[12]=!sn.friendly; a[13]=(sn.foe<=5)&&!sn.friendly; a[14]=(sn.foe<=2)&&!sn.friendly;
            a[15]=(sn.pub.counts[sn.pub.leader]==0)&&!sn.friendly; a[16]=(sn.pub.counts[sn.pub.leader]==0)&&sn.friendly;
            a[17]=(sn.ally<=5)&&sn.friendly; a[18]=t/17.f; a[19]=(tk>=BOMB); a[20]=base.bombs*0.5f;
            a[21]=base.rounds*0.12f; a[22]=base.burden*0.15f; a[23]=base.last; a[24]=(base.rounds<=base.bombs+1);
            a[25]=(sn.pub.counts[sn.pub.leader]<=5)&&!sn.friendly; a[26]=(sn.pub.counts[sn.pub.leader]==1)&&!sn.friendly;
            a[27]=(sn.pub.counts[sn.pub.leader]==2)&&!sn.friendly;
            return;
        }
        int v = m.high(l), leftSize = h.size - m.len, leftWild = h.wild, leftRankM = 0, leftRankP = 0;
        Shape s2;
        if (!mayFlush && leftSize > 10) {
            byte nn[17]; std::memcpy(nn, h.n, 17);
            for (int i = 0; i < m.len; ++i) { int c = m.card[i]; if (c == wc) --leftWild; else --nn[c / 4]; }
            leftRankM = nn[m.rank]; leftRankP = (k == HOUSE) ? nn[m.pair] : 0;
            s2 = profileFast12NoFlush(nn, leftWild, leftSize, l, mayStraight);
        } else {
            Hand left = h; left.play(m, l);
            leftWild = left.wild; leftRankM = left.n[m.rank]; leftRankP = (k == HOUSE) ? left.n[m.pair] : 0;
            s2 = profileFast12(left, l, mayFlush, mayStraight);
        }
        int wilds = h.wild - leftWild; bool bomb = (k >= BOMB);
        bool high = (k==SINGLE)?!higher[v]:(k==PAIR)?!maybePair[v]:(k==TRIPLE||k==HOUSE)?!maybeTriple[v]:(bomb||v>=14);
        a[11]=v/17.f; a[12]=m.len/10.f; a[13]=m.tier()/12.f; a[14]=wilds*0.5f; a[15]=bomb; a[16]=high;
        a[17]=(k==HOUSE)?power(m.pair,l)/17.f:0.f; a[18]=(m.len==h.n[m.rank]&&k<=TRIPLE);
        a[19]=(leftRankM>0&&k<=HOUSE); a[20]=(k==HOUSE&&leftRankP>0);
        a[21]=(v>=15); a[22]=(m.rank==l); a[23]=(k==BOMB&&m.len>=5); a[24]=(k==BOMB&&m.len>=6);
        a[25]=leftSize/27.f; a[26]=s2.burden*0.15f; a[27]=s2.rounds*0.12f; a[28]=s2.bombs*0.5f;
        a[29]=s2.strong*0.5f; a[30]=s2.controls*0.25f; a[31]=s2.powerSum*0.2f; a[32]=s2.loose*0.2f;
        a[33]=s2.small*0.25f; a[34]=leftWild*0.5f; a[35]=s2.last; a[36]=(s2.rounds-s2.bombs<=1);
        a[37]=(s2.bombs>=s2.rounds); a[38]=(leftSize==1); a[39]=(leftSize==2); a[40]=(leftSize<=5);
        a[41]=std::clamp(base.burden-s2.burden,-3.f,3.f); a[42]=std::clamp(float(base.rounds-s2.rounds),-2.f,2.f);
        a[43]=float(s2.bombs-base.bombs); a[44]=float(base.loose-s2.loose)*0.33f;
        a[45]=float(base.small-s2.small)*0.33f; a[46]=float(base.controls-s2.controls)*0.5f;
        a[47]=float(base.powerSum-s2.powerSum)*0.25f;
        a[48]=(sn.e1==m.len); a[49]=(sn.e2==m.len); a[50]=(sn.ally==m.len);
        a[51]=(sn.e1>0&&sn.e1<m.len); a[52]=(sn.e2>0&&sn.e2<m.len); a[53]=(sn.ally>0&&sn.ally==m.len&&sn.ally<=2&&sn.lead);
        a[54]=(!sn.lead&&sn.friendly&&!bomb); a[55]=(!sn.lead&&sn.friendly&&bomb); a[56]=(sn.lead&&bomb);
        a[57]=(!sn.lead&&!sn.friendly&&bomb&&sn.foe<=6);
        a[58]=(k==SINGLE)?higher[v]*0.02f:(k==PAIR?maybePair[v]*0.1f:maybeTriple[v]*0.1f);
        a[59]=(sn.lead&&sn.e1==1&&k==SINGLE&&!high); a[60]=(sn.lead&&sn.e2==1&&k==SINGLE&&!high);
        a[61]=(sn.pub.lastLead[sn.mate]==k);
        a[62]=(sn.led.passCeil[sn.next][k]>0&&k<BOMB&&v>=sn.led.passCeil[sn.next][k]);
        a[63]=(sn.led.passCeil[sn.prev][k]>0&&k<BOMB&&v>=sn.led.passCeil[sn.prev][k]);
    };

    float logits[512];
    alignas(64) float A[4][BF_DA], H1[4][BF_H1], H2[4][BF_H2];
    int m = 0;
    for (; m + 4 <= n; m += 4) {
        float q0=net.b3, q1=net.b3, q2=net.b3, q3=net.b3;
        for (int b = 0; b < 4; ++b) {
            const Move &mv = moves.a[m + b]; encMove(mv, A[b]);
            const float * __restrict__ krow = net.wa[mv.kind];
            for (int j = 0; j < BF_H1; ++j) H1[b][j] = h1base[j] + krow[j];
        }
        q0+=net.skip[moves.a[m].kind]; q1+=net.skip[moves.a[m+1].kind]; q2+=net.skip[moves.a[m+2].kind]; q3+=net.skip[moves.a[m+3].kind];
        float * __restrict__ h10=H1[0], * __restrict__ h11=H1[1], * __restrict__ h12=H1[2], * __restrict__ h13=H1[3];
        for (int i = 11; i < BF_DA; ++i) {
            float v0=A[0][i], v1=A[1][i], v2=A[2][i], v3=A[3][i];
            if (v0==0.f && v1==0.f && v2==0.f && v3==0.f) continue;
            float sk=net.skip[i]; q0+=sk*v0; q1+=sk*v1; q2+=sk*v2; q3+=sk*v3;
            const float * __restrict__ row = net.wa[i];
            for (int j = 0; j < BF_H1; ++j) { float w=row[j]; h10[j]+=v0*w; h11[j]+=v1*w; h12[j]+=v2*w; h13[j]+=v3*w; }
        }
        float * __restrict__ h20=H2[0], * __restrict__ h21=H2[1], * __restrict__ h22=H2[2], * __restrict__ h23=H2[3];
        for (int j = 0; j < BF_H2; ++j) h20[j]=h21[j]=h22[j]=h23[j]=net.b2[j];
        for (int i = 0; i < BF_H1; ++i) {
            float v0=h10[i]>0.f?h10[i]:0.f, v1=h11[i]>0.f?h11[i]:0.f, v2=h12[i]>0.f?h12[i]:0.f, v3=h13[i]>0.f?h13[i]:0.f;
            const float * __restrict__ row = net.w2[i];
            for (int j = 0; j < BF_H2; ++j) { float w=row[j]; h20[j]+=v0*w; h21[j]+=v1*w; h22[j]+=v2*w; h23[j]+=v3*w; }
        }
        for (int j = 0; j < BF_H2; ++j) {
            float w=net.w3[j];
            q0+=(h20[j]>0.f?h20[j]:0.f)*w; q1+=(h21[j]>0.f?h21[j]:0.f)*w;
            q2+=(h22[j]>0.f?h22[j]:0.f)*w; q3+=(h23[j]>0.f?h23[j]:0.f)*w;
        }
        logits[m]=q0; logits[m+1]=q1; logits[m+2]=q2; logits[m+3]=q3;
    }
    for (; m < n; ++m) {
        const Move &mv = moves.a[m]; encMove(mv, A[0]);
        float * __restrict__ hp = H1[0];
        const float * __restrict__ krow = net.wa[mv.kind];
        for (int j = 0; j < BF_H1; ++j) hp[j] = h1base[j] + krow[j];
        float q = net.b3 + net.skip[mv.kind];
        for (int i = 11; i < BF_DA; ++i) {
            float v = A[0][i]; if (v == 0.f) continue;
            q += net.skip[i]*v;
            const float * __restrict__ row = net.wa[i];
            for (int j = 0; j < BF_H1; ++j) hp[j] += v*row[j];
        }
        std::copy_n(net.b2, BF_H2, H2[0]);
        for (int i = 0; i < BF_H1; ++i) {
            float v = hp[i]>0.f?hp[i]:0.f;
            const float * __restrict__ row = net.w2[i];
            for (int j = 0; j < BF_H2; ++j) H2[0][j] += v*row[j];
        }
        for (int j = 0; j < BF_H2; ++j) q += (H2[0][j]>0.f?H2[0][j]:0.f)*net.w3[j];
        logits[m] = q;
    }
    float maxL = -1e30f; for (int i = 0; i < n; ++i) maxL = std::max(maxL, logits[i] * invTemp);
    float sumE = 0.f; for (int i = 0; i < n; ++i) sumE += std::exp(logits[i] * invTemp - maxL);
    float lp = (logits[actIdx] * invTemp - maxL) - std::log(sumE);
    return lp < clipMin ? clipMin : lp;
}

inline Move fastDecideBayes12(const BayesFastNet12 &net, const Public &p, const Hand &h, const Ledger12 &led) {
    List moves; bool mf = false, ms = false;
    genMovesFast12(h, p.level, p.target, mf, ms, moves, false);
    int n = moves.count;
    if (n <= 1) return moves.a[0];
    for (int i = 0; i < n; ++i) if (moves.a[i].len == h.size) return moves.a[i];

    const int l = p.level, s = p.seat, next = (s + 1) & 3, mate = s ^ 2, prev = (s + 3) & 3;
    const int ally = p.counts[mate], e1 = p.counts[next], e2 = p.counts[prev];
    const int foe = std::min(e1 ? e1 : 30, e2 ? e2 : 30), t = p.target.high(l), tk = p.target.kind, wc = 4 * l + 1;
    const bool lead = !tk, friendly = (p.leader == mate);
    Shape base = profileFast12(h, l, mf, ms);

    int higher[18] = {}, maybePair[18] = {}, maybeTriple[18] = {};
    int unseenTotal = 0, unseenWild = 2 - p.used[wc] - h.wild, unseenJokers = 0, unseenLevel = 0;
    int maxUnseenSingle = 0, maxUnseenPair = 0;
    for (int r = 2; r <= 16; ++r) {
        int rem = (r >= 15 ? 2 : 8);
        for (int c = 4 * r; c < 4 * r + (r >= 15 ? 1 : 4); ++c) rem -= p.used[c];
        rem -= h.n[r] + (r == l ? h.wild : 0);
        int v = power(r, l);
        int natRem = rem - (r == l ? unseenWild : 0);
        int withWild = natRem + (r < 15 ? unseenWild : 0);
        higher[v - 1] = rem; maybePair[v - 1] = withWild >= 2; maybeTriple[v - 1] = withWild >= 3;
        unseenTotal += rem;
        if (r >= 15) unseenJokers += rem;
        if (r == l) unseenLevel = rem;
        if (rem > 0) maxUnseenSingle = std::max(maxUnseenSingle, v);
        if (withWild >= 2) maxUnseenPair = std::max(maxUnseenPair, v);
    }
    for (int i = 15; i >= 1; --i) { higher[i]+=higher[i+1]; maybePair[i]+=maybePair[i+1]; maybeTriple[i]+=maybeTriple[i+1]; }

    float x[BF_DS] = {};
    int totalCards = unseenTotal + h.size;
    int alive = (p.counts[0]>0)+(p.counts[1]>0)+(p.counts[2]>0)+(p.counts[3]>0);
    bool leaderOut = !lead && p.counts[p.leader] == 0;
    bool lastToPass = !lead && (p.passes + 1 == alive - int(!leaderOut));
    x[0]=1.f; x[1]=lead; x[2]=friendly; x[3]=leaderOut; x[4]=leaderOut&&friendly; x[5]=leaderOut&&!friendly; x[6]=lastToPass;
    x[7]=p.passes*0.5f; x[8]=p.finished*0.5f; x[9]=p.finished>0&&!((p.order[0]^s)&1); x[10]=p.finished>0&&((p.order[0]^s)&1);
    x[11]=p.finished==2; x[12]=totalCards/108.f; x[13]=h.size/27.f; x[14]=ally/27.f; x[15]=e1/27.f; x[16]=e2/27.f; x[17]=foe/27.f;
    x[18]=(ally==0); x[19]=(ally==1); x[20]=(ally==2); x[21]=(ally>0&&ally<=5);
    x[22]=(e1==1); x[23]=(e1==2); x[24]=(e1>0&&e1<=5); x[25]=(e2==1); x[26]=(e2==2); x[27]=(e2>0&&e2<=5);
    x[28]=(foe<=5); x[29]=std::max(0,9-foe)/8.f; x[30]=std::max(0,8-ally)/8.f; x[31]=(p.leader==next); x[32]=(p.leader==prev);
    if (tk > 0 && tk <= 10) x[32 + tk] = 1.f;
    x[43]=t/17.f; x[44]=p.target.tier()/12.f; x[45]=p.target.len/10.f; x[46]=(tk>=BOMB);
    x[47]=(!lead&&tk==SINGLE&&higher[t]==0)||(!lead&&tk==PAIR&&maybePair[t]==0);
    x[48]=base.burden*0.15f; x[49]=base.rounds*0.12f; x[50]=base.bombs*0.5f; x[51]=base.strong*0.5f;
    x[52]=base.controls*0.25f; x[53]=base.powerSum*0.2f; x[54]=base.loose*0.2f; x[55]=base.small*0.25f;
    x[56]=base.pairs*0.25f; x[57]=base.triples*0.33f; x[58]=base.sequences*0.5f; x[59]=h.wild*0.5f;
    x[60]=base.last; x[61]=(base.rounds<=base.bombs+1); x[62]=h.n[16]*0.5f; x[63]=h.n[15]*0.5f;
    x[64]=unseenWild*0.5f; x[65]=unseenJokers*0.25f; x[66]=unseenLevel*0.125f;
    x[67]=maxUnseenSingle/17.f; x[68]=maxUnseenPair/17.f; x[69]=higher[14]*0.1f; x[70]=higher[13]*0.05f;
    x[71]=(h.size<=6); x[72]=(h.size<=10); x[73]=(e1==0);
    for (int j = 0; j < 3; ++j) {
        int seat = (s + j + 1) & 3; float *z = x + 74 + 7 * j;
        z[0]=(tk>0&&tk<BOMB&&led.passCeil[seat][tk]>0)?(18-led.passCeil[seat][tk])/16.f:0.f;
        z[1]=(led.passCeil[seat][SINGLE]>0)?(18-led.passCeil[seat][SINGLE])/16.f:0.f;
        z[2]=(led.passCeil[seat][PAIR]>0)?(18-led.passCeil[seat][PAIR])/16.f:0.f;
        z[3]=std::min(4,int(led.passUrgentNoBomb[seat]))*0.25f;
        z[4]=std::min(4,int(led.bombsPlayed[seat]))*0.25f;
        z[5]=(p.lastLead[seat]==tk&&tk>0); z[6]=(p.counts[seat]==p.target.len&&!lead);
    }
    x[95]=(e2==0);

    alignas(64) float h1base[BF_H1];
    std::copy_n(net.b1, BF_H1, h1base);
    for (int i = 0; i < BF_DS; ++i) {
        float v = x[i]; if (v == 0.f) continue;
        const float * __restrict__ row = net.ws[i];
        for (int j = 0; j < BF_H1; ++j) h1base[j] += v * row[j];
    }

    auto encMove = [&](const Move &m, float *a) {
        std::memset(a, 0, BF_DA * sizeof(float));
        int k = m.kind; a[k] = 1.f;
        if (!k) {
            a[11]=friendly; a[12]=!friendly; a[13]=(foe<=5)&&!friendly; a[14]=(foe<=2)&&!friendly;
            a[15]=(p.counts[p.leader]==0)&&!friendly; a[16]=(p.counts[p.leader]==0)&&friendly;
            a[17]=(ally<=5)&&friendly; a[18]=t/17.f; a[19]=(tk>=BOMB); a[20]=base.bombs*0.5f;
            a[21]=base.rounds*0.12f; a[22]=base.burden*0.15f; a[23]=base.last; a[24]=(base.rounds<=base.bombs+1);
            a[25]=(p.counts[p.leader]<=5)&&!friendly; a[26]=(p.counts[p.leader]==1)&&!friendly; a[27]=(p.counts[p.leader]==2)&&!friendly;
            return;
        }
        int v = m.high(l), leftSize = h.size - m.len, leftWild = h.wild, leftRankM = 0, leftRankP = 0;
        Shape s2;
        if (!mf && leftSize > 10) {
            byte nn[17]; std::memcpy(nn, h.n, 17);
            for (int i = 0; i < m.len; ++i) { int c = m.card[i]; if (c == wc) --leftWild; else --nn[c / 4]; }
            leftRankM = nn[m.rank]; leftRankP = (k == HOUSE) ? nn[m.pair] : 0;
            s2 = profileFast12NoFlush(nn, leftWild, leftSize, l, ms);
        } else {
            Hand left = h; left.play(m, l);
            leftWild = left.wild; leftRankM = left.n[m.rank]; leftRankP = (k == HOUSE) ? left.n[m.pair] : 0;
            s2 = profileFast12(left, l, mf, ms);
        }
        int wilds = h.wild - leftWild; bool bomb = (k >= BOMB);
        bool high = (k==SINGLE)?!higher[v]:(k==PAIR)?!maybePair[v]:(k==TRIPLE||k==HOUSE)?!maybeTriple[v]:(bomb||v>=14);
        a[11]=v/17.f; a[12]=m.len/10.f; a[13]=m.tier()/12.f; a[14]=wilds*0.5f; a[15]=bomb; a[16]=high;
        a[17]=(k==HOUSE)?power(m.pair,l)/17.f:0.f; a[18]=(m.len==h.n[m.rank]&&k<=TRIPLE);
        a[19]=(leftRankM>0&&k<=HOUSE); a[20]=(k==HOUSE&&leftRankP>0);
        a[21]=(v>=15); a[22]=(m.rank==l); a[23]=(k==BOMB&&m.len>=5); a[24]=(k==BOMB&&m.len>=6);
        a[25]=leftSize/27.f; a[26]=s2.burden*0.15f; a[27]=s2.rounds*0.12f; a[28]=s2.bombs*0.5f;
        a[29]=s2.strong*0.5f; a[30]=s2.controls*0.25f; a[31]=s2.powerSum*0.2f; a[32]=s2.loose*0.2f;
        a[33]=s2.small*0.25f; a[34]=leftWild*0.5f; a[35]=s2.last; a[36]=(s2.rounds-s2.bombs<=1);
        a[37]=(s2.bombs>=s2.rounds); a[38]=(leftSize==1); a[39]=(leftSize==2); a[40]=(leftSize<=5);
        a[41]=std::clamp(base.burden-s2.burden,-3.f,3.f); a[42]=std::clamp(float(base.rounds-s2.rounds),-2.f,2.f);
        a[43]=float(s2.bombs-base.bombs); a[44]=float(base.loose-s2.loose)*0.33f;
        a[45]=float(base.small-s2.small)*0.33f; a[46]=float(base.controls-s2.controls)*0.5f;
        a[47]=float(base.powerSum-s2.powerSum)*0.25f;
        a[48]=(e1==m.len); a[49]=(e2==m.len); a[50]=(ally==m.len);
        a[51]=(e1>0&&e1<m.len); a[52]=(e2>0&&e2<m.len); a[53]=(ally>0&&ally==m.len&&ally<=2&&lead);
        a[54]=(!lead&&friendly&&!bomb); a[55]=(!lead&&friendly&&bomb); a[56]=(lead&&bomb);
        a[57]=(!lead&&!friendly&&bomb&&foe<=6);
        a[58]=(k==SINGLE)?higher[v]*0.02f:(k==PAIR?maybePair[v]*0.1f:maybeTriple[v]*0.1f);
        a[59]=(lead&&e1==1&&k==SINGLE&&!high); a[60]=(lead&&e2==1&&k==SINGLE&&!high);
        a[61]=(p.lastLead[mate]==k);
        a[62]=(led.passCeil[next][k]>0&&k<BOMB&&v>=led.passCeil[next][k]);
        a[63]=(led.passCeil[prev][k]>0&&k<BOMB&&v>=led.passCeil[prev][k]);
    };

    int best = 0; float bestQ = -1e30f;
    alignas(64) float A[4][BF_DA], H1[4][BF_H1], H2[4][BF_H2];
    int m = 0;
    for (; m + 4 <= n; m += 4) {
        float q0=net.b3, q1=net.b3, q2=net.b3, q3=net.b3;
        for (int b = 0; b < 4; ++b) {
            const Move &mv = moves.a[m + b]; encMove(mv, A[b]);
            const float * __restrict__ krow = net.wa[mv.kind];
            for (int j = 0; j < BF_H1; ++j) H1[b][j] = h1base[j] + krow[j];
        }
        q0+=net.skip[moves.a[m].kind]; q1+=net.skip[moves.a[m+1].kind]; q2+=net.skip[moves.a[m+2].kind]; q3+=net.skip[moves.a[m+3].kind];
        float * __restrict__ h10=H1[0], * __restrict__ h11=H1[1], * __restrict__ h12=H1[2], * __restrict__ h13=H1[3];
        for (int i = 11; i < BF_DA; ++i) {
            float v0=A[0][i], v1=A[1][i], v2=A[2][i], v3=A[3][i];
            if (v0==0.f && v1==0.f && v2==0.f && v3==0.f) continue;
            float sk=net.skip[i]; q0+=sk*v0; q1+=sk*v1; q2+=sk*v2; q3+=sk*v3;
            const float * __restrict__ row = net.wa[i];
            for (int j = 0; j < BF_H1; ++j) { float w=row[j]; h10[j]+=v0*w; h11[j]+=v1*w; h12[j]+=v2*w; h13[j]+=v3*w; }
        }
        float * __restrict__ h20=H2[0], * __restrict__ h21=H2[1], * __restrict__ h22=H2[2], * __restrict__ h23=H2[3];
        for (int j = 0; j < BF_H2; ++j) h20[j]=h21[j]=h22[j]=h23[j]=net.b2[j];
        for (int i = 0; i < BF_H1; ++i) {
            float v0=h10[i]>0.f?h10[i]:0.f, v1=h11[i]>0.f?h11[i]:0.f, v2=h12[i]>0.f?h12[i]:0.f, v3=h13[i]>0.f?h13[i]:0.f;
            const float * __restrict__ row = net.w2[i];
            for (int j = 0; j < BF_H2; ++j) { float w=row[j]; h20[j]+=v0*w; h21[j]+=v1*w; h22[j]+=v2*w; h23[j]+=v3*w; }
        }
        for (int j = 0; j < BF_H2; ++j) {
            float w=net.w3[j];
            q0+=(h20[j]>0.f?h20[j]:0.f)*w; q1+=(h21[j]>0.f?h21[j]:0.f)*w;
            q2+=(h22[j]>0.f?h22[j]:0.f)*w; q3+=(h23[j]>0.f?h23[j]:0.f)*w;
        }
        float qs[4]={q0,q1,q2,q3};
        for (int b = 0; b < 4; ++b) if (qs[b] > bestQ) { bestQ = qs[b]; best = m + b; }
    }
    for (; m < n; ++m) {
        const Move &mv = moves.a[m]; encMove(mv, A[0]);
        float * __restrict__ hp = H1[0];
        const float * __restrict__ krow = net.wa[mv.kind];
        for (int j = 0; j < BF_H1; ++j) hp[j] = h1base[j] + krow[j];
        float q = net.b3 + net.skip[mv.kind];
        for (int i = 11; i < BF_DA; ++i) {
            float v = A[0][i]; if (v == 0.f) continue;
            q += net.skip[i]*v;
            const float * __restrict__ row = net.wa[i];
            for (int j = 0; j < BF_H1; ++j) hp[j] += v*row[j];
        }
        std::copy_n(net.b2, BF_H2, H2[0]);
        for (int i = 0; i < BF_H1; ++i) {
            float v = hp[i]>0.f?hp[i]:0.f;
            const float * __restrict__ row = net.w2[i];
            for (int j = 0; j < BF_H2; ++j) H2[0][j] += v*row[j];
        }
        for (int j = 0; j < BF_H2; ++j) q += (H2[0][j]>0.f?H2[0][j]:0.f)*net.w3[j];
        if (q > bestQ) { bestQ = q; best = m; }
    }
    return moves.a[best];
}

struct FastContext12 {
    const Public &p;
    const Hand &h;
    const Ledger12 &led;
    int l, s, next, mate, prev;
    int n, ally, e1, e2, foe, t;
    bool lead, friendly;
    bool mayFlush = false, mayStraight = false;
    Shape base;
    HandPlan plan;
    int higher[18] = {}, maybePair[18] = {}, maybeTriple[18] = {};
    int unseenTotal = 0, unseenWild = 0, unseenJokers = 0, unseenLevel = 0;
    int maxUnseenSingle = 0, maxUnseenPair = 0, maxUnseenTriple = 0;
    float state[FS12] = {};

    FastContext12(const Public &pos, const Hand &hand, const Ledger12 &ledger)
        : p(pos), h(hand), led(ledger) {
        l = p.level;
        s = p.seat;
        next = (s + 1) & 3;
        mate = s ^ 2;
        prev = (s + 3) & 3;
        n = h.size;
        ally = p.counts[mate];
        e1 = p.counts[next];
        e2 = p.counts[prev];
        foe = std::min(e1 ? e1 : 30, e2 ? e2 : 30);
        t = p.target.high(l);
        lead = !p.target.kind;
        friendly = p.leader == mate;
        if (h.size >= 5) {
            int mw = std::min(int(h.wild), 1);
            for (int su = 0; su < 4 && !mayFlush; ++su) {
                if (pop(h.suit[su]) + mw >= 5) {
                    for (int e = 5; e <= 14; ++e) {
                        if (pop(h.suit[su] & run(e, 5)) + mw >= 5) { mayFlush = true; break; }
                    }
                }
            }
            unsigned rm = 0;
            for (int r = 2; r <= 14; ++r) if (h.n[r]) rm |= 1u << r;
            mayStraight = sequence(rm, 5);
        }
        base = profileFast12(h, l, mayFlush, mayStraight);

        unseenWild = 2 - p.used[4 * l + 1] - h.wild;
        for (int r = 2; r <= 16; ++r) {
            int rem = (r >= 15 ? 2 : 8);
            for (int c = 4 * r; c < 4 * r + (r >= 15 ? 1 : 4); ++c) rem -= p.used[c];
            rem -= h.n[r] + (r == l ? h.wild : 0);
            int v = power(r, l);
            int natRem = rem - (r == l ? unseenWild : 0);
            int withWild = natRem + (r < 15 ? unseenWild : 0);
            higher[v - 1] = rem;
            maybePair[v - 1] = withWild >= 2;
            maybeTriple[v - 1] = withWild >= 3;
            unseenTotal += rem;
            if (r >= 15) unseenJokers += rem;
            if (r == l) unseenLevel = rem;
            if (rem > 0) maxUnseenSingle = std::max(maxUnseenSingle, v);
            if (withWild >= 2) maxUnseenPair = std::max(maxUnseenPair, v);
            if (withWild >= 3) maxUnseenTriple = std::max(maxUnseenTriple, v);
        }
        for (int i = 15; i >= 1; --i) {
            higher[i] += higher[i + 1];
            maybePair[i] += maybePair[i + 1];
            maybeTriple[i] += maybeTriple[i + 1];
        }
        plan = decomposeHand(h, l, maxUnseenSingle, maxUnseenPair, maxUnseenTriple);

        float *x = state;
        int totalCards = unseenTotal + n;
        int alive = (p.counts[0] > 0) + (p.counts[1] > 0) + (p.counts[2] > 0) + (p.counts[3] > 0);
        bool leaderOut = !lead && p.counts[p.leader] == 0;
        bool lastToPass = !lead && (p.passes + 1 == alive - int(!leaderOut));
        int tk = p.target.kind;

        x[0] = 1.f;
        x[1] = lead;
        x[2] = friendly;
        x[3] = leaderOut;
        x[4] = leaderOut && friendly;
        x[5] = leaderOut && !friendly;
        x[6] = lastToPass;
        x[7] = p.passes * 0.5f;
        x[8] = p.finished * 0.5f;
        x[9] = p.finished > 0 && !((p.order[0] ^ s) & 1);
        x[10] = p.finished > 0 && ((p.order[0] ^ s) & 1);
        x[11] = p.finished == 2;
        x[12] = totalCards / 108.f;
        x[13] = n / 27.f;
        x[14] = ally / 27.f;
        x[15] = e1 / 27.f;
        x[16] = e2 / 27.f;
        x[17] = foe / 27.f;
        x[18] = (ally == 0);
        x[19] = (ally == 1);
        x[20] = (ally == 2);
        x[21] = (ally > 0 && ally <= 5);
        x[22] = (e1 == 1);
        x[23] = (e1 == 2);
        x[24] = (e1 > 0 && e1 <= 5);
        x[25] = (e2 == 1);
        x[26] = (e2 == 2);
        x[27] = (e2 > 0 && e2 <= 5);
        x[28] = (foe <= 5);
        x[29] = std::max(0, 9 - foe) / 8.f;
        x[30] = std::max(0, 8 - ally) / 8.f;
        x[31] = (p.leader == next);
        x[32] = (p.leader == prev);

        if (tk > 0 && tk <= 10) x[32 + tk] = 1.f;
        x[43] = t / 17.f;
        x[44] = p.target.tier() / 12.f;
        x[45] = p.target.len / 10.f;
        x[46] = (tk >= BOMB);
        x[47] = (!lead && tk == SINGLE && higher[t] == 0) ||
                (!lead && tk == PAIR && maybePair[t] == 0);

        x[48] = base.burden * 0.15f;
        x[49] = base.rounds * 0.12f;
        x[50] = base.bombs * 0.5f;
        x[51] = base.strong * 0.5f;
        x[52] = base.controls * 0.25f;
        x[53] = base.powerSum * 0.2f;
        x[54] = base.loose * 0.2f;
        x[55] = base.small * 0.25f;
        x[56] = base.pairs * 0.25f;
        x[57] = base.triples * 0.33f;
        x[58] = base.sequences * 0.5f;
        x[59] = h.wild * 0.5f;
        x[60] = base.last;
        x[61] = (base.rounds <= base.bombs + 1);
        x[62] = (h.n[16] * 0.5f);
        x[63] = (h.n[15] * 0.5f);

        x[64] = unseenWild * 0.5f;
        x[65] = unseenJokers * 0.25f;
        x[66] = unseenLevel * 0.125f;
        x[67] = maxUnseenSingle / 17.f;
        x[68] = maxUnseenPair / 17.f;
        x[69] = higher[14] * 0.1f;
        x[70] = higher[13] * 0.05f;
        x[71] = (n <= 6);
        x[72] = (n <= 10);
        x[73] = (e1 == 0);

        for (int j = 0; j < 3; ++j) {
            int seat = (s + j + 1) & 3;
            float *z = x + 74 + 7 * j;
            z[0] = (tk > 0 && tk < BOMB && led.passCeil[seat][tk] > 0) ? (18 - led.passCeil[seat][tk]) / 16.f : 0.f;
            z[1] = (led.passCeil[seat][SINGLE] > 0) ? (18 - led.passCeil[seat][SINGLE]) / 16.f : 0.f;
            z[2] = (led.passCeil[seat][PAIR] > 0) ? (18 - led.passCeil[seat][PAIR]) / 16.f : 0.f;
            z[3] = std::min(4, int(led.passUrgentNoBomb[seat])) * 0.25f;
            z[4] = std::min(4, int(led.bombsPlayed[seat])) * 0.25f;
            z[5] = (p.lastLead[seat] == tk && tk > 0);
            z[6] = (p.counts[seat] == p.target.len && !lead);
        }
        x[95] = (e2 == 0);

        // 96..111: Exact my-hand rank counts in power order + wild
        for (int r = 2; r <= 16; ++r) {
            x[96 + powerSlot(r, l)] = h.n[r] * (r >= 15 ? 0.5f : 0.25f);
        }
        x[111] = h.wild * 0.5f;

        // 112..127: Exact DP HandPlan + rich Ledger12 context
        x[112] = plan.minTurns * 0.1f;
        x[113] = plan.nonBombTurns * 0.1f;
        x[114] = plan.bombs * 0.5f;
        x[115] = plan.strongBombs * 0.5f;
        x[116] = plan.flushes * 0.5f;
        x[117] = plan.controlTurns * 0.25f;
        x[118] = plan.losingTurns * 0.15f;
        x[119] = std::clamp(plan.tempoSurplus * 0.2f, -2.f, 2.f);
        x[120] = (plan.tempoSurplus >= -1);
        x[121] = plan.twoTurn;
        x[122] = plan.lowSingles * 0.25f;
        x[123] = plan.deadCards * 0.15f;
        x[124] = std::min(4, int(led.partnerTakeover[mate])) * 0.25f;
        x[125] = std::min(4, int(led.partnerTakeover[next] + led.partnerTakeover[prev])) * 0.25f;
        x[126] = (led.passLateCeil[next][SINGLE] > 0) ? (18 - led.passLateCeil[next][SINGLE]) / 16.f : 0.f;
        x[127] = (led.passLateCeil[prev][SINGLE] > 0) ? (18 - led.passLateCeil[prev][SINGLE]) / 16.f : 0.f;
    }

    void encodeMove(const Move &m, float *a) const {
        std::memset(a, 0, FA12 * sizeof(float));
        int k = m.kind;
        a[k] = 1.f;
        if (!k) {
            a[11] = friendly;
            a[12] = !friendly;
            a[13] = (foe <= 5) && !friendly;
            a[14] = (foe <= 2) && !friendly;
            a[15] = (p.counts[p.leader] == 0) && !friendly;
            a[16] = (p.counts[p.leader] == 0) && friendly;
            a[17] = (ally <= 5) && friendly;
            a[18] = t / 17.f;
            a[19] = (p.target.kind >= BOMB);
            a[20] = base.bombs * 0.5f;
            a[21] = base.rounds * 0.12f;
            a[22] = base.burden * 0.15f;
            a[23] = base.last;
            a[24] = (base.rounds <= base.bombs + 1);
            a[25] = (p.counts[p.leader] <= 5) && !friendly;
            a[26] = (p.counts[p.leader] == 1) && !friendly;
            a[27] = (p.counts[p.leader] == 2) && !friendly;
            // New pass tactical features (64..79)
            a[64] = (plan.tempoSurplus >= -1) && !friendly;
            a[65] = (p.finished == 1 && p.order[0] == mate);
            a[66] = (p.finished == 1 && p.order[0] != mate && !friendly);
            a[67] = (led.partnerTakeover[mate] > 0) && friendly;
            a[68] = (ally <= 3 && friendly && p.target.kind < BOMB);
            a[69] = (e1 <= 3 || e2 <= 3) && !friendly;
            return;
        }
        int v = m.high(l);
        Hand left = h;
        left.play(m, l);
        Shape s2 = profileFast12(left, l, mayFlush, mayStraight);
        float progress = std::clamp(base.burden - s2.burden, -3.f, 3.f);
        float dRounds = std::clamp(float(base.rounds - s2.rounds), -2.f, 2.f);
        float dBombs = float(s2.bombs - base.bombs);
        int wilds = h.wild - left.wild;
        bool bomb = (k >= BOMB);
        bool high = (k == SINGLE) ? !higher[v]
                  : (k == PAIR)   ? !maybePair[v]
                  : (k == TRIPLE || k == HOUSE) ? !maybeTriple[v]
                  : (bomb || v >= 14);
        bool close = (s2.rounds - s2.bombs <= 1);

        a[11] = v / 17.f;
        a[12] = m.len / 10.f;
        a[13] = m.tier() / 12.f;
        a[14] = wilds * 0.5f;
        a[15] = bomb;
        a[16] = high;
        a[17] = (k == HOUSE) ? power(m.pair, l) / 17.f : 0.f;
        a[18] = (m.len == h.n[m.rank] && k <= TRIPLE);
        a[19] = (left.n[m.rank] > 0 && k <= HOUSE);
        a[20] = (k == HOUSE && left.n[m.pair] > 0);
        a[21] = (v >= 15);
        a[22] = (m.rank == l);
        a[23] = (k == BOMB && m.len >= 5);
        a[24] = (k == BOMB && m.len >= 6);

        a[25] = left.size / 27.f;
        a[26] = s2.burden * 0.15f;
        a[27] = s2.rounds * 0.12f;
        a[28] = s2.bombs * 0.5f;
        a[29] = s2.strong * 0.5f;
        a[30] = s2.controls * 0.25f;
        a[31] = s2.powerSum * 0.2f;
        a[32] = s2.loose * 0.2f;
        a[33] = s2.small * 0.25f;
        a[34] = left.wild * 0.5f;
        a[35] = s2.last;
        a[36] = close;
        a[37] = (s2.bombs >= s2.rounds);
        a[38] = (left.size == 1);
        a[39] = (left.size == 2);
        a[40] = (left.size <= 5);
        a[41] = progress;
        a[42] = dRounds;
        a[43] = dBombs;
        a[44] = float(base.loose - s2.loose) * 0.33f;

        a[45] = float(base.small - s2.small) * 0.33f;
        a[46] = float(base.controls - s2.controls) * 0.5f;
        a[47] = float(base.powerSum - s2.powerSum) * 0.25f;
        a[48] = (e1 == m.len);
        a[49] = (e2 == m.len);
        a[50] = (ally == m.len);
        a[51] = (e1 > 0 && e1 < m.len);
        a[52] = (e2 > 0 && e2 < m.len);
        a[53] = (ally > 0 && ally == m.len && ally <= 2 && lead);
        a[54] = (!lead && friendly && !bomb);
        a[55] = (!lead && friendly && bomb);
        a[56] = (lead && bomb);
        a[57] = (!lead && !friendly && bomb && foe <= 6);
        a[58] = (k == SINGLE) ? higher[v] * 0.02f : (k == PAIR ? maybePair[v] * 0.1f : maybeTriple[v] * 0.1f);
        a[59] = (lead && e1 == 1 && k == SINGLE && !high);
        a[60] = (lead && e2 == 1 && k == SINGLE && !high);
        a[61] = (p.lastLead[mate] == k);
        a[62] = (led.passCeil[next][k] > 0 && k < BOMB && v >= led.passCeil[next][k]);
        a[63] = (led.passCeil[prev][k] > 0 && k < BOMB && v >= led.passCeil[prev][k]);

        // New tactical move features (64..79)
        a[64] = (k < BOMB && dBombs < 0); // splits a bomb!
        a[65] = (k < BOMB && wilds > 0);  // spends wild on non-bomb!
        a[66] = (s2.last && high);        // 2-hand likely-unbeatable exit!
        a[67] = (lead && (e1 == 2 || e2 == 2) && k == PAIR && !high);
        a[68] = (lead && (e1 == 1 || e2 == 1) && k != SINGLE && !bomb);
        a[69] = (lead && (e1 == 2 || e2 == 2) && k != PAIR && !bomb);
        a[70] = (k < BOMB && led.leadKindCnt[mate][k] > 0 && lead);
        a[71] = (k < BOMB && led.passLateCeil[next][k] > 0 && v >= led.passLateCeil[next][k]);
        a[72] = (k < BOMB && led.passLateCeil[prev][k] > 0 && v >= led.passLateCeil[prev][k]);
        a[73] = (p.finished == 1 && p.order[0] == mate && !bomb && high);
        a[74] = (p.finished == 1 && p.order[0] != mate && bomb);
        a[75] = (k == FLUSH);
        a[76] = (k == KINGS);
        a[77] = (left.size <= 5 && s2.bombs >= 1 && s2.rounds <= 2);
        a[78] = (!lead && !friendly && p.counts[p.leader] <= 3 && high);
        a[79] = (!lead && friendly && p.counts[p.leader] == 0); // overtaking partner wind-pass
    }
};

inline int fastEval12(const FastNet12 &net, const Public &p, const Hand &h, const Ledger12 &led,
                      const List &moves, float *logits, float *stateVal = nullptr) {
    int n = moves.count;
    if (n <= 1) {
        if (logits) logits[0] = 0.f;
        return 0;
    }
    for (int i = 0; i < n; ++i) {
        if (moves.a[i].len == h.size) {
            if (logits) {
                for (int j = 0; j < n; ++j) logits[j] = -1e4f;
                logits[i] = 1e4f;
            }
            return i;
        }
    }
    FastContext12 ctx(p, h, led);
    alignas(64) float h1base[FH1_12];
    std::copy_n(net.b1, FH1_12, h1base);
    for (int i = 0; i < FS12; ++i) {
        float v = ctx.state[i];
        if (v != 0.f) {
            const float * __restrict__ row = net.ws[i];
            float * __restrict__ dst = h1base;
            for (int j = 0; j < FH1_12; ++j) dst[j] += v * row[j];
        }
    }
    if (stateVal) {
        float sv = net.bv;
        for (int j = 0; j < FH1_12; ++j) {
            float act = h1base[j] > 0.f ? h1base[j] : 0.f;
            sv += net.wv[j] * act;
        }
        *stateVal = sv;
    }
    int best = 0;
    float bestScore = -1e30f;
    alignas(64) float A[4][FA12];
    alignas(64) float H1[4][FH1_12];
    alignas(64) float H2[4][FH2_12];
    int m = 0;
    for (; m + 4 <= n; m += 4) {
        float q0 = net.b3, q1 = net.b3, q2 = net.b3, q3 = net.b3;
        for (int b = 0; b < 4; ++b) {
            const Move &mv = moves.a[m + b];
            ctx.encodeMove(mv, A[b]);
            const float * __restrict__ krow = net.wa[mv.kind];
            float * __restrict__ dst = H1[b];
            for (int j = 0; j < FH1_12; ++j) dst[j] = h1base[j] + krow[j];
        }
        q0 += net.skip[moves.a[m].kind];
        q1 += net.skip[moves.a[m + 1].kind];
        q2 += net.skip[moves.a[m + 2].kind];
        q3 += net.skip[moves.a[m + 3].kind];
        float * __restrict__ h10 = H1[0], * __restrict__ h11 = H1[1];
        float * __restrict__ h12 = H1[2], * __restrict__ h13 = H1[3];
        for (int i = 11; i < FA12; ++i) {
            float v0 = A[0][i], v1 = A[1][i], v2 = A[2][i], v3 = A[3][i];
            if (v0 == 0.f && v1 == 0.f && v2 == 0.f && v3 == 0.f) continue;
            float sk = net.skip[i];
            q0 += sk * v0; q1 += sk * v1; q2 += sk * v2; q3 += sk * v3;
            const float * __restrict__ row = net.wa[i];
            for (int j = 0; j < FH1_12; ++j) {
                float w = row[j];
                h10[j] += v0 * w; h11[j] += v1 * w; h12[j] += v2 * w; h13[j] += v3 * w;
            }
        }
        float * __restrict__ h20 = H2[0], * __restrict__ h21 = H2[1];
        float * __restrict__ h22 = H2[2], * __restrict__ h23 = H2[3];
        for (int j = 0; j < FH2_12; ++j) h20[j] = h21[j] = h22[j] = h23[j] = net.b2[j];
        for (int i = 0; i < FH1_12; ++i) {
            float v0 = h10[i] > 0.f ? h10[i] : 0.f;
            float v1 = h11[i] > 0.f ? h11[i] : 0.f;
            float v2 = h12[i] > 0.f ? h12[i] : 0.f;
            float v3 = h13[i] > 0.f ? h13[i] : 0.f;
            const float * __restrict__ row = net.w2[i];
            for (int j = 0; j < FH2_12; ++j) {
                float w = row[j];
                h20[j] += v0 * w; h21[j] += v1 * w; h22[j] += v2 * w; h23[j] += v3 * w;
            }
        }
        for (int j = 0; j < FH2_12; ++j) {
            float w = net.w3[j];
            q0 += (h20[j] > 0.f ? h20[j] : 0.f) * w;
            q1 += (h21[j] > 0.f ? h21[j] : 0.f) * w;
            q2 += (h22[j] > 0.f ? h22[j] : 0.f) * w;
            q3 += (h23[j] > 0.f ? h23[j] : 0.f) * w;
        }
        float qs[4] = {q0, q1, q2, q3};
        for (int b = 0; b < 4; ++b) {
            if (logits) logits[m + b] = qs[b];
            if (qs[b] > bestScore) { bestScore = qs[b]; best = m + b; }
        }
    }
    for (; m < n; ++m) {
        const Move &mv = moves.a[m];
        ctx.encodeMove(mv, A[0]);
        float * __restrict__ h1p = H1[0];
        const float * __restrict__ krow = net.wa[mv.kind];
        for (int j = 0; j < FH1_12; ++j) h1p[j] = h1base[j] + krow[j];
        float q = net.b3 + net.skip[mv.kind];
        for (int i = 11; i < FA12; ++i) {
            float v = A[0][i];
            q += net.skip[i] * v;
            const float * __restrict__ row = net.wa[i];
            for (int j = 0; j < FH1_12; ++j) h1p[j] += v * row[j];
        }
        std::copy_n(net.b2, FH2_12, H2[0]);
        float * __restrict__ h2p = H2[0];
        for (int i = 0; i < FH1_12; ++i) {
            float v = h1p[i] > 0.f ? h1p[i] : 0.f;
            const float * __restrict__ row = net.w2[i];
            for (int j = 0; j < FH2_12; ++j) h2p[j] += v * row[j];
        }
        for (int j = 0; j < FH2_12; ++j) {
            float act = h2p[j] > 0.f ? h2p[j] : 0.f;
            q += net.w3[j] * act;
        }
        if (logits) logits[m] = q;
        if (q > bestScore) { bestScore = q; best = m; }
    }
    return best;
}

inline Move fastDecide12(const FastNet12 &net, const Public &p, const Hand &h, const Ledger12 &led) {
    List moves;
    bool mf = false, ms = false;
    genMovesFast12(h, p.level, p.target, mf, ms, moves, false);
    int idx = fastEval12(net, p, h, led, moves, nullptr, nullptr);
    return moves.a[idx];
}

// ============================================================================
// 4. OmniValNet12: 4-Hand Omniscient Value Network (144 -> 160 -> 96 -> 10)
// Evaluates ANY complete 4-hand state inside a sampled world in ~12 us!
// Canonicalized to current acting seat p.seat (0=actor, 1=next, 2=mate, 3=prev).
// ============================================================================
constexpr int OV_IN = 144;
constexpr int OV_H1 = 160;
constexpr int OV_H2 = 96;
constexpr int OV_OUT = 10; // [0..5] net6, [6..9] first4

struct OmniValOut {
    float netProb[6];
    float firstProb[4];
    float expectedNet() const {
        return 3.f * (netProb[5] - netProb[0])
             + 2.f * (netProb[4] - netProb[1])
             + (netProb[3] - netProb[2]);
    }
    float expectedWin() const {
        float team = firstProb[0] + firstProb[2] - firstProb[1] - firstProb[3];
        float fromNet = (netProb[5] + netProb[4] + netProb[3]) - (netProb[2] + netProb[1] + netProb[0]);
        return 0.5f * (team + fromNet);
    }
    float utility(float winBonus) const {
        return expectedNet() + winBonus * expectedWin();
    }
};

struct OmniValNet12 {
    float w1[OV_IN][OV_H1];
    float b1[OV_H1];
    float w2[OV_H1][OV_H2];
    float b2[OV_H2];
    float w3[OV_H2][OV_OUT];
    float b3[OV_OUT];

    void forward(const float *x, OmniValOut &out) const {
        alignas(32) float h1[OV_H1];
        alignas(32) float h2[OV_H2];
        alignas(32) float y[OV_OUT];
        reluLayer(x, w1, b1, h1, true);
        reluLayer(h1, w2, b2, h2, true);
        reluLayer(h2, w3, b3, y, false);
        std::copy_n(y, 6, out.netProb);
        ten::normalize(out.netProb, 6);
        std::copy_n(y + 6, 4, out.firstProb);
        ten::normalize(out.firstProb, 4);
    }
};
constexpr int OV_PARAMS = OV_IN * OV_H1 + OV_H1 + OV_H1 * OV_H2 + OV_H2 + OV_H2 * OV_OUT + OV_OUT;
static_assert(sizeof(OmniValNet12) == OV_PARAMS * sizeof(float));

// Fast check if hand h can beat target with a regular play (exact for SINGLE/PAIR/TRIPLE/HOUSE, fast approx for runs)
inline bool fastCanBeatRegular(const Hand &h, int level, const Move &t) {
    if (!t.kind || t.kind >= BOMB || h.size < t.len) return false;
    int th = t.high(level);
    int w = h.wild;
    if (t.kind == SINGLE) {
        for (int r = 2; r <= 16; ++r)
            if ((h.n[r] > 0 || (r == level && w > 0)) && power(r, level) > th) return true;
        return false;
    }
    if (t.kind == PAIR || t.kind == TRIPLE) {
        int need = t.kind;
        for (int r = 2; r <= 16; ++r)
            if (power(r, level) > th && h.n[r] + (r < 15 ? w : 0) >= need) return true;
        return false;
    }
    if (t.kind == HOUSE) {
        for (int r = 2; r <= 16; ++r) {
            if (power(r, level) <= th) continue;
            int needT = std::max(0, 3 - int(h.n[r]));
            if (r >= 15 && needT > 0) continue;
            if (needT > w) continue;
            int rw = w - needT;
            for (int pr = 2; pr <= 16; ++pr) {
                if (pr != r && h.n[pr] + (pr < 15 ? rw : 0) >= 2) return true;
            }
        }
        return false;
    }
    int each = t.kind - STRAIGHT + 1, len = (each == 1 ? 5 : 6 / each);
    for (int e = th + 1; e <= 14; ++e) {
        int need = 0;
        for (unsigned mask = run(e, len); mask && need <= w; mask &= mask - 1)
            need += std::max(0, each - int(h.n[first(mask)]));
        if (need <= w) return true;
    }
    return false;
}

inline void encodeOmniVal(const Table &t, float *x) {
    std::memset(x, 0, OV_IN * sizeof(float));
    const Public &p = t.pub;
    int actor = p.seat;
    int l = p.level;
    int totalCards = 0;

    for (int j = 0; j < 4; ++j) {
        int s = (actor + j) & 3;
        const Hand &h = t.hands[s];
        totalCards += h.size;
        float *z = x + j * 28;
        if (!h.size) {
            z[17] = 1.f; // counts == 0
            continue;
        }
        for (int r = 2; r <= 16; ++r) {
            if (h.n[r]) z[powerSlot(r, l)] = h.n[r] * (r >= 15 ? 0.5f : 0.25f);
        }
        z[15] = h.wild * 0.5f;
        Shape sh = fastProfileExact(h, l);
        z[16] = h.size / 27.f;
        z[17] = 0.f;
        z[18] = (h.size == 1);
        z[19] = (h.size == 2);
        z[20] = (h.size <= 5);
        z[21] = sh.rounds * 0.12f;
        z[22] = sh.burden * 0.15f;
        z[23] = sh.bombs * 0.5f;
        z[24] = sh.strong * 0.5f;
        z[25] = sh.controls * 0.25f;
        z[26] = sh.loose * 0.2f;
        z[27] = sh.last;
    }

    // 112..143: Global & exact beatability (32 dims)
    x[112] = (!p.target.kind);
    if (p.target.kind && p.leader < 4) x[113 + ((p.leader + 4 - actor) & 3)] = 1.f; // 113..116
    if (p.target.kind > 0 && p.target.kind <= 10) x[116 + p.target.kind] = 1.f;     // 117..126
    x[127] = p.target.kind ? p.target.high(l) / 17.f : 0.f;
    x[128] = p.target.tier() / 12.f;
    x[129] = p.target.len / 10.f;
    x[130] = p.passes * 0.5f;
    x[131] = p.finished * 0.5f;
    x[132] = (p.finished > 0 && !((p.order[0] ^ actor) & 1));
    x[133] = (p.finished > 0 && ((p.order[0] ^ actor) & 1));
    x[134] = (p.finished == 2);
    x[135] = totalCards / 108.f;

    for (int j = 0; j < 4; ++j) {
        int s = (actor + j) & 3;
        const Hand &h = t.hands[s];
        if (!h.size) continue;
        x[136 + j] = fastCanBeatRegular(h, l, p.target);
        bool canExit1 = false;
        if (h.size <= 10 && one(h)) {
            if (!p.target.kind) canExit1 = true;
            else {
                List tmp;
                bool mf = false, ms = false;
                genMovesFast12(h, l, p.target, mf, ms, tmp, false);
                for (int i = 0; i < tmp.count; ++i) {
                    if (tmp.a[i].len == h.size) { canExit1 = true; break; }
                }
            }
        }
        x[140 + j] = canExit1;
    }
}

// ============================================================================
// 5. WideChoices12: Preserves distinct-suit flushes + FastNet12 + V8/V9/V10 recall
// ============================================================================
constexpr int MAX_WIDE12 = 16;

struct WideChoices12 {
    List moves;
    int id[MAX_WIDE12] = {};
    int n = 0;
    int best = 0;
    int v9Best = 0;
    student::Features features[MAX_WIDE12];
    double v9Score[MAX_WIDE12] = {};
    float v10Value[MAX_WIDE12] = {};
    float v10Margin[MAX_WIDE12] = {};
    float v10Net[MAX_WIDE12] = {};
    float v10Win[MAX_WIDE12] = {};
    float v8Prior[MAX_WIDE12] = {};
    ten::Prediction forecast[MAX_WIDE12];
    float fastLogits[512] = {};
    float fastBestLogit = 0.f;
    float fastStateVal = 0.f;

    const Move &operator[](int i) const { return moves.a[id[i]]; }

    static inline bool sameAction(const Move &m, const Move &f) {
        if (m.kind != f.kind || m.rank != f.rank || m.len != f.len || m.pair != f.pair)
            return false;
        // Preserve distinct-suit straight flushes (different suits can break/keep bombs differently!)
        if (m.kind == FLUSH) {
            int ms = -1, fs = -1;
            for (int i = 0; i < m.len; ++i) if (m.card[i] < 60) { ms = m.card[i] % 4; break; }
            for (int i = 0; i < f.len; ++i) if (f.card[i] < 60) { fs = f.card[i] % 4; break; }
            if (ms != fs) return false;
        }
        return true;
    }

    void evaluate(const ten::Prior &prior, const ten::Trained *v10nets,
                  const ten::Settings &cfg, const Public &p, const Hand &h,
                  const student::Recent &recent, const Ledger12 *led = nullptr,
                  const FastNet12 *fast = nullptr) {
        Generator12(h, p.level, p.target).fill(moves);
        Scores base;
        int fastIdx = base.eval(moves, prior.first.actor, p, h);
        n = 1;
        id[0] = fastIdx;
        v9Score[0] = 0.0;
        v10Value[0] = v10Margin[0] = v10Net[0] = v10Win[0] = v8Prior[0] = 0.f;
        best = v9Best = 0;
        fastBestLogit = fastStateVal = 0.f;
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

        int fastRank[512];
        bool hasFast = (fast != nullptr && led != nullptr);
        if (hasFast) {
            int fb = fastEval12(*fast, p, h, *led, moves, fastLogits, &fastStateVal);
            fastBestLogit = fastLogits[fb];
            for (int i = 0; i < base.n; ++i) fastRank[i] = i;
            std::sort(fastRank, fastRank + base.n, [&](int a, int b) {
                return fastLogits[a] != fastLogits[b] ? fastLogits[a] > fastLogits[b] : a < b;
            });
        }

        const int v8Best = ranking[0];
        const int remaining = p.counts[0] + p.counts[1] + p.counts[2] + p.counts[3];
        const int cap = remaining > 70 ? 12 : remaining > 42 ? 14 : MAX_WIDE12;
        const float limit = remaining > 70 ? 22.f : remaining > 40 ? 28.f : 42.f;

        n = 0;
        auto add = [&](int i, bool force) {
            if (n >= cap) return;
            if (!force && v8p[v8Best] - v8p[i] > limit) return;
            const Move &m = moves.a[i];
            for (int j = 0; j < n; ++j) {
                if (sameAction(m, moves.a[id[j]])) return;
            }
            id[n++] = i;
        };

        add(v8Best, true);
        if (hasFast) {
            add(fastRank[0], true);
            if (base.n > 1) add(fastRank[1], true);
            if (base.n > 2) add(fastRank[2], true);
        }
        if (p.target.kind) {
            add(0, true); // PASS
            for (int j = 0; j < base.n; ++j) {
                if (moves.a[ranking[j]].kind > PASS && moves.a[ranking[j]].kind < BOMB) {
                    add(ranking[j], true);
                    break;
                }
            }
            int bombsAdded = 0;
            for (int j = 0; j < base.n && bombsAdded < 2; ++j) {
                if (moves.a[ranking[j]].kind >= BOMB) {
                    int prevN = n;
                    add(ranking[j], true);
                    if (n > prevN) ++bombsAdded;
                }
            }
        } else {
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

        ten::Outside o(p, h);
        double maxV9 = v9Score[v9Best], runner = -100.0, passScore = -100.0;
        for (int i = 0; i < n; ++i) {
            if (i != v9Best) runner = std::max(runner, v9Score[i]);
            if (!moves.a[id[i]].kind) passScore = v9Score[i];
        }
        float pred[MAX_WIDE12][2];
        for (int k = 0; k < n; ++k) {
            ten::Input row;
            encodeWide10(p, h, recent, o, k, maxV9, runner, passScore, row);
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

    // Shared 432-dim V10 feature encoding (reused by SetCoreNet12 input encoder)
    void encodeWide10(const Public &p, const Hand &hand, const student::Recent &trail,
                      const ten::Outside &o, int choice, double maxV9, double runner,
                      double passScore, ten::Input &row) const {
        row = {};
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
        x[293] = std::min(8, n) / 8.f;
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
                        ++powerful; bomb = true;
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
                standard = true; ++ng; strongest = std::max(strongest, a);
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
                    bomb = true; ++flushes; least = std::min(least, 5);
                }
            }
        }
        if (o.n[15] + o.n[16] == 4 && k != KINGS) { bomb = true; least = std::min(least, 4); }
        x[336] = marks * 0.04f; x[337] = ng * 0.12f; x[338] = powerful * 0.1f; x[339] = flushes * 0.04f;
        x[340] = largest * 0.125f; x[341] = strongest * 0.125f;
        x[342] = standard; x[343] = bomb; x[344] = !standard && !bomb;
        x[345] = least <= 4; x[346] = least == 5; x[347] = least >= 6 && bomb;
        x[348] = o.maximum / 17.f; x[349] = o.highPair / 17.f; x[350] = o.highTriple / 17.f;
        x[351] = o.wild == 0; x[352] = o.total / 81.f;
        x[353] = high / 17.f; x[354] = t.len / 8.f; x[355] = t.tier() / 10.f;
        x[356] = (o.maximum - high) / 17.f; x[357] = (o.highPair - high) / 17.f;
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
            z[0] = count == 1; z[1] = count == 2; z[2] = count == t.len;
            z[3] = count < t.len; z[4] = count < least; z[5] = count == o.total;
            z[6] = standard && count >= t.len; z[7] = bomb && count >= least;
            z[8] = (z[6] || z[7]) && count == t.len;
            z[9] = firstLive == seat + 1; z[10] = p.leader == seat;
            z[11] = p.lastLead[seat] == SINGLE; z[12] = p.lastLead[seat] == PAIR;
            z[13] = p.lastLead[seat] >= BOMB;
            z[14] = p.shown[seat][level] * 0.25f;
            z[15] = (p.shown[seat][15] + p.shown[seat][16]) * 0.5f;
            int age = 0;
            for (auto e : trail.last) {
                ++age;
                if (e.seat != seat || (!e.kind && !e.against)) continue;
                float wt = 1.f / (1.f + 0.08f * age);
                if (!e.kind) {
                    if ((e.ledBy ^ seat) == 2) z[16] += wt * 0.33f;
                    else if (e.against == k) z[17] = std::max(z[17], wt * (high - e.required) / 10.f);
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
        x[428] = threat; x[429] = canCut;
        x[430] = !canCut && m.kind && x[109];
        x[431] = !x[408 + 6] && !x[408 + 7] && x[388 + 8] && m.kind;
    }
};

// ============================================================================
// 6. SetCoreNet12: 672-dim Set-Aware Cross-Candidate Attention Residual Network
// ============================================================================
constexpr int SC_IN = 672;
constexpr int SC_H1 = 224;
constexpr int SC_H2 = 128;
constexpr int SC_CTX = 144;
constexpr int SC_BEL = 36;
constexpr int SC_HV = 112;
constexpr int SC_END = 13; // [0..5] net6, [6..9] first4, [10] qNet, [11] qWin, [12] policyLogit

struct SetCoreInput {
    float x[SC_IN] = {};
};

struct SetCorePred {
    float bel[SC_BEL];
    float netProb[6];
    float firstProb[4];
    float qNet;
    float qWin;
    float policyLogit;

    float distNet() const {
        return 3.f * (netProb[5] - netProb[0])
             + 2.f * (netProb[4] - netProb[1])
             + (netProb[3] - netProb[2]);
    }
    float distWin() const {
        float team = firstProb[0] + firstProb[2] - firstProb[1] - firstProb[3];
        float fromNet = (netProb[5] + netProb[4] + netProb[3]) - (netProb[2] + netProb[1] + netProb[0]);
        return 0.5f * (team + fromNet);
    }
};

struct SetCoreNet12 {
    float w1[SC_IN][SC_H1];
    float b1[SC_H1];
    float wr[SC_H1][SC_H1];
    float br[SC_H1];
    float w2[SC_H1][SC_H2];
    float b2[SC_H2];
    float watt[SC_H2];
    float batt;
    float wctx[3 * SC_H2][SC_CTX];
    float bctx[SC_CTX];
    float wb[SC_CTX][SC_BEL];
    float bb[SC_BEL];
    float wv[SC_CTX + SC_BEL][SC_HV];
    float bv[SC_HV];
    float we[SC_HV][SC_END];
    float be[SC_END];

    // Forward pass over ALL N candidates simultaneously with O(N) Cross-Candidate Attention + MaxPool!
    void forwardSet(const SetCoreInput *in, int N, SetCorePred *out) const {
        alignas(32) float z[MAX_WIDE12][SC_H2];
        float attLogit[MAX_WIDE12];
        alignas(32) float h1[SC_H1];
        alignas(32) float hr[SC_H1];

        for (int k = 0; k < N; ++k) {
            ReturnModel::layer(in[k].x, w1, b1, h1, true);
            ReturnModel::layer(h1, wr, br, hr, true);
            for (int i = 0; i < SC_H1; ++i) hr[i] += h1[i];
            ReturnModel::layer(hr, w2, b2, z[k], true);
            float a = batt;
            for (int i = 0; i < SC_H2; ++i) a += z[k][i] * watt[i];
            attLogit[k] = a;
        }

        // Compute attention-weighted pool ctxAtt and elementwise max pool ctxMax across all N candidates!
        float mxA = attLogit[0];
        for (int k = 1; k < N; ++k) mxA = std::max(mxA, attLogit[k]);
        float alpha[MAX_WIDE12], sumA = 0.f;
        for (int k = 0; k < N; ++k) {
            alpha[k] = std::exp(attLogit[k] - mxA);
            sumA += alpha[k];
        }
        alignas(32) float ctxAtt[SC_H2] = {};
        alignas(32) float ctxMax[SC_H2];
        std::copy_n(z[0], SC_H2, ctxMax);
        for (int k = 0; k < N; ++k) {
            float w = alpha[k] / sumA;
            for (int i = 0; i < SC_H2; ++i) {
                ctxAtt[i] += w * z[k][i];
                if (z[k][i] > ctxMax[i]) ctxMax[i] = z[k][i];
            }
        }

        // Per-candidate context-conditioned value, belief, Q, and policy heads!
        alignas(32) float cat[3 * SC_H2];
        alignas(32) float shared[SC_CTX + SC_BEL];
        alignas(32) float hv[SC_HV];
        alignas(32) float y[SC_END];
        for (int k = 0; k < N; ++k) {
            for (int i = 0; i < SC_H2; ++i) {
                cat[i] = z[k][i];
                cat[SC_H2 + i] = z[k][i] - ctxAtt[i];
                cat[2 * SC_H2 + i] = z[k][i] - ctxMax[i];
            }
            ReturnModel::layer(cat, wctx, bctx, shared, true);
            ReturnModel::layer(shared, wb, bb, out[k].bel, false);
            for (int off = 0; off < 32; off += 8) ten::normalize(out[k].bel + off, 8);
            ten::normalize(out[k].bel + 32, 4);

            std::copy_n(out[k].bel, SC_BEL, shared + SC_CTX);
            ReturnModel::layer(shared, wv, bv, hv, true);
            ReturnModel::layer(hv, we, be, y, false);

            std::copy_n(y, 6, out[k].netProb);
            ten::normalize(out[k].netProb, 6);
            std::copy_n(y + 6, 4, out[k].firstProb);
            ten::normalize(out[k].firstProb, 4);
            out[k].qNet = y[10];
            out[k].qWin = y[11];
            out[k].policyLogit = y[12];
        }
    }
};
constexpr int SETCORE_PARAMS =
    SC_IN * SC_H1 + SC_H1 +
    SC_H1 * SC_H1 + SC_H1 +
    SC_H1 * SC_H2 + SC_H2 +
    SC_H2 + 1 +
    (3 * SC_H2) * SC_CTX + SC_CTX +
    SC_CTX * SC_BEL + SC_BEL +
    (SC_CTX + SC_BEL) * SC_HV + SC_HV +
    SC_HV * SC_END + SC_END;
static_assert(sizeof(SetCoreNet12) == SETCORE_PARAMS * sizeof(float));

// Encode the full 672-dim SetCoreInput for candidate `k` inside WideChoices12 `w`.
inline void encodeSetCore12(const Public &p, const Hand &h, const student::Recent &recent,
                            const Ledger12 &led, const ten::Outside &o, const HandPlan &basePlan,
                            const CardBeliefOut &cb, const WideChoices12 &w, int k,
                            double maxV9, double runnerV9, double passV9, float bestV10M,
                            SetCoreInput &out) {
    out = {};
    float *x = out.x;
    ten::Input v10in;
    w.encodeWide10(p, h, recent, o, k, maxV9, runnerV9, passV9, v10in);
    std::copy_n(v10in.x, 432, x);

    const Move &m = w[k];
    const int level = p.level, s = p.seat;
    Hand left = h;
    left.play(m, level);

    // 432..508: Exact rank counts (left, outside, shown[3]) + wilds
    for (int r = 2; r <= 16; ++r) {
        int slot = powerSlot(r, level);
        float nh = (r >= 15) ? 0.5f : 0.25f;
        float np = (r >= 15) ? 0.5f : 0.125f;
        x[432 + slot] = left.n[r] * nh;
        x[448 + slot] = o.n[r] * np;
        for (int j = 0; j < 3; ++j) {
            int seat = (s + j + 1) & 3;
            x[464 + 15 * j + slot] = p.shown[seat][r] * nh;
        }
    }
    x[447] = left.wild * 0.5f;
    x[463] = o.wild * 0.5f;

    // 509..532: Full-game Ledger signals (3 seats x 8)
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

    // 533..544: FastNet12 + WideV10 summaries
    float fl = w.fastLogits[w.id[k]];
    const float *pr = w.forecast[k].prob;
    float oppReg = 0.f, oppBomb = 0.f, oppFin = 0.f, mateReg = 0.f;
    for (int mask = 0; mask < 8; ++mask) {
        if (mask & 5) { oppReg += pr[mask]; oppBomb += pr[8 + mask]; oppFin += pr[16 + mask]; }
        if (mask & 2) mateReg += pr[mask];
    }
    x[533] = std::clamp(fl * 0.1f, -3.f, 3.f);
    x[534] = std::clamp((fl - w.fastBestLogit) * 0.2f, -3.f, 0.f);
    x[535] = float(fl >= w.fastBestLogit - 1e-5f);
    x[536] = std::clamp(w.fastStateVal * 0.25f, -1.5f, 1.5f);
    x[537] = std::clamp(w.v10Margin[k], -4.f, 4.f);
    x[538] = std::clamp(w.v10Margin[k] - bestV10M, -4.f, 0.f);
    x[539] = w.v10Net[k] * 0.25f;
    x[540] = w.v10Win[k];
    x[541] = float(k == w.best);
    x[542] = oppReg;
    x[543] = oppBomb;
    x[544] = oppFin;

    // 545..559: Critical tactical flags
    int e1 = p.counts[(s + 1) & 3], e2 = p.counts[(s + 3) & 3], ally = p.counts[s ^ 2];
    int foe = std::min(e1 ? e1 : 30, e2 ? e2 : 30);
    bool isLead = !p.target.kind;
    bool friendly = (p.leader == (s ^ 2));
    int high = m.kind ? m.high(level) : p.target.high(level);
    Shape s2 = profile(left, level);
    bool ge = isGuaranteedExit12(p, h, m);

    x[545] = ge;
    x[546] = (isLead && (e1 == 1 || e2 == 1) && m.kind == SINGLE && high < o.maximum);
    x[547] = (isLead && (e1 == 2 || e2 == 2) && m.kind == PAIR && high < o.highPair);
    x[548] = (isLead && ally == 1 && e1 != 1 && e2 != 1 && m.kind == SINGLE);
    x[549] = (isLead && ally == 2 && e1 != 2 && e2 != 2 && m.kind == PAIR);
    x[550] = (!m.kind && p.target.kind && !friendly && p.counts[p.leader] == 0);
    x[551] = (!m.kind && p.target.kind && friendly && p.counts[p.leader] == 0);
    x[552] = (m.kind >= BOMB && !isLead && !friendly && foe <= 5);
    x[553] = (p.finished == 1 && p.order[0] == (s ^ 2) && m.kind > PASS);
    x[554] = (p.finished == 1 && p.order[0] != (s ^ 2) && m.kind >= BOMB);
    x[555] = (isLead && m.kind > PASS && m.kind < BOMB && x[342] == 0.f);
    x[556] = s2.last;
    x[557] = (s2.rounds <= 2);
    x[558] = (s2.bombs >= s2.rounds);
    x[559] = mateReg;

    // 560..625 (66 dims): CardBeliefNet12 per-seat posterior!
    for (int j = 0; j < 3; ++j) {
        for (int t = 0; t < 6; ++t) x[560 + j * 6 + t] = cb.threat[j][t];
    }
    int unseenSlot[16] = {};
    for (int r = 2; r <= 16; ++r) unseenSlot[powerSlot(r, level)] = o.n[r];
    unseenSlot[15] = o.wild;
    for (int j = 0; j < 3; ++j) {
        for (int slot = 0; slot < 15; ++slot) {
            float norm = (slot >= 13) ? 0.5f : 0.25f;
            x[578 + j * 15 + slot] = float(unseenSlot[slot]) * cb.cardProb[slot][j] * norm;
        }
        x[623 + j] = float(unseenSlot[15]) * cb.cardProb[15][j] * 0.5f;
    }

    // 626..657 (32 dims): Exact DP HandPlan decomposition before vs after move!
    HandPlan afterPlan = m.kind ? decomposeHand(left, level, o.maximum, o.highPair, o.highTriple) : basePlan;
    x[626] = afterPlan.minTurns * 0.1f;
    x[627] = afterPlan.nonBombTurns * 0.1f;
    x[628] = afterPlan.bombs * 0.25f;
    x[629] = afterPlan.strongBombs * 0.33f;
    x[630] = afterPlan.flushes * 0.5f;
    x[631] = afterPlan.flushDraws4 * 0.25f;
    x[632] = afterPlan.controlTurns * 0.167f;
    x[633] = afterPlan.losingTurns * 0.125f;
    x[634] = std::clamp(afterPlan.tempoSurplus * 0.167f, -2.f, 2.f);
    x[635] = afterPlan.lowSingles * 0.2f;
    x[636] = afterPlan.deadCards * 0.125f;
    x[637] = std::clamp(afterPlan.score * 0.1f, -1.f, 2.f);

    x[638] = std::clamp((basePlan.minTurns - afterPlan.minTurns) * 0.5f, -1.5f, 1.5f);
    x[639] = std::clamp((basePlan.nonBombTurns - afterPlan.nonBombTurns) * 0.5f, -1.5f, 1.5f);
    x[640] = std::clamp((afterPlan.bombs - basePlan.bombs) * 0.5f, -1.5f, 1.5f);
    x[641] = std::clamp((afterPlan.strongBombs - basePlan.strongBombs) * 0.5f, -1.5f, 1.5f);
    x[642] = std::clamp((afterPlan.controlTurns - basePlan.controlTurns) * 0.5f, -1.5f, 1.5f);
    x[643] = std::clamp((basePlan.losingTurns - afterPlan.losingTurns) * 0.5f, -1.5f, 1.5f);
    x[644] = std::clamp((afterPlan.tempoSurplus - basePlan.tempoSurplus) * 0.33f, -1.5f, 1.5f);
    x[645] = std::clamp((basePlan.score - afterPlan.score) * 0.33f, -1.5f, 1.5f);

    int wildSpent = h.wild - left.wild;
    x[646] = afterPlan.oneTurn;
    x[647] = afterPlan.twoTurn;
    x[648] = (afterPlan.tempoSurplus >= -1);
    x[649] = (afterPlan.tempoSurplus >= 0);
    x[650] = (m.kind > PASS && m.kind < BOMB && afterPlan.bombs < basePlan.bombs);
    x[651] = (m.kind > PASS && m.kind != FLUSH && afterPlan.flushes < basePlan.flushes);
    x[652] = (m.kind > PASS && m.kind != FLUSH && afterPlan.flushDraws4 < basePlan.flushDraws4);
    x[653] = (m.kind > PASS && m.kind < BOMB && wildSpent > 0);
    x[654] = (basePlan.controlTurns > 0 && afterPlan.controlTurns == 0);
    x[655] = ge;
    x[656] = (m.kind == FLUSH);
    x[657] = (m.kind == KINGS);

    // 658..671 (14 dims): Rich Ledger12 partner cooperation & posterior beatability
    int nextS = (s + 1) & 3, mateS = s ^ 2, prevS = (s + 3) & 3;
    int mk = m.kind;
    x[658] = std::min(4, int(led.partnerTakeover[nextS])) * 0.25f;
    x[659] = std::min(4, int(led.partnerTakeover[mateS])) * 0.25f;
    x[660] = std::min(4, int(led.partnerTakeover[prevS])) * 0.25f;
    if (mk >= SINGLE && mk <= PLATE) {
        x[661] = std::min(4, int(led.leadKindCnt[mateS][mk])) * 0.25f;
        x[662] = std::min(4, int(led.leadKindCnt[nextS][mk])) * 0.25f;
        x[663] = std::min(4, int(led.leadKindCnt[prevS][mk])) * 0.25f;
        x[664] = (led.passLateCeil[nextS][mk] > 0 && high >= led.passLateCeil[nextS][mk]);
        x[665] = (led.passLateCeil[prevS][mk] > 0 && high >= led.passLateCeil[prevS][mk]);
        x[666] = (led.passLateCeil[mateS][mk] > 0 && high >= led.passLateCeil[mateS][mk]);
        x[667] = (led.passMateCeil[mateS][mk] > 0 && high >= led.passMateCeil[mateS][mk]);
    }
    // Posterior opponent bomb threat & high-card threat against this move
    float oppBombProb = 1.f - (1.f - cb.threat[0][0]) * (1.f - cb.threat[2][0]);
    float oppStrongProb = 1.f - (1.f - cb.threat[0][1]) * (1.f - cb.threat[2][1]);
    x[668] = oppBombProb;
    x[669] = oppStrongProb;
    x[670] = led.shownWilds[mateS] * 0.5f;
    x[671] = (led.shownWilds[nextS] + led.shownWilds[prevS]) * 0.5f;
}

} // namespace v12
