// V11 CoreNet: 560-dim Explicit-Card + Ledger + Tactical + V10-Forecast
// Residual Belief-Bottleneck Network (226,318 params per member, 2-member ensemble).
// Trained via Large-Scale Paired Counterfactual Self-Play RL (R1 -> R2).
#pragma once
#include "net.hpp"

namespace v11 {
using namespace gd;

constexpr int C11_H1 = 224;
constexpr int C11_H2 = 128;
constexpr int C11_BEL = 36;  // regular[8], bomb[8], finish[8], strongBomb[8], initiative[4]
constexpr int C11_HV = 96;
constexpr int C11_END = 10;  // net6[0..5], first4[6..9]
constexpr int C11_OUTS = C11_BEL + C11_END; // 46 probabilities

struct CorePred {
    float prob[C11_OUTS]; // 0..7 reg, 8..15 bomb, 16..23 fin, 24..31 strongBomb, 32..35 init, 36..39 first, 40..45 net6
    float expectedNet() const {
        const float *p = prob + 40;
        return 3.f * (p[5] - p[0]) + 2.f * (p[4] - p[1]) + (p[3] - p[2]);
    }
    float expectedWin() const {
        const float *f = prob + 36;
        const float *p = prob + 40;
        float team = f[0] + f[2] - f[1] - f[3];
        float fromNet = (p[5] + p[4] + p[3]) - (p[2] + p[1] + p[0]);
        return 0.5f * (team + fromNet);
    }
    float utility(float bonus) const {
        return expectedNet() + bonus * expectedWin();
    }
};

struct CoreNet {
    float w1[N11_DIMS][C11_H1];
    float b1[C11_H1];
    float wr[C11_H1][C11_H1];
    float br[C11_H1];
    float w2[C11_H1][C11_H2];
    float b2[C11_H2];
    float wb[C11_H2][C11_BEL];
    float bb[C11_BEL];
    float wv[C11_H2 + C11_BEL][C11_HV];
    float bv[C11_HV];
    float we[C11_HV][C11_END];
    float be[C11_END];

    void forward(const V11Input &in, CorePred &out) const {
        alignas(32) float h1[C11_H1];
        alignas(32) float hr[C11_H1];
        alignas(32) float shared[C11_H2 + C11_BEL];
        alignas(32) float hv[C11_HV];
        alignas(32) float y[C11_END];

        ReturnModel::layer(in.x, w1, b1, h1, true);
        ReturnModel::layer(h1, wr, br, hr, true);
        for (int i = 0; i < C11_H1; ++i) hr[i] += h1[i];
        ReturnModel::layer(hr, w2, b2, shared, true);

        // Opponent belief bottleneck (36 probs)
        ReturnModel::layer(shared, wb, bb, out.prob, false);
        for (int off = 0; off < 32; off += 8) ten::normalize(out.prob + off, 8);
        ten::normalize(out.prob + 32, 4);

        // Concatenate shared[128] + belief[36] -> value head -> net6 + first4
        std::copy_n(out.prob, C11_BEL, shared + C11_H2);
        ReturnModel::layer(shared, wv, bv, hv, true);
        ReturnModel::layer(hv, we, be, y, false);
        ten::normalize(y, 6);
        ten::normalize(y + 6, 4);
        std::copy_n(y + 6, 4, out.prob + 36);
        std::copy_n(y, 6, out.prob + 40);
    }
};

constexpr int CORE_PARAMS =
    N11_DIMS * C11_H1 + C11_H1 +
    C11_H1 * C11_H1 + C11_H1 +
    C11_H1 * C11_H2 + C11_H2 +
    C11_H2 * C11_BEL + C11_BEL +
    (C11_H2 + C11_BEL) * C11_HV + C11_HV +
    C11_HV * C11_END + C11_END;
static_assert(sizeof(CoreNet) == CORE_PARAMS * sizeof(float));

struct CoreSettings {
    float anchor = 0.35f;        // Anchor weight on WideV10 margin
    float bonus = 2.0f;          // Head-finisher bonus in utility = E[net] + bonus * E[win]
    float disagreement = 0.14f;  // Ensemble disagreement penalty |d0 - d1|
    float minimum = 0.01f;       // Minimum margin to override V10 #1
};

// Score all widened candidates with 2-member CoreNet ensemble!
struct CoreChoices {
    WideChoices w;
    float fastLogits[512] = {};
    float fastBestLogit = 0.f;
    float fastStateVal = 0.f;
    float score[MAX_WIDE] = {};   // Relative margin (0 for base best or max)
    float util[MAX_WIDE] = {};    // Mean ensemble utility E[net] + bonus*E[win]
    float netEv[MAX_WIDE] = {};
    float winEv[MAX_WIDE] = {};
    float dis[MAX_WIDE] = {};
    int best = 0;

    void evaluate(const ten::Prior &prior, const ten::Trained *v10nets,
                  const ten::Settings &v10cfg, const FastNet &fast,
                  const CoreNet *nets, const CoreSettings &cfg,
                  const Public &p, const Hand &h, const student::Recent &recent,
                  const Ledger &led) {
        w.evaluate(prior, v10nets, v10cfg, p, h, recent, &led, &fast);
        best = w.best;
        if (w.n <= 1) {
            score[0] = 0.f; util[0] = 0.f; netEv[0] = 0.f; winEv[0] = 0.f; dis[0] = 0.f;
            return;
        }
        int fbIdx = fastEval(fast, p, h, led, w.moves, fastLogits, &fastStateVal);
        fastBestLogit = fastLogits[fbIdx];
        float bestV10M = w.v10Margin[w.best];
        ten::Outside o(p, h);

        float u0[MAX_WIDE], u1[MAX_WIDE];
        for (int k = 0; k < w.n; ++k) {
            V11Input inp;
            encodeV11(p, h, recent, led, o, w, k, fastLogits, fastBestLogit,
                      fastStateVal, bestV10M, inp);
            CorePred p0, p1;
            nets[0].forward(inp, p0);
            nets[1].forward(inp, p1);
            u0[k] = p0.utility(cfg.bonus);
            u1[k] = p1.utility(cfg.bonus);
            util[k] = 0.5f * (u0[k] + u1[k]);
            netEv[k] = 0.5f * (p0.expectedNet() + p1.expectedNet());
            winEv[k] = 0.5f * (p0.expectedWin() + p1.expectedWin());
            dis[k] = std::abs(u0[k] - u1[k]);
        }

        int ref = w.best;
        best = ref;
        score[ref] = 0.f;
        for (int k = 0; k < w.n; ++k) {
            if (k == ref) continue;
            float d0 = u0[k] - u0[ref];
            float d1 = u1[k] - u1[ref];
            score[k] = 0.5f * (d0 + d1) - cfg.disagreement * std::abs(d0 - d1)
                     + cfg.anchor * (w.v10Margin[k] - w.v10Margin[ref]) - cfg.minimum;
            if (score[k] > score[best]) best = k;
        }
    }
};

} // namespace v11
