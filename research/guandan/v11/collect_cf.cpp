// Large-scale Paired Counterfactual Self-Play Collector for V11 CoreNet (Round 1 & Round 2).
// - Uses full widened Generator11 candidates at every root (zero V8 blindness).
// - Includes targeted bomb-vs-pass counterfactual pairing.
// - Collects exact 560-dim V11Input + 7 ground-truth labels per action (regular8, bomb8,
//   finish8, strongBomb8, initiative4, first4, net6).
#include "corenet.hpp"

using namespace v11;

namespace {

inline bool cfResolved(const Public &p) {
    return p.finished == 3 || (p.finished == 2 && (p.order[0] ^ p.order[1]) == 2);
}

inline int cfInitiative(const Public &p, int prevFinished) {
    if (p.finished != prevFinished) return p.order[prevFinished];
    return !p.target.kind ? p.seat : 4;
}

struct CFLabel {
    int regular = 0;     // 0..7
    int bomb = 0;        // 0..7
    int finish = 0;      // 0..7
    int strongBomb = 0;  // 0..7 (5+ bomb, flush, or 4 kings beating ref)
    int control = 4;     // 0..3
    int first = 0;       // 0..3
    int net = 0;         // -3..-1, +1..+3
};

inline void computeFacts(CFLabel &z, const Table &t, const Move &m) {
    const Public &p = t.pub;
    const Move &ref = m.kind ? m : p.target;
    for (int j = 0; j < 3; ++j) {
        int other = (p.seat + j + 1) & 3;
        if (!p.counts[other]) continue;
        List actions;
        Generator11(t.hands[other], p.level, ref).fill(actions);
        for (int a = 1; a < actions.count; ++a) {
            const Move &reply = actions.a[a];
            if (reply.kind >= BOMB) {
                z.bomb |= (1 << j);
                if (reply.kind == KINGS || reply.kind == FLUSH || reply.len >= 5) {
                    z.strongBomb |= (1 << j);
                }
            } else {
                z.regular |= (1 << j);
            }
            if (reply.len == p.counts[other]) z.finish |= (1 << j);
        }
    }
}

inline void finishLabel(CFLabel &z, const Public &p, int seat) {
    if (p.finished == 2 && (p.order[0] ^ p.order[1]) == 2) {
        z.net = ((p.order[0] ^ seat) & 1) ? -3 : 3;
    } else {
        z.net = p.score(seat);
    }
    z.first = (p.order[0] + 4 - seat) & 3;
}

// Fast continuation move selection during counterfactual branch rollouts:
// style 0: strong base policy (standard V10 in R1, or CoreNet-R1 in R2)
// style 1: aggressive bomb / lead pressure
// style 2: conservative / partner-friendly
// style 3: FastPolicy (ReLU, ultra-fast diverse style!)
struct CFLobby {
    int styles[4] = {};
    int mode = 0;
    CFLobby(Random &rng) {
        mode = rng.pick(10);
        int a = rng.pick(4);
        if (mode < 5) {
            // 50% pure strong self-play
        } else if (mode < 7) {
            // 20% strong vs aggressive
            styles[a] = styles[a ^ 2] = 1;
        } else if (mode < 8) {
            // 10% strong vs conservative
            styles[a] = styles[a ^ 2] = 2;
        } else if (mode == 8) {
            // 10% strong vs FastPolicy
            styles[a] = styles[a ^ 2] = 3;
        } else {
            // 10% mixed 4-style table
            styles[a] = 1;
            styles[a ^ 2] = 2;
            styles[(a + 1) & 3] = 3;
        }
    }
};

// Fast continuation decision (uses compact V10 in R1, or CoreNet in R2)
inline Move continuationMove(const ten::Prior &prior, const ten::Trained *v10nets,
                             const ten::Settings &v10cfg, const FastNet &fast,
                             const CoreNet *coreNets, const CoreSettings &coreCfg,
                             const Public &p, const Hand &h, const student::Recent &recent,
                             const Ledger &led, int style) {
    if (style == 3) {
        return fastDecide(fast, p, h, led);
    }
    if (coreNets != nullptr) {
        // Round 2 continuation: use fast-capped CoreNet (standard V9/V10 width + PASS/bomb)
        CoreChoices cc;
        cc.evaluate(prior, v10nets, v10cfg, fast, coreNets, coreCfg, p, h, recent, led);
        if (cc.w.n <= 1 || style == 0) return cc.w[cc.best];
        int bestK = cc.best;
        float bestSc = -1e9f;
        bool mate = (p.leader == (p.seat ^ 2));
        for (int k = 0; k < cc.w.n; ++k) {
            const Move &m = cc.w[k];
            float sc = cc.score[k];
            if (style == 1) {
                if (m.kind && p.target.kind && !mate) sc += 0.25f;
                if (m.kind >= BOMB && !mate && p.target.kind) sc += 0.28f;
                if (m.kind >= BOMB && !p.target.kind) sc -= 0.35f;
            } else if (style == 2) {
                if (m.kind >= BOMB) sc -= 0.35f;
                if (!m.kind && mate) sc += 0.50f;
                if (m.kind && m.high(p.level) >= 14) sc -= 0.12f;
            }
            if (sc > bestSc) { bestSc = sc; bestK = k; }
        }
        return cc.w[bestK];
    }

    // Round 1 continuation: IDENTICAL WideV10 policy as main branch (zero policy mismatch!)
    WideChoices w;
    w.evaluate(prior, v10nets, v10cfg, p, h, recent, &led, &fast);
    if (w.n <= 1 || style == 0) return w[w.best];
    int bestK = w.best;
    float bestSc = -1e9f;
    bool mate = (p.leader == (p.seat ^ 2));
    for (int k = 0; k < w.n; ++k) {
        const Move &m = w[k];
        float sc = w.v10Margin[k];
        if (style == 1) {
            if (m.kind && p.target.kind && !mate) sc += 0.25f;
            if (m.kind >= BOMB && !mate && p.target.kind) sc += 0.28f;
            if (m.kind >= BOMB && !p.target.kind) sc -= 0.35f;
        } else if (style == 2) {
            if (m.kind >= BOMB) sc -= 0.35f;
            if (!m.kind && mate) sc += 0.50f;
            if (m.kind && m.high(p.level) >= 14) sc -= 0.12f;
        }
        if (sc > bestSc) { bestSc = sc; bestK = k; }
    }
    return w[bestK];
}

inline void runBranch(CFLabel &label, Table t, student::Recent past, Ledger led,
                      Move firstMove, const CFLobby &lobby,
                      const ten::Prior &prior, const ten::Trained *v10nets,
                      const ten::Settings &v10cfg, const FastNet &fast,
                      const CoreNet *coreNets, const CoreSettings &coreCfg) {
    int root = t.pub.seat;
    Move m = firstMove;
    while (true) {
        int prevFin = t.pub.finished;
        past.record(t.pub, m);
        led.record(t.pub, m);
        t.play(m);
        int held = cfInitiative(t.pub, prevFin);
        if (label.control == 4 && held != 4) label.control = (held + 4 - root) & 3;
        if (cfResolved(t.pub)) break;
        const Public &p = t.pub;
        m = continuationMove(prior, v10nets, v10cfg, fast, coreNets, coreCfg,
                             p, t.hands[p.seat], past, led, lobby.styles[p.seat]);
    }
    finishLabel(label, t.pub, root);
}

// Pick counterfactual alternative candidate with targeted bomb/pass contrast!
inline int pickAlternative(const WideChoices &w, const float *scores, int n,
                           int chosen, const Public &p, Random &rng) {
    // 22% of the time when following: specifically contrast bomb vs pass or play vs pass!
    if (p.target.kind && rng.pick(9) < 2) {
        const Move &cm = w[chosen];
        int passIdx = -1, bombIdx = -1;
        for (int k = 0; k < n; ++k) {
            if (k == chosen) continue;
            if (w[k].kind == PASS) passIdx = k;
            if (w[k].kind >= BOMB && (bombIdx < 0 || scores[k] > scores[bombIdx])) bombIdx = k;
        }
        if (cm.kind >= BOMB && passIdx >= 0) return passIdx;
        if (cm.kind == PASS && bombIdx >= 0) return bombIdx;
        if (cm.kind > PASS && cm.kind < BOMB && passIdx >= 0 && rng.pick(2) == 0) return passIdx;
    }
    float temp = rng.pick(2) ? 0.50f : 1.60f;
    float mx = scores[chosen];
    for (int k = 0; k < n; ++k) mx = std::max(mx, scores[k]);
    float mass = 0.f;
    int pick = (chosen == 0 ? 1 : 0);
    for (int k = 0; k < n; ++k) {
        if (k == chosen) continue;
        float wt = 0.015f + std::exp(std::max(-12.f, (scores[k] - mx) / temp));
        mass += wt;
        if (rng.uniform() * mass < wt) pick = k;
    }
    return pick;
}

} // namespace

extern "C" int core_params() { return CORE_PARAMS; }

// Generate paired counterfactuals!
// xOut:   [maxPairs, 2, N11_DIMS] float32
// yOut:   [maxPairs, 2, 7] int32 (regular, bomb, finish, strongBomb, control, first, net)
// meta:   [maxPairs, 2] float32 (baseScore[0], baseScore[1])
// stats:  [4] int32 (pairs, netFlips, winFlips, controlFlips)
extern "C" int collect_cf(const ten::Prior *prior, const ten::Trained *v10nets,
                          const ten::Settings *v10cfg, const FastNet *fast,
                          const CoreNet *coreNets, const CoreSettings *coreCfg,
                          uint64_t seed, int deals, int maxPairsPerDeal, int maxPairs,
                          float *xOut, int *yOut, float *baseOut, int *statsOut) {
    Random rng{seed};
    for (int i = 0; i < 8; ++i) rng.bits();
    int written = 0;
    int netFlips = 0, winFlips = 0, ctrlFlips = 0;

    for (int d = 0; d < deals && written < maxPairs; ++d) {
        CFLobby lobby(rng);
        Table t;
        t.deal(rng, 2 + (d % 13));
        student::Recent recent;
        Ledger led;

        int dealStart = written;
        int pendingCtrl = dealStart;
        int seats[96];
        CFLabel mainLbl[96];
        CFLabel altLbl[96];
        int dealRows = 0;

        while (!cfResolved(t.pub)) {
            const Public &p = t.pub;
            const Hand &h = t.hands[p.seat];
            int style = lobby.styles[p.seat];
            Move chosenMove;

            if (style == 3) {
                chosenMove = fastDecide(*fast, p, h, led);
            } else {
                // Full widened evaluation at root!
                CoreChoices cc;
                float rootScores[MAX_WIDE];
                int nCands = 0, bestK = 0;
                if (coreNets != nullptr) {
                    cc.evaluate(*prior, v10nets, *v10cfg, *fast, coreNets, *coreCfg, p, h, recent, led);
                    nCands = cc.w.n;
                    for (int k = 0; k < nCands; ++k) rootScores[k] = cc.score[k];
                    bestK = cc.best;
                } else {
                    cc.w.evaluate(*prior, v10nets, *v10cfg, p, h, recent, &led, fast);
                    nCands = cc.w.n;
                    for (int k = 0; k < nCands; ++k) rootScores[k] = cc.w.v10Margin[k];
                    bestK = cc.w.best;
                }

                int selK = bestK;
                if (nCands > 1 && style > 0) {
                    float bestSc = -1e9f;
                    bool mate = (p.leader == (p.seat ^ 2));
                    for (int k = 0; k < nCands; ++k) {
                        const Move &m = cc.w[k];
                        float sc = rootScores[k];
                        if (style == 1) {
                            if (m.kind && p.target.kind && !mate) sc += 0.25f;
                            if (m.kind >= BOMB && !mate && p.target.kind) sc += 0.28f;
                            if (m.kind >= BOMB && !p.target.kind) sc -= 0.35f;
                        } else if (style == 2) {
                            if (m.kind >= BOMB) sc -= 0.35f;
                            if (!m.kind && mate) sc += 0.50f;
                            if (m.kind && m.high(p.level) >= 14) sc -= 0.12f;
                        }
                        if (sc > bestSc) { bestSc = sc; selK = k; }
                    }
                }
                chosenMove = cc.w[selK];

                // Record paired counterfactual if multi-candidate!
                if (nCands > 1 && dealRows < maxPairsPerDeal && written < maxPairs) {
                    int altK = pickAlternative(cc.w, rootScores, nCands, selK, p, rng);
                    // Precompute FastPolicy logits if not already done in cc.evaluate
                    if (coreNets == nullptr) {
                        int fb = fastEval(*fast, p, h, led, cc.w.moves, cc.fastLogits, &cc.fastStateVal);
                        cc.fastBestLogit = cc.fastLogits[fb];
                    }
                    ten::Outside o(p, h);
                    float bestV10M = cc.w.v10Margin[cc.w.best];
                    V11Input in0, in1;
                    encodeV11(p, h, recent, led, o, cc.w, selK, cc.fastLogits,
                              cc.fastBestLogit, cc.fastStateVal, bestV10M, in0);
                    encodeV11(p, h, recent, led, o, cc.w, altK, cc.fastLogits,
                              cc.fastBestLogit, cc.fastStateVal, bestV10M, in1);

                    size_t row = size_t(written);
                    std::copy_n(in0.x, N11_DIMS, xOut + (2 * row) * N11_DIMS);
                    std::copy_n(in1.x, N11_DIMS, xOut + (2 * row + 1) * N11_DIMS);
                    baseOut[2 * row] = rootScores[selK];
                    baseOut[2 * row + 1] = rootScores[altK];

                    mainLbl[dealRows] = {};
                    altLbl[dealRows] = {};
                    computeFacts(mainLbl[dealRows], t, cc.w[selK]);
                    computeFacts(altLbl[dealRows], t, cc.w[altK]);
                    runBranch(altLbl[dealRows], t, recent, led, cc.w[altK], lobby,
                              *prior, v10nets, *v10cfg, *fast, coreNets, *coreCfg);
                    seats[dealRows] = p.seat;
                    ++dealRows;
                    ++written;
                }
            }

            int prevFin = p.finished;
            recent.record(p, chosenMove);
            led.record(p, chosenMove);
            t.play(chosenMove);
            int held = cfInitiative(t.pub, prevFin);
            if (held != 4) {
                for (; pendingCtrl < written; ++pendingCtrl) {
                    int li = pendingCtrl - dealStart;
                    mainLbl[li].control = (held + 4 - seats[li]) & 3;
                }
            }
        }

        // Backfill main branch outcome and write all labels!
        for (int j = 0; j < dealRows; ++j) {
            finishLabel(mainLbl[j], t.pub, seats[j]);
            if (mainLbl[j].control == 4) mainLbl[j].control = 0;
            if (altLbl[j].control == 4) altLbl[j].control = 0;
            if (mainLbl[j].net != altLbl[j].net) ++netFlips;
            if (mainLbl[j].net * altLbl[j].net < 0) ++winFlips;
            if (mainLbl[j].control != altLbl[j].control) ++ctrlFlips;

            size_t row = size_t(dealStart + j);
            auto writeY = [&](size_t idx, const CFLabel &z) {
                int *y = yOut + idx * 7;
                y[0] = z.regular;
                y[1] = z.bomb;
                y[2] = z.finish;
                y[3] = z.strongBomb;
                y[4] = z.control;
                y[5] = z.first;
                y[6] = z.net;
            };
            writeY(2 * row, mainLbl[j]);
            writeY(2 * row + 1, altLbl[j]);
        }
    }

    if (statsOut) {
        statsOut[0] = written;
        statsOut[1] = netFlips;
        statsOut[2] = winFlips;
        statsOut[3] = ctrlFlips;
    }
    return written;
}
