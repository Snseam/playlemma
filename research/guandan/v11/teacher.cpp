// Expert Iteration Teacher: runs V11-Search across diverse lobbies to generate
// simultaneous training sets for:
//   1) V11-Net (560-dim multi-candidate search utility + search choice + actual game net6/first4)
//   2) FastPolicy-v2 (ReLU factorized policy distilled directly from V11-Search!)
//   3) Belief11-v2 (ReLU MLP belief from V11-Search self-play games!)
#include "player_v2.cpp"

using namespace v11;

namespace {
constexpr int MAX_NET_CANDS = 10;
constexpr int MAX_FAST_MOVES = 28;
constexpr int BELIEF_ALTS = 16;

// Diverse opponent styles so V11-Net generalizes robustly against any external opponent!
Move styleOpponent(const ten::Prior &prior, const ten::Trained *v10nets,
                   const ten::Settings &v10cfg, const Public &p, const Hand &h,
                   const student::Recent &recent, const Ledger &led,
                   const FastNet &fast, int style) {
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
            // Aggressive bomb & lead pressure (similar to strong aggressive opponents)
            if (m.kind && p.target.kind && !mate) sc += 0.25f;
            if (m.kind >= BOMB && !mate && p.target.kind) sc += 0.30f;
            if (m.kind >= BOMB && !p.target.kind) sc -= 0.35f;
            if (m.kind == SINGLE && !p.target.kind) sc += 0.10f;
        } else if (style == 2) {
            // Conservative / partner-friendly / bomb-hoarding
            if (m.kind >= BOMB) sc -= 0.32f;
            if (!m.kind && mate) sc += 0.50f;
            if (m.kind && m.high(p.level) >= 14) sc -= 0.12f;
            if (m.kind) sc += 0.04f * m.len;
        }
        if (sc > bestSc) { bestSc = sc; bestK = k; }
    }
    return w[bestK];
}
} // namespace

// Run `deals` games with V11-Search (using v11nets if non-null, else V10 prior!)
// Collects:
//   netX:      [maxNetRows, MAX_NET_CANDS, N11_DIMS] float32 (or flat)
//   netUtil:   [maxNetRows, MAX_NET_CANDS] float32 (multi-world mean utility)
//   netEvalN:  [maxNetRows, MAX_NET_CANDS] int32   (worlds evaluated; 0 = padded/unevaluated)
//   netMeta:   [maxNetRows, 4] int32 (nCands, chosenIdx, actualNet, actualFirstRel)
//   fastS:     [maxFastRows, DS] float32
//   fastA:     [maxFastRows, MAX_FAST_MOVES, DA] float32
//   fastSc:    [maxFastRows, MAX_FAST_MOVES] float32
//   fastMeta:  [maxFastRows, 2] int32 (mCount, chosenIdx)
//   fastOut:   [maxFastRows] float32 (actual utility)
//   beliefX:   [maxBeliefGroups, BELIEF_ALTS, 3, BF] float32
//   outCounts: [3] int32 = {nNetRows, nFastRows, nBeliefGroups}
extern "C" int generate_expert_data(
    const ten::Prior *prior, const ten::Trained *v10nets, const ten::Settings *v10cfg,
    const FastNet *fast, const BeliefNet *belief, const V11Net *v11nets,
    const V11Config *cfg, uint64_t seed, int deals,
    int maxNetRows, float *netX, float *netUtil, int *netEvalN, int *netMeta,
    int maxFastRows, float *fastS, float *fastA, float *fastSc, int *fastMeta, float *fastOut,
    int maxBeliefGroups, float *beliefX, int *outCounts) {

    Random rng{seed};
    for (int i = 0; i < 8; ++i) rng.bits();
    int nNet = 0, nFast = 0, nBel = 0;

    for (int d = 0; d < deals; ++d) {
        Table t;
        t.deal(rng, 2 + (d % 13));
        Log history;
        student::Recent recent;
        Ledger led;

        // Lobby mode:
        // 0..4 (50%): V11-Search vs V11-Search (both teams!)
        // 5..6 (20%): V11-Search (team 0) vs WideV10 (team 1)
        // 7..8 (20%): V11-Search (team 0) vs Aggressive (team 1)
        // 9    (10%): V11-Search (team 0) vs Conservative (team 1)
        int mode = rng.pick(10);
        int searchTeam = rng.pick(2);
        bool bothSearch = (mode < 5);
        int oppStyle = (mode < 7) ? 0 : (mode < 9) ? 1 : 2;

        int netStart = nNet, fastStart = nFast;
        int netSeats[96], fastSeats[96];
        int gameNet = 0, gameFast = 0, gameBel = 0;

        while (!resolved2(t.pub)) {
            const Public &p = t.pub;
            const Hand &h = t.hands[p.seat];
            bool isSearchSeat = bothSearch || ((p.seat % 2) == searchTeam);

            // Sample Belief11 groups from game states!
            if (t.pub.finished < 2 && gameBel < 8 && history.n >= 10 && nBel < maxBeliefGroups && rng.pick(6) == 0) {
                Deck pool(p, h);
                float *grp = beliefX + size_t(nBel) * BELIEF_ALTS * 3 * BF;
                auto writeW = [&](int altIdx, const Table &world) {
                    float *base = grp + size_t(altIdx) * 3 * BF;
                    for (int j = 0; j < 3; ++j) {
                        int seat = (p.seat + j + 1) & 3;
                        beliefFeatures(history, led, p, world.hands[seat], seat, base + j * BF);
                    }
                };
                writeW(0, t);
                for (int a = 1; a < BELIEF_ALTS; ++a) writeW(a, pool.sample(p, h, rng));
                ++gameBel;
                ++nBel;
            }

            Move chosenMove;
            if (!isSearchSeat) {
                chosenMove = styleOpponent(*prior, v10nets, *v10cfg, p, h, recent, led, *fast, oppStyle);
            } else {
                // Run full V11-Search!
                V11Result res;
                // Force full search evaluation without skipping on sampled training turns
                V11Config tcfg = *cfg;
                tcfg.skipGap = 0.f;
                tcfg.flatSearch = 1;
                runV11(*prior, v10nets, *v10cfg, *fast, *belief, v11nets, tcfg,
                       p, h, history, recent, led, rng, res);
                chosenMove = res.chosen;

                // Record V11-Net + FastPolicy-v2 examples when >=2 candidates were actually searched!
                int evaluated = 0;
                for (int i = 0; i < res.numCands; ++i) {
                    if (res.evalCount[i] > 0) ++evaluated;
                }
                if (evaluated >= 2 && (gameNet < 48 || gameFast < 48)) {
                    WideChoices w;
                    w.evaluate(*prior, v10nets, *v10cfg, p, h, recent, &led, fast);
                    float fastLogits[512];
                    float fastStateVal = 0.f;
                    int fbIdx = fastEval(*fast, p, h, led, w.moves, fastLogits, &fastStateVal);
                    float fbLogit = fastLogits[fbIdx];
                    float bestV10M = w.v10Margin[w.best];
                    ten::Outside o(p, h);

                    // Match res.cands[i] back to WideChoices indices
                    int matchW[MAX_WIDE];
                    int validList[MAX_NET_CANDS], nv = 0;
                    int chosenSlot = -1;
                    for (int i = 0; i < res.numCands && nv < MAX_NET_CANDS; ++i) {
                        matchW[i] = -1;
                        if (res.evalCount[i] <= 0) continue;
                        for (int k = 0; k < w.n; ++k) {
                            Move wm = w[k];
                            wm.canonical();
                            if (wm.kind == res.cands[i].kind && wm.rank == res.cands[i].rank &&
                                wm.len == res.cands[i].len && wm.pair == res.cands[i].pair) {
                                matchW[i] = k;
                                break;
                            }
                        }
                        if (matchW[i] < 0) continue;
                        if (res.cands[i].kind == chosenMove.kind && res.cands[i].rank == chosenMove.rank &&
                            res.cands[i].len == chosenMove.len && res.cands[i].pair == chosenMove.pair) {
                            chosenSlot = nv;
                        }
                        validList[nv++] = i;
                    }

                    if (nv >= 2 && chosenSlot >= 0 && gameNet < 48 && nNet < maxNetRows) {
                        int r = nNet;
                        float *xBase = netX + size_t(r) * MAX_NET_CANDS * N11_DIMS;
                        float *uBase = netUtil + size_t(r) * MAX_NET_CANDS;
                        int *eBase = netEvalN + size_t(r) * MAX_NET_CANDS;
                        std::memset(xBase, 0, size_t(MAX_NET_CANDS) * N11_DIMS * sizeof(float));
                        std::memset(uBase, 0, MAX_NET_CANDS * sizeof(float));
                        std::memset(eBase, 0, MAX_NET_CANDS * sizeof(int));

                        for (int slot = 0; slot < nv; ++slot) {
                            int ci = validList[slot];
                            int wk = matchW[ci];
                            V11Input inp;
                            encodeV11(p, h, recent, led, o, w, wk, fastLogits, fbLogit,
                                      fastStateVal, bestV10M, inp);
                            std::copy_n(inp.x, N11_DIMS, xBase + size_t(slot) * N11_DIMS);
                            uBase[slot] = res.meanUtil[ci];
                            eBase[slot] = res.evalCount[ci];
                        }
                        int *meta = netMeta + size_t(r) * 4;
                        meta[0] = nv;
                        meta[1] = chosenSlot;
                        meta[2] = 0; // backfilled after game ends
                        meta[3] = 0;
                        netSeats[gameNet++] = p.seat;
                        ++nNet;
                    }

                    // Also emit FastPolicy-v2 search-distilled example!
                    if (nv >= 2 && chosenSlot >= 0 && gameFast < 48 && nFast < maxFastRows) {
                        int r = nFast;
                        FastContext fctx(p, h, led);
                        std::copy_n(fctx.state, DS, fastS + size_t(r) * DS);
                        float *actBase = fastA + size_t(r) * MAX_FAST_MOVES * DA;
                        float *scBase = fastSc + size_t(r) * MAX_FAST_MOVES;
                        std::fill_n(scBase, MAX_FAST_MOVES, -1e4f);

                        bool usedIdx[512] = {};
                        int mCount = 0;
                        float topU = -1e9f;
                        for (int slot = 0; slot < nv; ++slot) {
                            topU = std::max(topU, res.meanUtil[validList[slot]]);
                        }
                        // Put all search-evaluated candidates first with search-based soft scores!
                        for (int slot = 0; slot < nv && mCount < MAX_FAST_MOVES; ++slot) {
                            int ci = validList[slot];
                            int midx = w.id[matchW[ci]];
                            usedIdx[midx] = true;
                            fctx.encodeMove(w.moves.a[midx], actBase + mCount * DA);
                            // Combine search utility diff + small bonus for chosen move
                            float rel = (res.meanUtil[ci] - topU) + (slot == chosenSlot ? 0.15f : 0.f);
                            scBase[mCount] = rel;
                            ++mCount;
                        }
                        // Add remaining non-searched widened candidates as soft negatives
                        float worstU = -1.5f;
                        for (int j = 0; j < mCount; ++j) worstU = std::min(worstU, scBase[j]);
                        for (int k = 0; k < w.n && mCount < MAX_FAST_MOVES; ++k) {
                            int midx = w.id[k];
                            if (usedIdx[midx]) continue;
                            usedIdx[midx] = true;
                            fctx.encodeMove(w.moves.a[midx], actBase + mCount * DA);
                            scBase[mCount] = worstU - 1.2f + 0.3f * (w.v10Margin[k] - bestV10M);
                            ++mCount;
                        }
                        // Add random negative legal moves so FastPolicy suppresses all weak moves
                        int remIdx[512], remN = 0;
                        for (int i = 0; i < w.moves.count; ++i) {
                            if (!usedIdx[i]) remIdx[remN++] = i;
                        }
                        if (remN > 0 && mCount < MAX_FAST_MOVES) {
                            rng.shuffle(remIdx, remN);
                            int addN = std::min(remN, MAX_FAST_MOVES - mCount);
                            for (int j = 0; j < addN; ++j) {
                                fctx.encodeMove(w.moves.a[remIdx[j]], actBase + mCount * DA);
                                scBase[mCount] = worstU - 3.0f;
                                ++mCount;
                            }
                        }
                        fastMeta[size_t(r) * 2] = mCount;
                        fastMeta[size_t(r) * 2 + 1] = chosenSlot;
                        fastSeats[gameFast++] = p.seat;
                        ++nFast;
                    }
                }
            }

            history.record(p, chosenMove);
            recent.record(p, chosenMove);
            led.record(p, chosenMove);
            t.play(chosenMove);
        }

        // Backfill exact game outcome for all recorded rows in this deal!
        int firstSeat = t.pub.order[0];
        for (int j = 0; j < gameNet; ++j) {
            int seat = netSeats[j];
            int g = (t.pub.finished == 2 && (t.pub.order[0] ^ t.pub.order[1]) == 2)
                ? (((firstSeat ^ seat) & 1) ? -3 : 3)
                : t.pub.score(seat);
            int *meta = netMeta + size_t(netStart + j) * 4;
            meta[2] = g;
            meta[3] = (firstSeat + 4 - seat) & 3;
        }
        for (int j = 0; j < gameFast; ++j) {
            int seat = fastSeats[j];
            int g = (t.pub.finished == 2 && (t.pub.order[0] ^ t.pub.order[1]) == 2)
                ? (((firstSeat ^ seat) & 1) ? -3 : 3)
                : t.pub.score(seat);
            fastOut[fastStart + j] = float(g + (g > 0 ? 1 : -1));
        }
    }

    outCounts[0] = nNet;
    outCounts[1] = nFast;
    outCounts[2] = nBel;
    return 0;
}
