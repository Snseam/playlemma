// Distill FastPolicy (ReLU) and Belief11 (ReLU) directly from CoreNet (V11-R1 / V11-R2) self-play!
#include "corenet.hpp"

using namespace v11;

namespace {
constexpr int MAX_TRAIN_MOVES = 28;
constexpr int BELIEF_ALTS = 16;

inline bool dResolved(const Public &p) {
    return p.finished == 3 || (p.finished == 2 && (p.order[0] ^ p.order[1]) == 2);
}
} // namespace

// Generate FastPolicy distillation data from CoreNet ensemble self-play!
extern "C" int generate_fast_from_core(
    const ten::Prior *prior, const ten::Trained *v10nets, const ten::Settings *v10cfg,
    const FastNet *fastIn, const CoreNet *coreNets, const CoreSettings *coreCfg,
    uint64_t seed, int deals, int maxRows,
    float *statesOut, float *actionsOut, float *scoresOut,
    int *countsOut, int *chosenOut, float *outcomesOut) {

    Random rng{seed};
    for (int i = 0; i < 8; ++i) rng.bits();
    int written = 0;

    for (int d = 0; d < deals && written < maxRows; ++d) {
        Table t;
        t.deal(rng, 2 + (d % 13));
        student::Recent recent;
        Ledger led;
        int gameStart = written;
        int seatOfRow[128];
        int gameRows = 0;
        bool explore = (rng.pick(10) < 3);

        while (!dResolved(t.pub)) {
            const Public &p = t.pub;
            const Hand &h = t.hands[p.seat];
            CoreChoices cc;
            cc.evaluate(*prior, v10nets, *v10cfg, *fastIn, coreNets, *coreCfg, p, h, recent, led);

            int playK = cc.best;
            if (explore && cc.w.n > 1 && rng.pick(8) == 0) {
                float sum = 0.f, mx = cc.score[cc.best];
                int picked = cc.best;
                for (int k = 0; k < cc.w.n; ++k) {
                    float prob = std::exp(std::max(-12.f, (cc.score[k] - mx) / 0.45f));
                    sum += prob;
                    if (rng.uniform() * sum < prob) picked = k;
                }
                playK = picked;
            }
            Move chosenMove = cc.w[playK];

            bool oneShot = false;
            for (int i = 0; i < cc.w.moves.count; ++i) {
                if (cc.w.moves.a[i].len == h.size) { oneShot = true; break; }
            }
            if (!oneShot && cc.w.n > 1 && gameRows < 64 && written < maxRows) {
                int r = written;
                FastContext ctx(p, h, led);
                std::copy_n(ctx.state, DS, statesOut + size_t(r) * DS);

                float *actBase = actionsOut + size_t(r) * MAX_TRAIN_MOVES * DA;
                float *scBase = scoresOut + size_t(r) * MAX_TRAIN_MOVES;
                std::fill_n(scBase, MAX_TRAIN_MOVES, -1e4f);

                bool usedIdx[512] = {};
                int mCount = 0;
                int bestPos = 0;
                float topSc = cc.score[cc.best];
                for (int k = 0; k < cc.w.n && mCount < MAX_TRAIN_MOVES; ++k) {
                    int midx = cc.w.id[k];
                    usedIdx[midx] = true;
                    ctx.encodeMove(cc.w.moves.a[midx], actBase + mCount * DA);
                    float rel = (k == cc.best) ? 0.f : std::min(-0.01f, cc.score[k] - topSc);
                    scBase[mCount] = rel;
                    if (k == cc.best) bestPos = mCount;
                    ++mCount;
                }
                int remIdx[512], remN = 0;
                for (int i = 0; i < cc.w.moves.count; ++i) {
                    if (!usedIdx[i]) remIdx[remN++] = i;
                }
                if (remN > 0 && mCount < MAX_TRAIN_MOVES) {
                    rng.shuffle(remIdx, remN);
                    int addN = std::min(remN, MAX_TRAIN_MOVES - mCount);
                    float worst = -1.5f;
                    for (int k = 0; k < mCount; ++k) worst = std::min(worst, scBase[k]);
                    for (int j = 0; j < addN; ++j) {
                        ctx.encodeMove(cc.w.moves.a[remIdx[j]], actBase + mCount * DA);
                        scBase[mCount] = worst - 2.5f;
                        ++mCount;
                    }
                }
                countsOut[r] = mCount;
                chosenOut[r] = bestPos;
                seatOfRow[gameRows++] = p.seat;
                ++written;
            }
            recent.record(p, chosenMove);
            led.record(p, chosenMove);
            t.play(chosenMove);
        }

        for (int j = 0; j < gameRows; ++j) {
            int seat = seatOfRow[j];
            int g = (t.pub.finished == 2 && (t.pub.order[0] ^ t.pub.order[1]) == 2)
                ? (((t.pub.order[0] ^ seat) & 1) ? -3 : 3)
                : t.pub.score(seat);
            outcomesOut[gameStart + j] = float(g + (g > 0 ? 1 : -1));
        }
    }
    return written;
}

extern "C" int generate_belief_from_core(
    const ten::Prior *prior, const ten::Trained *v10nets, const ten::Settings *v10cfg,
    const FastNet *fastIn, const CoreNet *coreNets, const CoreSettings *coreCfg,
    uint64_t seed, int deals, int maxGroups, float *out) {

    Random rng{seed};
    for (int i = 0; i < 8; ++i) rng.bits();
    int written = 0;

    for (int d = 0; d < deals && written < maxGroups; ++d) {
        Table t;
        t.deal(rng, 2 + (d % 13));
        Log history;
        student::Recent recent;
        Ledger led;
        int samples = 0;
        while (t.pub.finished < 2 && written < maxGroups) {
            const Public &p = t.pub;
            const Hand &h = t.hands[p.seat];
            CoreChoices cc;
            cc.evaluate(*prior, v10nets, *v10cfg, *fastIn, coreNets, *coreCfg, p, h, recent, led);
            Move m = cc.w[cc.best];

            if (samples < 10 && history.n >= 10 && rng.pick(6) == 0) {
                Deck pool(p, h);
                float *grp = out + size_t(written) * BELIEF_ALTS * 3 * BF;
                auto writeW = [&](int altIdx, const Table &world) {
                    float *base = grp + size_t(altIdx) * 3 * BF;
                    for (int j = 0; j < 3; ++j) {
                        int seat = (p.seat + j + 1) & 3;
                        beliefFeatures(history, led, p, world.hands[seat], seat, base + j * BF);
                    }
                };
                writeW(0, t);
                for (int a = 1; a < BELIEF_ALTS; ++a) writeW(a, pool.sample(p, h, rng));
                ++samples;
                ++written;
            }
            history.record(p, m);
            recent.record(p, m);
            led.record(p, m);
            t.play(m);
        }
    }
    return written;
}
