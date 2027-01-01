// Data generator for FastPolicy-v1 (distilled from WideV10) and Belief11-v1 (1 true + 15 uniform).
// Also exports wide_v10_choose and fast_choose for standalone evaluation and verification.
#include "wide_v10.hpp"

using namespace v11;

namespace {
constexpr int MAX_TRAIN_MOVES = 28;
constexpr int BELIEF_ALTS = 16;

bool resolved(const Public &p) {
    return p.finished == 3 || (p.finished == 2 && (p.order[0] ^ p.order[1]) == 2);
}
} // namespace

extern "C" int fast_params() { return FAST_PARAMS; }
extern "C" int belief_params() { return BELIEF_PARAMS; }

// Standalone WideV10 (+ exact endgame solver + guaranteed 2-hand exit) inference for testing!
extern "C" int wide_v10_choose(const ten::Prior *prior, const ten::Trained *v10nets,
                               const ten::Settings *cfg, int level, int start,
                               const Move *past, int length, const byte *hand, int count,
                               int seat, int useEndgame, Move *out) {
    if (level < 2 || level > 14 || start < 0 || start >= 4 || length < 0 || length >= 440 ||
        count <= 0 || count > 27 || seat < 0 || seat >= 4) return -1;
    Public p;
    p.level = byte(level);
    p.seat = byte(start);
    student::Recent recent;
    for (int i = 0; i < length; ++i) {
        if (p.seat >= 4 || past[i].kind > KINGS || past[i].len > 10) return -2;
        recent.record(p, past[i]);
        p.play(past[i]);
    }
    if (p.seat != seat || p.counts[seat] != count) return -3;
    Hand h;
    for (int i = 0; i < count; ++i) h.add(hand[i], level);

    List allMoves;
    Generator11(h, level, p.target).fill(allMoves);
    if (allMoves.count == 1) {
        *out = allMoves.a[0];
        out->canonical();
        return 0;
    }
    for (int i = 0; i < allMoves.count; ++i) {
        if (allMoves.a[i].len == h.size) {
            *out = allMoves.a[i];
            out->canonical();
            return 0;
        }
    }
    if (useEndgame) {
        if (p.finished == 2 && (p.order[0] ^ p.order[1]) != 2) {
            EndgameSolver solver;
            bool winMask[512] = {};
            if (solver.solve(p, h, allMoves, winMask, 26, 60000)) {
                int firstWin = -1, nWins = 0;
                for (int i = 0; i < allMoves.count; ++i) {
                    if (winMask[i]) { if (firstWin < 0) firstWin = i; ++nWins; }
                }
                if (nWins == 1) {
                    *out = allMoves.a[firstWin];
                    out->canonical();
                    return 0;
                }
                if (nWins > 1 && nWins < allMoves.count) {
                    // Pick highest WideV10 move among winning moves, or first winning move
                    WideChoices w;
                    w.evaluate(*prior, v10nets, *cfg, p, h, recent);
                    int pick = -1;
                    float bestScore = -1e30f;
                    for (int k = 0; k < w.n; ++k) {
                        if (winMask[w.id[k]] && w.v10Margin[k] > bestScore) {
                            bestScore = w.v10Margin[k];
                            pick = w.id[k];
                        }
                    }
                    *out = allMoves.a[pick >= 0 ? pick : firstWin];
                    out->canonical();
                    return 0;
                }
            }
        } else if (p.finished < 2 && h.size <= 12) {
            for (int i = 0; i < allMoves.count; ++i) {
                if (isGuaranteedExit(p, h, allMoves.a[i])) {
                    *out = allMoves.a[i];
                    out->canonical();
                    return 0;
                }
            }
        }
    }

    WideChoices w;
    w.evaluate(*prior, v10nets, *cfg, p, h, recent);
    *out = w[w.best];
    out->canonical();
    return 0;
}

// Standalone FastPolicy inference for benchmarking FastPolicy quality and speed!
extern "C" int fast_choose(const FastNet *net, int level, int start,
                           const Move *past, int length, const byte *hand, int count,
                           int seat, Move *out) {
    if (level < 2 || level > 14 || start < 0 || start >= 4 || length < 0 || length >= 440 ||
        count <= 0 || count > 27 || seat < 0 || seat >= 4) return -1;
    Public p;
    p.level = byte(level);
    p.seat = byte(start);
    Ledger led;
    for (int i = 0; i < length; ++i) {
        if (p.seat >= 4 || past[i].kind > KINGS || past[i].len > 10) return -2;
        led.record(p, past[i]);
        p.play(past[i]);
    }
    if (p.seat != seat || p.counts[seat] != count) return -3;
    Hand h;
    for (int i = 0; i < count; ++i) h.add(hand[i], level);
    List moves;
    Generator11(h, level, p.target).fill(moves);
    int idx = fastEval(*net, p, h, led, moves, nullptr, nullptr);
    *out = moves.a[idx];
    out->canonical();
    return 0;
}

// Test C++ EndgameSolver directly against Python endgame.solve()
extern "C" int test_endgame_solve(int level, int start, const Move *past, int length,
                                  const byte *hand, int count, int seat,
                                  Move *movesOut, byte *winOut, int *numMoves, int *nodesOut) {
    Public p;
    p.level = byte(level);
    p.seat = byte(start);
    for (int i = 0; i < length; ++i) p.play(past[i]);
    if (p.seat != seat || p.counts[seat] != count) return -1;
    Hand h;
    for (int i = 0; i < count; ++i) h.add(hand[i], level);
    List moves;
    Generator11(h, level, p.target).fill(moves);
    EndgameSolver solver;
    bool winMask[512] = {};
    if (!solver.solve(p, h, moves, winMask, 26, 60000)) return 0;
    *numMoves = moves.count;
    *nodesOut = solver.nodes;
    for (int i = 0; i < moves.count; ++i) {
        movesOut[i] = moves.a[i];
        movesOut[i].canonical();
        winOut[i] = winMask[i] ? 1 : 0;
    }
    return 1;
}

// Generate FastPolicy distillation dataset from WideV10 (+ slight temperature exploration) games!
// For each sampled decision:
//   states[row, DS]
//   actions[row, MAX_TRAIN_MOVES, DA]
//   scores[row, MAX_TRAIN_MOVES]  (teacher score; -1e4 for padding; negative offset for non-wide negatives)
//   counts[row]                   (number of valid moves in 2..MAX_TRAIN_MOVES)
//   chosen[row]                   (index of teacher best move in 0..counts[row]-1)
//   outcomes[row]                 (actual team utility net + sign(net))
extern "C" int generate_fast_data(const ten::Prior *prior, const ten::Trained *v10nets,
                                  const ten::Settings *cfg, uint64_t seed, int deals,
                                  int maxRows, float *statesOut, float *actionsOut,
                                  float *scoresOut, int *countsOut, int *chosenOut,
                                  float *outcomesOut) {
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
        // 30% of deals use mild exploratory choices so FastPolicy sees wider states!
        bool explore = (rng.pick(10) < 3);

        while (!resolved(t.pub)) {
            const Public &p = t.pub;
            const Hand &h = t.hands[p.seat];
            WideChoices w;
            w.evaluate(*prior, v10nets, *cfg, p, h, recent);

            // Pick actual move played in the rollout
            int playK = w.best;
            if (explore && w.n > 1 && rng.pick(8) == 0) {
                // Softmax pick among top candidates
                float tmp = 0.5f;
                float sum = 0.f;
                int picked = w.best;
                float mx = w.v10Margin[w.best];
                for (int k = 0; k < w.n; ++k) {
                    float prob = std::exp((w.v10Margin[k] - mx) / tmp);
                    sum += prob;
                    if (rng.uniform() * sum < prob) picked = k;
                }
                playK = picked;
            }
            Move chosenMove = w[playK];

            // Record training example if multi-move and not 1-hand exit
            bool oneShot = false;
            for (int i = 0; i < w.moves.count; ++i) {
                if (w.moves.a[i].len == h.size) { oneShot = true; break; }
            }
            if (!oneShot && w.n > 1 && gameRows < 64 && written < maxRows) {
                int r = written;
                FastContext ctx(p, h, led);
                std::copy_n(ctx.state, DS, statesOut + size_t(r) * DS);

                float *actBase = actionsOut + size_t(r) * MAX_TRAIN_MOVES * DA;
                float *scBase = scoresOut + size_t(r) * MAX_TRAIN_MOVES;
                std::fill_n(scBase, MAX_TRAIN_MOVES, -1e4f);

                bool usedIdx[512] = {};
                int mCount = 0;
                int bestPos = 0;
                float topMargin = w.v10Margin[w.best];

                // Put all widened V10-scored candidates first
                for (int k = 0; k < w.n && mCount < MAX_TRAIN_MOVES; ++k) {
                    int midx = w.id[k];
                    usedIdx[midx] = true;
                    ctx.encodeMove(w.moves.a[midx], actBase + mCount * DA);
                    // Teacher score normalized relative to best (0 for best, <=0 for others)
                    // Use blend of v10Margin and v10Value difference so all candidates have rich relative ordering!
                    float rel = (k == w.best) ? 0.f : std::min(-0.01f, w.v10Margin[k] - topMargin);
                    scBase[mCount] = rel;
                    if (k == w.best) bestPos = mCount;
                    ++mCount;
                }

                // Add up to 12 negative moves from the rest of Generator11 (hard + random negatives!)
                int remIdx[512], remN = 0;
                for (int i = 0; i < w.moves.count; ++i) {
                    if (!usedIdx[i]) remIdx[remN++] = i;
                }
                if (remN > 0 && mCount < MAX_TRAIN_MOVES) {
                    rng.shuffle(remIdx, remN);
                    int addN = std::min(remN, MAX_TRAIN_MOVES - mCount);
                    float worstScored = -1.5f;
                    for (int k = 0; k < mCount; ++k) worstScored = std::min(worstScored, scBase[k]);
                    for (int j = 0; j < addN; ++j) {
                        int midx = remIdx[j];
                        ctx.encodeMove(w.moves.a[midx], actBase + mCount * DA);
                        scBase[mCount] = worstScored - 2.5f;
                        ++mCount;
                    }
                }

                countsOut[r] = mCount;
                chosenOut[r] = bestPos;
                seatOfRow[gameRows] = p.seat;
                ++gameRows;
                ++written;
            }

            recent.record(p, chosenMove);
            led.record(p, chosenMove);
            t.play(chosenMove);
        }

        // Backfill actual game outcome for state value head!
        for (int j = 0; j < gameRows; ++j) {
            int g = t.pub.score(seatOfRow[j]);
            outcomesOut[gameStart + j] = float(g + (g > 0 ? 1 : -1));
        }
    }
    return written;
}

// Generate Belief11 dataset from WideV10 self-play games!
// Each sample has BELIEF_ALTS (16) worlds (world 0 = true, worlds 1..15 = uniform shuffles),
// and each world has 3 seats * BF (72) features.
// Output shape: [written, BELIEF_ALTS, 3, BF]
extern "C" int generate_belief_data(const ten::Prior *prior, const ten::Trained *v10nets,
                                    const ten::Settings *cfg, uint64_t seed, int deals,
                                    int maxGroups, float *out) {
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
            WideChoices w;
            w.evaluate(*prior, v10nets, *cfg, p, h, recent);
            Move m = w[w.best];

            if (samples < 10 && history.n >= 10 && rng.pick(6) == 0) {
                Deck pool(p, h);
                float *grp = out + size_t(written) * BELIEF_ALTS * 3 * BF;
                auto writeWorld = [&](int altIdx, const Table &world) {
                    float *base = grp + size_t(altIdx) * 3 * BF;
                    for (int j = 0; j < 3; ++j) {
                        int seat = (p.seat + j + 1) & 3;
                        beliefFeatures(history, led, p, world.hands[seat], seat, base + j * BF);
                    }
                };
                writeWorld(0, t); // True allocation at index 0
                for (int a = 1; a < BELIEF_ALTS; ++a) {
                    writeWorld(a, pool.sample(p, h, rng));
                }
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
