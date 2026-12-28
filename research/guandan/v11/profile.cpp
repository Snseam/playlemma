// Micro-profiler for V11 search components: WideChoices, Belief MCMC acceptance & time, FastPolicy rollout time.
#include "search.cpp"
#include <chrono>

using namespace v11;
using Clock = std::chrono::high_resolution_clock;

extern "C" void profile_search(const ten::Prior *prior, const ten::Trained *v10nets,
                               const ten::Settings *v10cfg, const FastNet *fast,
                               const BeliefNet *belief, int deals, float beta) {
    Random rng{424242ULL};
    double tWide = 0, tMcmc = 0, tRoll = 0, tFastRoll = 0, tV8Roll = 0;
    long long mcmcProposed = 0, mcmcAccepted = 0, nDecisions = 0, nRollouts = 0;
    double meanDiffMag = 0;

    for (int d = 0; d < deals; ++d) {
        Table t;
        t.deal(rng, 2 + d % 13);
        Log history;
        student::Recent recent;
        Ledger led;
        while (t.pub.finished < 2) {
            const Public &p = t.pub;
            const Hand &h = t.hands[p.seat];

            auto a0 = Clock::now();
            WideChoices w;
            w.evaluate(*prior, v10nets, *v10cfg, p, h, recent, &led, fast);
            auto a1 = Clock::now();
            tWide += std::chrono::duration<double, std::milli>(a1 - a0).count();

            if (w.n > 1) {
                ++nDecisions;
                Deck pool(p, h);
                auto b0 = Clock::now();
                Allocation11 chain(pool.sample(p, h, rng), history, led, *belief);
                int steps = std::min(pool.n, 36);
                int l = p.level;
                for (int k = 0; k < steps; ++k) {
                    if (chain.n < 2) break;
                    int ia = rng.pick(chain.n), ib = (ia + 1 + rng.pick(chain.n - 1)) % chain.n;
                    int s = chain.active[ia], ts = chain.active[ib];
                    byte &u = chain.cards[s][rng.pick(p.counts[s])];
                    byte &v = chain.cards[ts][rng.pick(p.counts[ts])];
                    if (u == v) continue;
                    ++mcmcProposed;
                    Hand left = chain.world.hands[s], right = chain.world.hands[ts];
                    left.remove(u, l); right.remove(v, l);
                    left.add(v, l); right.add(u, l);
                    float ls = Allocation11::seatScore(history, led, p, s, left, *belief);
                    float rs = Allocation11::seatScore(history, led, p, ts, right, *belief);
                    float diff = ls + rs - chain.values[s] - chain.values[ts];
                    meanDiffMag += std::abs(diff);
                    if (diff >= 0.f || rng.uniform() < std::exp(diff * beta)) {
                        ++mcmcAccepted;
                        chain.world.hands[s] = left; chain.world.hands[ts] = right;
                        chain.values[s] = ls; chain.values[ts] = rs;
                        std::swap(u, v);
                    }
                }
                auto b1 = Clock::now();
                tMcmc += std::chrono::duration<double, std::milli>(b1 - b0).count();

                // Time 1 FastPolicy rollout vs 1 V8 Actor rollout
                SearchConfig cfg;
                auto c0 = Clock::now();
                (void)playRollout(chain.world, led, w[w.best], *fast, prior->first.actor, cfg);
                auto c1 = Clock::now();
                tFastRoll += std::chrono::duration<double, std::milli>(c1 - c0).count();

                auto d0 = Clock::now();
                Table t2 = chain.world;
                t2.play(w[w.best]);
                while (!resolved(t2.pub)) {
                    t2.play(decide(t2.pub, t2.hands[t2.pub.seat], prior->first.actor));
                }
                auto d1 = Clock::now();
                tV8Roll += std::chrono::duration<double, std::milli>(d1 - d0).count();
                ++nRollouts;
            }
            Move m = w[w.best];
            history.record(p, m);
            recent.record(p, m);
            led.record(p, m);
            t.play(m);
        }
    }
    std::printf("Decisions: %lld | WideChoices: %.3f ms/dec | MCMC(36 swaps): %.3f ms/dec | "
                "AcceptRate(beta=%.2f): %.1f%% | mean|diff|=%.3f | "
                "FastRollout: %.3f ms | V8Rollout: %.3f ms (ratio=%.2fx)\n",
                nDecisions, tWide / std::max(1LL, nDecisions), tMcmc / std::max(1LL, nDecisions),
                beta, 100.0 * mcmcAccepted / std::max(1LL, mcmcProposed),
                meanDiffMag / std::max(1LL, mcmcProposed),
                tFastRoll / std::max(1LL, nRollouts), tV8Roll / std::max(1LL, nRollouts),
                tFastRoll / std::max(1e-9, tV8Roll));
    (void)tRoll;
}
