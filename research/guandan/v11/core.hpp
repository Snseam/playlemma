// V11 core: fixed representative generator, factorized FastPolicy, and Belief11.
// Strictly first-party GD108-v1, no external dependencies.
#pragma once
#include "../v10/player.cpp"

namespace v11 {
using namespace gd;

// Fixed representative generator:
// 1. Fixes duplicate-card protection insertion sort bug from v8/cards.hpp.
// 2. Never emits the wild card (heart level) as a SINGLE when a natural level card exists.
// 3. Protects 4-card and 5-card straight-flush draws cleanly.
struct Generator11 {
    const Hand &h;
    const int l;
    const Move t;
    int protection[65] = {};
    byte sorted[17][8] = {};
    int sortVal[17][8] = {};

    Generator11(const Hand &hand, int level, Move target) : h(hand), l(level), t(target) {
        if (h.size >= 5) {
            for (int s = 0; s < 4; ++s) {
                for (int end = 5; end <= 14; ++end) {
                    unsigned m = run(end, 5), part = h.suit[s] & m;
                    int lost = 5 - pop(part);
                    if (lost > h.wild) continue;
                    int bonus = (lost == 0 ? 5 : lost == 1 ? 3 : 1);
                    for (; part; part &= part - 1) protection[4 * first(part) + s] += bonus;
                }
            }
        }
        for (int r = 2; r <= 16; ++r) {
            if (!h.n[r]) continue;
            int k = 0;
            for (int s = 0; s < (r >= 15 ? 1 : 4); ++s) {
                int c = 4 * r + s;
                for (int j = 0; j < h.f[c]; ++j) {
                    // Duplicate copy has 0 protection cost (still keeps one copy in suit).
                    int v = (j + 1 < h.f[c]) ? 0 : protection[c];
                    int pos = k++;
                    while (pos > 0 && sortVal[r][pos - 1] > v) {
                        sorted[r][pos] = sorted[r][pos - 1];
                        sortVal[r][pos] = sortVal[r][pos - 1];
                        --pos;
                    }
                    sorted[r][pos] = byte(c);
                    sortVal[r][pos] = v;
                }
            }
        }
    }

    void take(Move &m, int r, int n) const {
        for (int j = 0; j < n; ++j) m.push(j < h.n[r] ? sorted[r][j] : 4 * l + 1);
    }

    void fill(List &out) const {
        const int w = h.wild, wc = 4 * l + 1;
        out.count = 0;
        if (t.kind) out.emit({});
        if (t.kind == KINGS) return;
        if (h.n[15] + h.n[16] == 4) out.emit({KINGS, 0, 0, 4, {60, 60, 64, 64}});
        if (!t.kind || t.kind == SINGLE) {
            // Emit one representative single per rank (lowest protection suit first).
            // Never play wild heart-level as a single if a natural level card exists.
            for (int r = 2; r <= 16; ++r) {
                int card = -1;
                if (h.n[r] > 0) card = sorted[r][0];
                else if (r == l && w > 0) card = wc;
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
                    for (int p = 2; p <= 16; ++p) {
                        if (p != r && h.n[p] + (p < 15 ? rest : 0) >= 2) {
                            Move m = pre;
                            m.pair = byte(p);
                            take(m, p, 2);
                            out.emit(m);
                        }
                    }
                }
            }
            for (int k = 4; k <= total; ++k) {
                Move m{BOMB, byte(r)};
                take(m, r, k);
                if (m.beats(t, l)) out.emit(m);
            }
        }
        if (h.size < 5) return;
        for (int e = 5; e <= 14; ++e) {
            for (int s = 0; s < 4; ++s) {
                unsigned mask = run(e, 5);
                if (pop(h.suit[s] & mask) + w < 5) continue;
                Move m{FLUSH, byte(e)};
                if (!m.beats(t, l)) continue;
                for (; mask; mask &= mask - 1) {
                    int c = 4 * first(mask) + s;
                    m.push(h.f[c] ? c : wc);
                }
                out.emit(m);
            }
        }
        if (t.kind >= BOMB) return;
        for (int k = STRAIGHT; k <= PLATE; ++k) {
            if (!t.kind || k == t.kind) {
                int each = k - STRAIGHT + 1, len = each == 1 ? 5 : 6 / each;
                for (int e = len; e <= 14; ++e) {
                    Move m{byte(k), byte(e)};
                    if (!m.beats(t, l)) continue;
                    int need = 0;
                    unsigned mask = run(e, len);
                    for (unsigned a = mask; a && need <= w; a &= a - 1)
                        need += std::max(0, each - h.n[first(a)]);
                    if (need > w) continue;
                    for (; mask; mask &= mask - 1) take(m, first(mask), each);
                    if (k == STRAIGHT && !need) {
                        int i = 1;
                        while (i < 5 && m.card[i] % 4 == m.card[0] % 4) ++i;
                        if (i == 5) {
                            bool changed = false;
                            for (int j = 0; j < 5 && !changed; ++j) {
                                int r = m.card[j] / 4;
                                for (int s = 0; s < 4; ++s) {
                                    if (h.f[4 * r + s] && s != m.card[j] % 4) {
                                        changed = true;
                                        m.card[j] = byte(4 * r + s);
                                        break;
                                    }
                                }
                            }
                            if (!changed) continue;
                        }
                    }
                    out.emit(m);
                }
            }
        }
    }
};

// Richer public tracker for full-game pass ceilings and bomb/tempo signals.
struct Ledger {
    byte passCeil[4][11] = {};       // Lowest power of opponent's play that seat passed on (0 = none)
    byte passUrgentNoBomb[4] = {};   // Count of times seat passed when opponent had <= 6 cards
    byte bombsPlayed[4] = {};        // Number of bombs played by each seat
    byte leadsWon[4] = {};           // Number of times seat led a fresh trick
    byte lastKind[4] = {};           // Last non-pass kind played by seat
    byte lastPower[4] = {};          // Last non-pass power played by seat
    byte windDanger = 0;             // Unused padding / extra flag
    int totalSteps = 0;

    void record(const Public &p, const Move &m) {
        int s = p.seat;
        ++totalSteps;
        if (!m.kind) {
            if (p.target.kind && (p.leader ^ s) != 2) {
                int tk = p.target.kind;
                int hp = p.target.high(p.level);
                if (tk < BOMB) {
                    if (passCeil[s][tk] == 0 || hp < passCeil[s][tk])
                        passCeil[s][tk] = byte(hp);
                } else {
                    int tierVal = p.target.tier() * 18 + hp;
                    byte enc = byte(std::min(255, tierVal));
                    if (passCeil[s][BOMB] == 0 || enc < passCeil[s][BOMB])
                        passCeil[s][BOMB] = enc;
                }
                if (p.counts[p.leader] <= 6) {
                    if (passUrgentNoBomb[s] < 255) ++passUrgentNoBomb[s];
                }
            }
        } else {
            if (!p.target.kind) {
                if (leadsWon[s] < 255) ++leadsWon[s];
            }
            if (m.kind >= BOMB) {
                if (bombsPlayed[s] < 255) ++bombsPlayed[s];
            }
            lastKind[s] = m.kind;
            lastPower[s] = byte(m.high(p.level));
        }
    }
};

// ============================================================================
// Factorized Ultra-Fast Rollout Policy + State Value (FastPolicy)
// State features DS = 96 (computed ONCE per turn)
// Move features  DA = 64 (computed per legal move)
// Hidden1 H1 = 64: SiLU(W_s * s + b1 + W_a * a)  [W_s * s + b1 computed ONCE!]
// Hidden2 H2 = 24: SiLU(W2 * h1 + b2)
// Policy logit = W3 * h2 + b3 + W_skip * a
// State value  = W_v * SiLU(W_s * s + b1) + b_v  (optional leaf value!)
// ============================================================================
constexpr int DS = 96;
constexpr int DA = 64;
constexpr int FH1 = 64;
constexpr int FH2 = 24;

struct FastNet {
    float ws[DS][FH1];
    float b1[FH1];
    float wa[DA][FH1];
    float w2[FH1][FH2];
    float b2[FH2];
    float w3[FH2];
    float b3;
    float skip[DA];
    float wv[FH1];
    float bv;
};
constexpr int FAST_PARAMS = DS * FH1 + FH1 + DA * FH1 + FH1 * FH2 + FH2 + FH2 + 1 + DA + FH1 + 1;
static_assert(sizeof(FastNet) == FAST_PARAMS * sizeof(float));

struct FastContext {
    const Public &p;
    const Hand &h;
    const Ledger &led;
    int l, s, next, mate, prev;
    int n, ally, e1, e2, foe, t;
    bool lead, friendly;
    Shape base;
    int higher[18] = {}, maybePair[18] = {}, maybeTriple[18] = {};
    int unseenTotal = 0, unseenWild = 0, unseenJokers = 0, unseenLevel = 0;
    int maxUnseenSingle = 0, maxUnseenPair = 0;
    float state[DS] = {};

    FastContext(const Public &pos, const Hand &hand, const Ledger &ledger)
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
        base = profile(h, l);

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
        }
        for (int i = 15; i >= 1; --i) {
            higher[i] += higher[i + 1];
            maybePair[i] += maybePair[i + 1];
            maybeTriple[i] += maybeTriple[i + 1];
        }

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
        x[9] = p.finished > 0 && !((p.order[0] ^ s) & 1); // our team got 1st
        x[10] = p.finished > 0 && ((p.order[0] ^ s) & 1); // opp team got 1st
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

        // Target info (33..47)
        if (tk > 0 && tk <= 10) x[32 + tk] = 1.f; // 33..42
        x[43] = t / 17.f;
        x[44] = p.target.tier() / 12.f;
        x[45] = p.target.len / 10.f;
        x[46] = (tk >= BOMB);
        x[47] = (!lead && tk == SINGLE && higher[t] == 0) ||
                (!lead && tk == PAIR && maybePair[t] == 0);

        // Base hand shape (48..63)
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

        // Unseen card counts & ceilings (64..73)
        x[64] = unseenWild * 0.5f;
        x[65] = unseenJokers * 0.25f;
        x[66] = unseenLevel * 0.125f;
        x[67] = maxUnseenSingle / 17.f;
        x[68] = maxUnseenPair / 17.f;
        x[69] = higher[14] * 0.1f; // unseen level cards + jokers
        x[70] = higher[13] * 0.05f;
        x[71] = (n <= 6);
        x[72] = (n <= 10);
        x[73] = (e1 == 0);

        // Opponent/partner pass & play history (74..95)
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
    }

    // Encode move + afterstate features (DA = 64) + return quick heuristic bias
    void encodeMove(const Move &m, float *a) const {
        std::memset(a, 0, DA * sizeof(float));
        int k = m.kind;
        a[k] = 1.f; // 0..10 one-hot kind (a[0]=1 for PASS!)
        if (!k) {
            // Explicit PASS features!
            a[11] = friendly;
            a[12] = !friendly;
            a[13] = (foe <= 5) && !friendly;
            a[14] = (foe <= 2) && !friendly;
            a[15] = (p.counts[p.leader] == 0) && !friendly; // letting opp get wind-pass!
            a[16] = (p.counts[p.leader] == 0) && friendly;  // giving partner wind-pass!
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
            return;
        }
        int v = m.high(l);
        Hand left = h;
        left.play(m, l);
        Shape s2 = profile(left, l);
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
        a[18] = (m.len == h.n[m.rank] && k <= TRIPLE); // clears full rank cleanly
        a[19] = (left.n[m.rank] > 0 && k <= HOUSE);    // splits a rank!
        a[20] = (k == HOUSE && left.n[m.pair] > 0);    // splits the pair rank!
        a[21] = (v >= 15);
        a[22] = (m.rank == l);
        a[23] = (k == BOMB && m.len >= 5);
        a[24] = (k == BOMB && m.len >= 6);

        // Afterstate shape (25..44)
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

        // Tactical interactions (45..63)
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
        a[59] = (lead && e1 == 1 && k == SINGLE && !high); // danger: leading low single into 1-card opp!
        a[60] = (lead && e2 == 1 && k == SINGLE && !high);
        a[61] = (p.lastLead[mate] == k);
        a[62] = (led.passCeil[next][k] > 0 && k < BOMB && v >= led.passCeil[next][k]);
        a[63] = (led.passCeil[prev][k] > 0 && k < BOMB && v >= led.passCeil[prev][k]);
    }
};

// Fast evaluation of all legal moves using factorized FastNet!
inline int fastEval(const FastNet &net, const Public &p, const Hand &h, const Ledger &led,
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
    FastContext ctx(p, h, led);
    // Compute state contribution to H1 ONCE!
    alignas(32) float h1base[FH1];
    std::copy_n(net.b1, FH1, h1base);
    for (int i = 0; i < DS; ++i) {
        float v = ctx.state[i];
        if (v != 0.f) {
            const float *row = net.ws[i];
            for (int j = 0; j < FH1; ++j) h1base[j] += v * row[j];
        }
    }
    if (stateVal) {
        float sv = net.bv;
        for (int j = 0; j < FH1; ++j) {
            float act = h1base[j] > 0.f ? h1base[j] : 0.f;
            sv += net.wv[j] * act;
        }
        *stateVal = sv;
    }
    int best = 0;
    float bestScore = -1e30f;
    alignas(32) float a[DA];
    alignas(32) float h1[FH1];
    alignas(32) float h2[FH2];
    for (int m = 0; m < n; ++m) {
        ctx.encodeMove(moves.a[m], a);
        std::copy_n(h1base, FH1, h1);
        float q = net.b3;
        for (int i = 0; i < DA; ++i) {
            float v = a[i];
            if (v != 0.f) {
                q += net.skip[i] * v;
                const float *row = net.wa[i];
                for (int j = 0; j < FH1; ++j) h1[j] += v * row[j];
            }
        }
        for (int j = 0; j < FH1; ++j) h1[j] = h1[j] > 0.f ? h1[j] : 0.f;
        std::copy_n(net.b2, FH2, h2);
        for (int i = 0; i < FH1; ++i) {
            float v = h1[i];
            if (v != 0.f) {
                const float *row = net.w2[i];
                for (int j = 0; j < FH2; ++j) h2[j] += v * row[j];
            }
        }
        for (int j = 0; j < FH2; ++j) {
            float act = h2[j] > 0.f ? h2[j] : 0.f;
            q += net.w3[j] * act;
        }
        if (logits) logits[m] = q;
        if (q > bestScore) { bestScore = q; best = m; }
    }
    return best;
}

inline float fastStateValue(const FastNet &net, const Public &p, const Hand &h, const Ledger &led) {
    FastContext ctx(p, h, led);
    alignas(32) float h1base[FH1];
    std::copy_n(net.b1, FH1, h1base);
    for (int i = 0; i < DS; ++i) {
        float v = ctx.state[i];
        if (v != 0.f) {
            const float *row = net.ws[i];
            for (int j = 0; j < FH1; ++j) h1base[j] += v * row[j];
        }
    }
    float sv = net.bv;
    for (int j = 0; j < FH1; ++j) {
        float act = h1base[j] > 0.f ? h1base[j] : 0.f;
        sv += net.wv[j] * act;
    }
    return sv;
}

inline Move fastDecide(const FastNet &net, const Public &p, const Hand &h, const Ledger &led) {
    List moves;
    Generator11(h, p.level, p.target).fill(moves);
    int idx = fastEval(net, p, h, led, moves, nullptr, nullptr);
    return moves.a[idx];
}

// ============================================================================
// Upgraded Belief Model (Belief11):
// 72 rich per-seat features (including full-game pass ceilings, urgent bomb pass,
// rank continuity, shape, wild/joker/bomb evidence, recent actions) -> tiny MLP 72 -> 20 -> 1 + linear skip!
// ============================================================================
constexpr int BF = 72;
constexpr int BH = 20;

struct BeliefNet {
    float w1[BF][BH];
    float b1[BH];
    float w2[BH];
    float linear[BF];
    float eval(const float *x) const {
        float q = 0.f;
        float h[BH];
        std::copy_n(b1, BH, h);
        for (int i = 0; i < BF; ++i) {
            float v = x[i];
            if (v != 0.f) {
                q += linear[i] * v;
                const float *row = w1[i];
                for (int j = 0; j < BH; ++j) h[j] += v * row[j];
            }
        }
        for (int j = 0; j < BH; ++j) {
            float act = h[j] > 0.f ? h[j] : 0.f;
            q += w2[j] * act;
        }
        return q;
    }
};
constexpr int BELIEF_PARAMS = BF * BH + BH + BH + BF;
static_assert(sizeof(BeliefNet) == BELIEF_PARAMS * sizeof(float));

inline void beliefFeatures(const Log &log, const Ledger &led, const Public &p,
                           const Hand &h, int s, float *x) {
    std::memset(x, 0, BF * sizeof(float));
    if (!h.size) return;
    // First 48 features: proven V8 belief features (single seat)
    Evidence ev;
    log.features(ev, p, h, s);
    std::copy_n(ev.x, 48, x);

    // Extra 24 full-game consistency features (48..71)
    int l = p.level;
    Shape z = profile(h, l);
    int pcS = led.passCeil[s][SINGLE];
    int pcP = led.passCeil[s][PAIR];
    int pcT = led.passCeil[s][TRIPLE];
    int pcH = led.passCeil[s][HOUSE];
    int pcSt = led.passCeil[s][STRAIGHT];
    int pcB = led.passCeil[s][BOMB];

    int aboveS = 0, aboveCheapS = 0, aboveP = 0, aboveCheapP = 0;
    int aboveT = 0, aboveH = 0;
    int maxBombTier = 0, nBombs = z.bombs;
    for (int r = 2; r <= 16; ++r) {
        int c = h.n[r];
        if (!c) continue;
        int v = power(r, l);
        if (pcS && v > pcS) {
            if (c == 1) { ++aboveS; if (v < 15) ++aboveCheapS; }
            else if (v >= 15) ++aboveS;
        }
        if (pcP && v > pcP && c >= 2) {
            if (c == 2) { ++aboveP; if (v < 15) ++aboveCheapP; }
            else ++aboveP;
        }
        if (pcT && v > pcT && c == 3) ++aboveT;
        if (pcH && v > pcH && c == 3) ++aboveH;
        if (c >= 4) {
            int tier = c + (c >= 6);
            maxBombTier = std::max(maxBombTier, tier * 18 + v);
        }
    }
    if (h.n[15] + h.n[16] == 4) maxBombTier = 12 * 18;
    bool hasStraightAbove = false;
    if (pcSt && h.size >= 5) {
        unsigned m = 0;
        for (int r = 2; r <= 14; ++r) if (h.n[r]) m |= 1u << r;
        for (int e = pcSt + 1; e <= 14; ++e) {
            if (pop(m & run(e, 5)) + h.wild >= 5) { hasStraightAbove = true; break; }
        }
    }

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
}

} // namespace v11
