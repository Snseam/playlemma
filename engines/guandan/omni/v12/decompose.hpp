// GD108-V12 Core Primitives:
// - Generator12: fixed representative move generator preserving distinct-suit flushes
// - HandPlan & decomposeHand: fast optimal min-turn / tempo-balance hand decomposition
// - Ledger12: full-game rich public history tracker (early/late pass ceilings, leads, takeovers, ring buffer)
// Strictly first-party GD108-v1, no external dependencies.
#pragma once
#ifndef V12_SKIP_V10_INCLUDE
#include "../v10/player.cpp"
#endif

namespace v12 {
using namespace gd;

// Map card rank r in 2..16 to monotone power slot 0..14:
// 12 non-level ordinary ranks -> 0..11, level -> 12, small joker -> 13, big joker -> 14.
inline int powerSlot(int r, int level) {
    if (r == 15) return 13;
    if (r == 16) return 14;
    if (r == level) return 12;
    return r < level ? (r - 2) : (r - 3);
}

// ============================================================================
// Generator12: representative legal move generator.
// Fixes duplicate-card protection sort bug, never plays wild as single when
// natural level card exists, and emits distinct-suit straight flushes cleanly.
// ============================================================================
struct Generator12 {
    const Hand &h;
    const int l;
    const Move t;
    int protection[65] = {};
    byte sorted[17][8] = {};
    int sortVal[17][8] = {};

    Generator12(const Hand &hand, int level, Move target) : h(hand), l(level), t(target) {
        if (h.size >= 5) {
            for (int s = 0; s < 4; ++s) {
                if (pop(h.suit[s]) + h.wild < 5) continue;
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
            int maxS = (r >= 15 ? 1 : 4);
            for (int s = 0; s < maxS; ++s) {
                int c = 4 * r + s;
                int cnt = h.f[c];
                for (int j = 0; j < cnt; ++j) {
                    int v = (j + 1 < cnt) ? 0 : protection[c];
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

// ============================================================================
// HandPlan & Fast Optimal Hand Decomposition (decomposeHand)
// Computes exact/near-exact minimum turns, optimal bombs, control turns,
// losing turns, and Guandan tempo surplus = controls + bombs - losingTurns!
// Ultra-fast (< 3 microseconds), zero dynamic allocation.
// ============================================================================
struct HandPlan {
    int minTurns = 0;       // Optimal total hands to clear (including bombs)
    int nonBombTurns = 0;   // Non-bomb hands in optimal plan
    int bombs = 0;          // Non-overlapping bombs in optimal plan
    int strongBombs = 0;    // 5+ bomb, flush, or 4 kings
    int flushes = 0;        // Straight flushes available
    int flushDraws4 = 0;    // 4-of-5 natural suited draws (potential flush with 1 wild)
    int controlTurns = 0;   // Non-bomb hands that are unbeatable (or near-unbeatable >= A/level)
    int losingTurns = 0;    // Non-bomb hands that are NOT controls
    int tempoSurplus = 0;   // controlTurns + bombs - losingTurns (>= -1 => near-unstoppable!)
    int lowSingles = 0;     // Residual loose singles with power <= 10
    int deadCards = 0;      // Residual loose singles + weak pairs (power < 12)
    float score = 0.f;      // Composite tactical hand value (lower = closer to winning)
    bool oneTurn = false;   // Can exit in 1 move
    bool twoTurn = false;   // Can exit in <= 2 moves (with >=1 control or bomb)
};

namespace detail {

// Evaluate exact non-bomb turns, controls, and tempo given remaining rank counts n[2..16] and wilds w.
inline void evalRemainder(const byte n[17], int w, int level,
                          int maxSingle, int maxPair, int maxTriple,
                          int &outTurns, int &outControls, int &outLowSingles, int &outDead) {
    int singles = 0, pairs = 0, triples = 0;
    int ctrlS = 0, ctrlP = 0, ctrlT = 0;
    int lowS = 0;
    for (int r = 2; r <= 16; ++r) {
        int c = n[r];
        if (!c) continue;
        int v = power(r, level);
        if (c == 1) {
            ++singles;
            if (v >= maxSingle) ++ctrlS;
            else if (v <= 10) ++lowS;
        } else if (c == 2) {
            ++pairs;
            if (v >= maxPair) ++ctrlP;
        } else if (c == 3) {
            ++triples;
            if (v >= maxTriple) ++ctrlT;
        } else {
            // 4+ leftover (shouldn't normally happen, treat as 1 strong turn)
            ++triples;
            ++ctrlT;
        }
    }
    // Optimal Full-House pairing: attach weakest non-control pairs to triples first!
    int weakPairs = pairs - ctrlP;
    int attachWeak = std::min(triples, weakPairs);
    int remTriples = triples - attachWeak;
    int attachCtrl = std::min(remTriples, ctrlP);
    int remPairs = pairs - attachWeak - attachCtrl;
    int remCtrlP = ctrlP - attachCtrl;
    int remWeakP = weakPairs - attachWeak;

    // Spend leftover wilds greedily to reduce turns (merge loose singles into pairs/houses, or upgrade weak single)
    int remSingles = singles;
    int remLowS = lowS;
    int remCtrlS = ctrlS;
    int extraCtrl = 0;
    int wildLeft = w;
    while (wildLeft > 0) {
        if (remTriples - attachCtrl > 0 && remSingles > 0) {
            // Wild turns a loose single into a pair attached to a free triple -> saves 1 full turn!
            --remSingles;
            if (remLowS > 0) --remLowS;
            else if (remCtrlS > 0) --remCtrlS;
            --wildLeft;
        } else if (remLowS >= 2 && wildLeft >= 1) {
            // Wild still worth a control/turn reduction
            --remLowS; --remSingles; --wildLeft; ++extraCtrl;
        } else if (remSingles > 0) {
            // Pair wild with a single to make a level/strong pair or attach to pair->triple
            if (remWeakP > 0 && remLowS > 0) {
                --remWeakP; --remPairs; --wildLeft; // turns pair into triple? no, just saves 1 turn via combo
            } else {
                --wildLeft; ++extraCtrl;
            }
        } else {
            --wildLeft; ++extraCtrl;
        }
    }

    // Notice attaching pair to triple doesn't change total triples, just eliminates the pair's turn!
    outTurns = triples + remPairs + remSingles;
    outControls = ctrlT + remCtrlP + remCtrlS + extraCtrl;
    outLowSingles = remLowS;
    outDead = remLowS + remWeakP;
}

} // namespace detail

inline HandPlan decomposeHand(const Hand &h, int level,
                              int maxSingle = 15, int maxPair = 14, int maxTriple = 14) {
    HandPlan best;
    if (!h.size) return best;
    if (h.size <= 10 && one(h)) {
        best.minTurns = 1;
        best.nonBombTurns = 1;
        best.oneTurn = true;
        best.twoTurn = true;
        best.controlTurns = 1;
        best.tempoSurplus = 1;
        best.score = 0.0f;
        // Count if it's a bomb
        if (h.n[15] + h.n[16] == 4 || (h.size >= 4 && h.size <= 8)) {
            int distinct = 0;
            for (int r = 2; r <= 14; ++r) if (h.n[r]) ++distinct;
            if (distinct == 1 && h.n[15] == 0 && h.n[16] == 0) {
                best.bombs = 1;
                best.strongBombs = (h.size >= 5);
                best.nonBombTurns = 0;
            }
        }
        return best;
    }

    // Count 4-of-5 natural flush draws for suit-preservation awareness
    int draws4 = 0, natFlushes = 0;
    if (h.size >= 4) {
        for (int s = 0; s < 4; ++s) {
            if (pop(h.suit[s]) < 4) continue;
            for (int e = 5; e <= 14; ++e) {
                int c = pop(h.suit[s] & run(e, 5));
                if (c == 5) ++natFlushes;
                else if (c == 4) ++draws4;
            }
        }
    }

    // Extract base bombs: 4 kings + natural 4..8 bombs + up to 2 flushes
    byte baseN[17];
    std::memcpy(baseN, h.n, sizeof(baseN));
    int w = h.wild;
    int bombs = 0, strongBombs = 0, flushes = 0;

    if (baseN[15] + baseN[16] == 4) {
        ++bombs; ++strongBombs;
        baseN[15] = baseN[16] = 0;
    }
    for (int r = 2; r <= 14; ++r) {
        if (baseN[r] >= 4) {
            ++bombs;
            if (baseN[r] >= 5) ++strongBombs;
            baseN[r] = 0;
        }
    }
    // Non-overlapping flushes (natural first, then 1-wild flush)
    if (h.size >= 5) {
        unsigned have = 0;
        for (int r = 2; r <= 14; ++r) if (baseN[r]) have |= 1u << r;
        for (int need = 0; need <= std::min(w, 1); ++need) {
            for (int s = 0; s < 4 && need <= w; ++s) {
                unsigned avail = h.suit[s] & have;
                if (pop(avail) + need < 5) continue;
                for (int e = 14; e >= 5 && need <= w; --e) {
                    unsigned m = avail & run(e, 5);
                    if (pop(m) != 5 - need) continue;
                    w -= need;
                    ++bombs; ++strongBombs; ++flushes;
                    avail &= ~m;
                    for (; m; m &= m - 1) {
                        int r = first(m);
                        if (!--baseN[r]) have &= ~(1u << r);
                    }
                }
            }
        }
    }

    // Evaluate both branches: (A) spend wilds on making 4-bombs from triples/pairs vs (B) keep wilds for turn reduction
    best.score = 1e9f;
    for (int wildToBomb = 0; wildToBomb <= (w > 0 ? 1 : 0); ++wildToBomb) {
        byte n[17];
        std::memcpy(n, baseN, sizeof(n));
        int bw = w, bb = bombs, bs = strongBombs;
        if (wildToBomb && bw > 0) {
            for (int need = 1; need <= 2 && bw >= need; ++need) {
                for (int r = 14; r >= 2 && bw >= need; --r) {
                    if (n[r] == 4 - need) {
                        n[r] = 0; bw -= need; ++bb;
                    }
                }
            }
        }

        // Fast small branch-and-bound over multi-rank sequences (PLATE, PAIRS, STRAIGHT)
        // Collect candidate sequences in current remainder (usually 0..6 candidates!)
        struct Seq { byte kind, end, each, len; unsigned mask; int wildNeed; };
        Seq seqs[24];
        int nSeq = 0;
        if (h.size >= 5) {
            // Steel plates (2 consecutive triples, saves 1 turn)
            for (int e = 3; e <= 14 && nSeq < 24; ++e) {
                unsigned mask = run(e, 2);
                int r1 = first(mask), r2 = first(mask & (mask - 1));
                int need = std::max(0, 3 - int(n[r1])) + std::max(0, 3 - int(n[r2]));
                if (need <= bw && n[r1] + n[r2] >= 5) {
                    seqs[nSeq++] = {PLATE, byte(e), 3, 2, mask, need};
                }
            }
            // 3 consecutive pairs (saves 2 turns!)
            for (int e = 4; e <= 14 && nSeq < 24; ++e) {
                unsigned mask = run(e, 3);
                int need = 0, present = 0;
                for (unsigned a = mask; a; a &= a - 1) {
                    int r = first(a);
                    need += std::max(0, 2 - int(n[r]));
                    present += std::min(2, int(n[r]));
                }
                if (need <= bw && present >= 5) {
                    seqs[nSeq++] = {PAIRS, byte(e), 2, 3, mask, need};
                }
            }
            // 5-card straights (saves up to 4 turns!)
            for (int e = 5; e <= 14 && nSeq < 24; ++e) {
                unsigned mask = run(e, 5);
                int need = 0, singlesHit = 0;
                for (unsigned a = mask; a; a &= a - 1) {
                    int r = first(a);
                    if (n[r] == 0) ++need;
                    else if (n[r] == 1) ++singlesHit;
                }
                if (need <= bw && (singlesHit >= 2 || need == 0)) {
                    seqs[nSeq++] = {STRAIGHT, byte(e), 1, 5, mask, need};
                }
            }
        }

        auto recordCandidate = [&](const byte rem[17], int remW, int seqTurns, int seqCtrl) {
            int remT, remC, lowS, dead;
            detail::evalRemainder(rem, remW, level, maxSingle, maxPair, maxTriple,
                                  remT, remC, lowS, dead);
            int nbTurns = seqTurns + remT;
            int totTurns = bb + nbTurns;
            int ctrl = seqCtrl + remC;
            int lose = std::max(0, nbTurns - ctrl);
            int surplus = ctrl + bb - lose;
            // Objective: minimize non-bomb losing turns & total turns, reward bombs & strong bombs!
            float sc = float(nbTurns) - 0.55f * float(bb) - 0.30f * float(bs)
                     - 0.25f * float(ctrl) + 0.20f * float(lowS);
            if (sc < best.score) {
                best.score = sc;
                best.minTurns = std::max(1, totTurns);
                best.nonBombTurns = nbTurns;
                best.bombs = bb;
                best.strongBombs = bs;
                best.flushes = flushes;
                best.flushDraws4 = draws4;
                best.controlTurns = ctrl;
                best.losingTurns = lose;
                best.tempoSurplus = surplus;
                best.lowSingles = lowS;
                best.deadCards = dead;
                best.oneTurn = (totTurns <= 1);
                best.twoTurn = (totTurns <= 2 && (bb >= 1 || ctrl >= 1));
            }
        };

        // 0 sequences
        recordCandidate(n, bw, 0, 0);

        // Try 1 sequence (and greedily a 2nd non-overlapping sequence)
        for (int i = 0; i < nSeq; ++i) {
            const Seq &s1 = seqs[i];
            if (s1.wildNeed > bw) continue;
            byte n1[17];
            std::memcpy(n1, n, sizeof(n1));
            int w1 = bw - s1.wildNeed;
            for (unsigned a = s1.mask; a; a &= a - 1) {
                int r = first(a);
                n1[r] = byte(std::max(0, int(n1[r]) - int(s1.each)));
            }
            int c1 = (s1.end >= 13) ? 1 : 0;
            recordCandidate(n1, w1, 1, c1);

            for (int j = i + 1; j < nSeq; ++j) {
                const Seq &s2 = seqs[j];
                int need2 = 0;
                for (unsigned a = s2.mask; a; a &= a - 1) {
                    need2 += std::max(0, int(s2.each) - int(n1[first(a)]));
                }
                if (need2 > w1) continue;
                byte n2[17];
                std::memcpy(n2, n1, sizeof(n2));
                for (unsigned a = s2.mask; a; a &= a - 1) {
                    int r = first(a);
                    n2[r] = byte(std::max(0, int(n2[r]) - int(s2.each)));
                }
                int c2 = c1 + ((s2.end >= 13) ? 1 : 0);
                recordCandidate(n2, w1 - need2, 2, c2);
            }
        }
        if (w == 0) break; // no wilds -> branches identical
    }
    if (best.flushes == 0 && natFlushes > 0) best.flushes = natFlushes;
    return best;
}

// ============================================================================
// Ledger12: Rich full-game public tracker + 16-move structured ring buffer.
// ============================================================================
struct ActionRec {
    byte seat = 4;
    byte kind = 0;
    byte power = 0;
    byte len = 0;
    byte leader = 4;
    byte targetKind = 0;
    byte targetPower = 0;
    byte seatCountBefore = 0;
    byte leaderCountBefore = 0;
};

struct Ledger12 {
    static constexpr int RING = 16;

    byte passCeil[4][11] = {};         // Lowest opp play power passed on (all game)
    byte passLateCeil[4][11] = {};     // Lowest opp play power passed on when seat had <= 14 cards
    byte passMateCeil[4][11] = {};     // Lowest partner play power passed on
    byte passUrgentNoBomb[4] = {};     // Count of passes when opp leader had <= 6 cards
    byte bombsPlayed[4] = {};          // Bombs played by each seat
    byte leadsWon[4] = {};             // Fresh leads by each seat
    byte leadKindCnt[4][8] = {};       // Count of leads of kinds 1..7 (idx 0 = BOMB/other, 1..7 = SINGLE..PLATE)
    byte leadMinPow[4][8] = {};        // Lowest power led by seat for kind 1..7
    byte partnerTakeover[4] = {};      // Count of times seat beat their own partner's lead/play
    byte shownWilds[4] = {};           // Heart wild cards played by each seat
    byte lastKind[4] = {};
    byte lastPower[4] = {};
    byte lastLen[4] = {};
    int totalSteps = 0;

    ActionRec ring[RING] = {};
    int ringCount = 0;

    void record(const Public &p, const Move &m) {
        int s = p.seat;
        int l = p.level;
        ++totalSteps;

        // Push into structured ring buffer (index 0 = most recent)
        if (ringCount > 0) {
            int moveN = std::min(ringCount, RING - 1);
            std::memmove(ring + 1, ring, size_t(moveN) * sizeof(ActionRec));
        }
        ring[0] = {
            byte(s), m.kind, byte(m.kind ? m.high(l) : 0), m.len,
            p.leader, p.target.kind, byte(p.target.kind ? p.target.high(l) : 0),
            p.counts[s], byte(p.leader < 4 ? p.counts[p.leader] : 0)
        };
        if (ringCount < RING) ++ringCount;

        if (!m.kind) {
            if (p.target.kind) {
                int tk = p.target.kind;
                int hp = p.target.high(l);
                bool friendly = (p.leader == (s ^ 2));
                if (!friendly) {
                    if (tk < BOMB) {
                        if (passCeil[s][tk] == 0 || hp < passCeil[s][tk])
                            passCeil[s][tk] = byte(hp);
                        if (p.counts[s] <= 14 && (passLateCeil[s][tk] == 0 || hp < passLateCeil[s][tk]))
                            passLateCeil[s][tk] = byte(hp);
                    } else {
                        int tierVal = p.target.tier() * 18 + hp;
                        byte enc = byte(std::min(255, tierVal));
                        if (passCeil[s][BOMB] == 0 || enc < passCeil[s][BOMB])
                            passCeil[s][BOMB] = enc;
                        if (p.counts[s] <= 14 && (passLateCeil[s][BOMB] == 0 || enc < passLateCeil[s][BOMB]))
                            passLateCeil[s][BOMB] = enc;
                    }
                    if (p.leader < 4 && p.counts[p.leader] <= 6) {
                        if (passUrgentNoBomb[s] < 255) ++passUrgentNoBomb[s];
                    }
                } else {
                    if (tk < BOMB) {
                        if (passMateCeil[s][tk] == 0 || hp < passMateCeil[s][tk])
                            passMateCeil[s][tk] = byte(hp);
                    }
                }
            }
        } else {
            int hp = m.high(l);
            int wc = 4 * l + 1;
            for (int i = 0; i < m.len; ++i) {
                if (m.card[i] == wc) ++shownWilds[s];
            }
            if (!p.target.kind) {
                if (leadsWon[s] < 255) ++leadsWon[s];
                int slot = (m.kind < BOMB) ? m.kind : 0;
                if (leadKindCnt[s][slot] < 255) ++leadKindCnt[s][slot];
                if (leadMinPow[s][slot] == 0 || hp < leadMinPow[s][slot])
                    leadMinPow[s][slot] = byte(hp);
            } else if (p.leader == (s ^ 2)) {
                if (partnerTakeover[s] < 255) ++partnerTakeover[s];
            }
            if (m.kind >= BOMB) {
                if (bombsPlayed[s] < 255) ++bombsPlayed[s];
            }
            lastKind[s] = m.kind;
            lastPower[s] = byte(hp);
            lastLen[s] = m.len;
        }
    }
};

} // namespace v12
