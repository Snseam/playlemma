// Board-level features on a hypothetical successor, never a live deal.
#include "../../../projects/pp45/v12/accelerator.cpp"

namespace {
using namespace f11;
constexpr int WIDTH = 104;

void remaining(float *x, H hand, H enemy) {
    const Rest& rest = rest_features(hand);
    int over = 0, solo = 0;
    for (int r = 0; r < 13; ++r) {
        x[r] = rest.counts[r] * .25f;
        x[13+r] = rest.counts[r] > 0;
        over += r > high(enemy) ? rest.counts[r] : 0;
        solo += rest.counts[r] == 1 && r < 6;
    }
    x[26] = rest.size / 15.f;
    x[27] = rest.singles / 6.f;
    x[28] = rest.pairs / 4.f;
    x[29] = rest.trips / 3.f;
    x[30] = rest.bombs;
    x[31] = rest.cost / 6.f;
    x[32] = (rest.top+1) / 13.f;
    x[33] = over / 4.f;
    x[34] = solo / 6.f;
    x[35] = rest.cost <= 1.;
    x[36] = rest.size == 15;
    x[37] = rest.size == 1;
}
}

EXPORT int successor(f11::H us, const f11::Move *moves, int k,
                     const f11::H *opponents, int n, float *out) {
    using namespace f11;
    if (!us || n<=0 || k<=0) return -1;
    for (int i=0; i<k; ++i) {
        const auto& m = moves[i];
        H h = us - m.cards;
        if (!h || !m.cards || m.kind<0 || m.kind>=NONE) return -2;
        const int left = sizeH(h);
        for (int t=0; t<n; ++t) {
            const H other = opponents[t];
            float *x=out+(i*n+t)*WIDTH;
            std::fill_n(x,WIDTH,0.f);
            remaining(x,h,other);
            remaining(x+38,other,h);
            x[76 + m.kind] = 1;
            x[84] = m.rank/12.f;
            x[85] = m.n/15.f;
            x[86] = m.k/12.f;
            x[87] = sizeH(us)==15;
            int answers=0, bombs=0, end=0, highReply=0, lowReply=14;
            for (const auto& a:fast_gen(other,m.kind)) {
                if (!allow(a,left,other,m)) continue;
                answers++;
                bombs+=a.kind==BOMB;
                end+=a.cards==other;
                highReply=std::max(highReply,a.rank);
                lowReply=std::min(lowReply,a.rank);
            }
            x[88] = (answers!=0);
            x[89] = answers==1;
            x[90] = end>0;
            x[91] = bombs>0;
            x[92] = answers && answers==bombs;
            x[93] = std::log1p(answers)*.25f;
            x[94] = highReply/12.f;
            x[95] = lowReply/12.f;
            x[96] = x[31]-x[69];
            x[97] = x[26]-x[64];
            x[98] = x[32]-x[70];
            x[99] = x[33]-x[71];
            x[100] = x[30]-x[68];
            x[101] = x[35] && !answers;
            x[102] = x[73] && answers;
            x[103] = !answers && x[74];
        }
    }
    return k*n;
}
