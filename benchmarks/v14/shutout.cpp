// Add one diagnostic to a separate build of the archived rollout library.
// A shutout is still possible only while every opponent response is PASS.
#include "../../projects/pp45/v12/accelerator.cpp"

EXPORT int opening_shutouts(f11::H us, const f11::Move* actions, int count,
                            const f11::H* worlds, int nw, int* totals) {
    using namespace f11;
    if (!ready || sizeH(us) != 15) return 0;
    for (int i = 0; i < count; ++i) {
        totals[i] = 0;
        for (int j = 0; j < nw; ++j) {
            H hand = us, other = worlds[j], played = 0;
            Pass ours, theirs;
            ours.fill(13);
            theirs.fill(13);
            Move lead = actions[i];
            while (true) {
                hand -= lead.cards;
                played += lead.cards;
                if (!hand) {
                    ++totals[i];
                    break;
                }
                if (next(other, DECK - played - other, sizeH(hand), lead, ours).cards)
                    break;
                observe(theirs, lead);
                lead = next(hand, DECK - played - hand, 15, Free, theirs);
                if (!lead.cards) return 0;
            }
        }
    }
    return 1;
}
