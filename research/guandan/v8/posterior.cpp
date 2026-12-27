#include "belief.hpp"
using namespace gd;

extern "C" int generate(const Model *actor,uint64_t key,int deals,int alternatives,
                       Evidence *out) {
    Random rng{key};
    int count=0;
    for(int d=0;d<deals;++d){
        Table t;t.deal(rng,2+rng.pick(13));
        Log history;
        int samples=0;
        while(t.pub.finished<2){
            const auto &p=t.pub;
            auto &h=t.hands[p.seat];
            Move m=decide(p,h,*actor);
            if(samples<12 && history.n>12 && rng.pick(6)==0){
                Deck pool(p,h);
                out[count++]=history.evaluate(t); // true assignment only in the trainer
                for(int j=1;j<alternatives;++j)
                    out[count++]=history.evaluate(pool.sample(p,h,rng));
                samples++;
            }
            history.record(p,m);
            t.play(m);
        }
    }
    return count/alternatives;
}
