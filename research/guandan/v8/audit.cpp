// Diagnostics kept separate from the actor. All outputs go to differential tests.
#include "belief.hpp"
using namespace gd;
extern "C" int trace(const Model *actor, uint64_t key, int level, bool random,
                     byte *deck,byte *turns,byte *orders,Move *trajectory) {
    Table t;
    Random rng{key};
    t.deal(rng,level);
    for(int i=0;i<4;++i)t.hands[i].unpack(deck+27*i,level);
    int steps=0;
    while(t.pub.finished!=3 && steps<440){
        auto &p=t.pub;
        auto &h=t.hands[p.seat];
        Move m;
        if(random){
            List list;
            Generator(h,p.level,p.target).fill(list);
            if(!list.count)return -1;
            m=list.a[rng.pick(list.count)];
        }else m=decide(p,h,*actor);
        m.canonical();
        turns[steps]=p.seat;
        trajectory[steps++]=m;
        t.play(m);
    }
    for(int i=0;i<4;++i)orders[i]=t.pub.order[i];
    return steps;
}
extern "C" int one_possible(const byte *hand,int n,int level){
    Hand h;
    for(int j=0;j<n;++j)h.add(hand[j],level);
    return one(h);
}
