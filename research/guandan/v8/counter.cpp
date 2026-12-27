#include "counter.hpp"
using namespace gd;
namespace {
struct Pair { Row action[2];float gain[2]; };
int finish(Table t,const Model &actor,Move alternative){
    int s=t.pub.seat;
    t.play(alternative);
    while(t.pub.finished<3)t.play(decide(t.pub,t.hands[t.pub.seat],actor));
    return t.pub.score(s);
}
}
extern "C" int pairs(const Model *actor,uint64_t key,int deals,Pair *out){
    Random rng{key};
    int total=0;
    for(int j=0;j<deals;++j){
        Table t;t.deal(rng,2+rng.pick(13));
        int seat[16],count=0;
        while(t.pub.finished<3){
            auto &p=t.pub;
            auto &h=t.hands[p.seat];
            List moves;Generator(h,p.level,p.target).fill(moves);
            Scores q;
            int a=q.eval(moves,*actor,p,h);
            if(p.finished<2 && count<16 && q.n>1 && rng.pick(3)==0){
                float temperature=rng.pick(2)?4.f:10.f;
                int alt=-1;
                float sum=0;
                for(int i=0;i<q.n;++i)if(i!=a){
                    auto &u=moves.a[i],&v=moves.a[a];
                    if(u.kind==v.kind && u.rank==v.rank && u.len==v.len && u.pair==v.pair)continue;
                    float value=std::exp((q.logit[i]-q.logit[a])/temperature);
                    if(value<1.e-4f)continue;
                    sum+=value;
                    if(rng.uniform()*sum<value)alt=i;
                }
                if(alt>=0){
                    Pair &example=out[total+count];
                    example.action[0]=describe(p,h,moves,q,a);
                    example.action[1]=describe(p,h,moves,q,alt);
                    example.gain[1]=finish(t,*actor,moves.a[alt]);
                    seat[count++]=p.seat;
                }
            }
            t.play(moves.a[a]);
        }
        for(int i=0;i<count;++i)out[total+i].gain[0]=t.pub.score(seat[i]);
        total+=count;
    }
    return total;
}
