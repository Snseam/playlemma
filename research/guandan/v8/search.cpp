#include "value.hpp"
using namespace gd;
namespace {
constexpr int K=9;
struct Allocation {
    Table world;
    float values[4];
    byte cards[4][27];
    int active[3], n=0;
    float score(const Log &log,int s,const Hand &h,const float *w){
        Evidence z;
        log.features(z,world.pub,h,s);
        return z.dot(w);
    }
    Allocation(Table t,const Log &log,const float *w):world(t){
        for(int s=0;s<4;++s)if(s!=t.pub.seat&&t.pub.counts[s]){
            active[n++]=s;
            t.hands[s].unpack(cards[s],t.pub.level);
            values[s]=score(log,s,t.hands[s],w);
        }
    }
    // A symmetric exchange of physical cards. Equal face duplicates keep
    // their multiplicities. The learned energy is NOT an exact posterior.
    void shuffle(const Log &log,const float *w,Random &rng,int steps,float beta){
        int l=world.pub.level;
        if(n<2)return;
        for(int k=0;k<steps;++k){
            int a=rng.pick(n),b=(a+1+rng.pick(n-1))%n;
            int s=active[a],t=active[b];
            byte &u=cards[s][rng.pick(world.pub.counts[s])];
            byte &v=cards[t][rng.pick(world.pub.counts[t])];
            if(u==v)continue;
            Hand left=world.hands[s],right=world.hands[t];
            left.remove(u,l);right.remove(v,l);
            left.add(v,l);right.add(u,l);
            float ls=score(log,s,left,w),rs=score(log,t,right,w);
            float diff=ls+rs-values[s]-values[t];
            if(diff>=0 || rng.uniform()<std::exp(diff*beta)){
                world.hands[s]=left;world.hands[t]=right;
                values[s]=ls;values[t]=rs;
                std::swap(u,v);
            }
        }
    }
};

int play(Table t,const Move &m,const Model &actor){
    const int root=t.pub.seat;
    t.play(m);
    while(t.pub.finished<3){
        const Public &p=t.pub;
        if(p.finished==2 && (p.order[0]^p.order[1])==2)
            return (p.order[0]^root)&1?-3:3;
        t.play(decide(p,t.hands[p.seat],actor));
    }
    return t.pub.score(root);
}
struct Search {
    const Model &actor;
    const float *w;
    int samples;
    float beta,anchor;
    bool broad;
    const ReturnModel *critic;
    int pick(const Public &p,const Hand &h,const Log &history,Random &rng,
             List &moves,int &changed,int &played,float *report) const {
        Generator(h,p.level,p.target).fill(moves);
        Scores scores;
        int best=scores.eval(moves,actor,p,h);
        if(scores.n<=1 || (p.finished==2&&(p.order[0]^p.order[1])==2))return best;
        Deck pool(p,h);
        int total=pool.n+h.size;
        float predicted[512]={};
        if(critic){
            for(int i=0;i<scores.n;++i){
                float proba[6];
                predicted[i]=critic->predict(describe(p,h,moves,scores,i),proba);
            }
            for(int i=0;i<scores.n;++i)scores.logit[i]+=10.f*predicted[i];
        }
        int order[512];
        for(int i=0;i<scores.n;++i)order[i]=i;
        std::sort(order,order+scores.n,[&](int a,int b){
            return scores.logit[a]!=scores.logit[b]?scores.logit[a]>scores.logit[b]:a<b;
        });
        best=order[0];
        int pick[K]={best},k=1;
        float threshold=total>68?4:total>35?6:10;
        int cap=total>68?3:total>35?4:K;
        if(broad){
            cap=total>70?5:total>42?7:K;
            threshold=total>70?10:total>40?14:24;
        }
        for(int j=1;j<scores.n&&k<cap;++j){
            int i=order[j];
            const auto &m=moves.a[i];
            if(scores.logit[best]-scores.logit[i]>threshold)break;
            bool duplicate=false;
            for(int q=0;q<k;++q){
                auto &b=moves.a[pick[q]];
                if(m.kind==b.kind&&m.rank==b.rank&&m.len==b.len&&m.pair==b.pair)
                    duplicate=true;
            }
            if(!duplicate)pick[k++]=i;
        }
        if(broad && p.target.kind && p.finished<2){
            bool hasPass=false,hasBomb=false;
            int bomb=-1;
            for(int j=0;j<k;++j){
                hasPass|=pick[j]==0;
                hasBomb|=moves.a[pick[j]].kind>=BOMB;
            }
            for(int j=0;j<scores.n;++j)if(moves.a[order[j]].kind>=BOMB){bomb=order[j];break;}
            if(!hasPass && scores.logit[best]<(total>50?12:20))pick[k<K?k++:K-1]=0;
            if(!hasBomb && bomb>=0 && scores.logit[best]-scores.logit[bomb]<(total>50?11:21))
                pick[k<K?k++:K-2]=bomb;
        }
        if(k<2)return best;
        float sums[K]={},sq[K]={};
        int trials=p.finished==2?1:total>75?std::max(4,samples/2):total<=32?samples*2:samples;
        int gap=total>60?18:12;
        for(int i=0;i<trials;){
            Allocation chain(pool.sample(p,h,rng),history,w);
            int group=std::min(6,trials-i);
            for(int j=0;j<group;++j,++i){
                if(beta>0)chain.shuffle(history,w,rng,j==0?pool.n:gap,beta);
                float reference=0;
                for(int x=0;x<k;++x){
                    int g=play(chain.world,moves.a[pick[x]],actor);
                    float utility=g+(g>0?1.f:-1.f);
                    if(x==0)reference=utility;
                    float delta=utility-reference;
                    sums[x]+=delta;
                    sq[x]+=delta*delta;
                }
            }
        }
        played=k*trials;
        int chosen=best;
        float improvement=0;
        for(int j=1;j<k;++j){
            float diff=sums[j]/trials;
            float se=std::sqrt(std::max(0.f,sq[j]/trials-diff*diff)/trials);
            float cost=scores.logit[best]-scores.logit[pick[j]];
            float net=diff-anchor*(broad?(.015f*cost+.24f*se+.02f):(.045f*cost+.19f*se+.025f));
            if(critic) net+=.24f*(predicted[pick[j]]-predicted[best]);
            if(net>improvement){
                improvement=net;
                chosen=pick[j];
                if(report){report[0]=diff;report[1]=se;report[2]=cost;}
            }
        }
        changed=chosen!=best;
        return chosen;
    }
};
}

extern "C" int search(const Model *actor,const float *w,int level,int firstSeat,
                     const Move *past,int steps,const byte *cards,int n,Move *out,
                     int samples,float beta,float anchor,uint64_t key,int *info,float *report,const ReturnModel *critic,int broad){
    if(n<1 || n>27 || steps>439 || firstSeat<0 || firstSeat>3)return -1;
    Public p;p.level=level;p.seat=firstSeat;
    Log history;
    for(int i=0;i<steps;++i){
        if(p.seat>=4)return -1;
        history.record(p,past[i]);p.play(past[i]);
    }
    if(p.seat>=4||p.counts[p.seat]!=n)return -1;
    Hand h;
    for(int i=0;i<n;++i)h.add(cards[i],level);
    List moves;
    Random rng{key};
    Search player{*actor,w,samples,beta,anchor,bool(broad),critic};
    info[0]=info[1]=0;
    int i=player.pick(p,h,history,rng,moves,info[0],info[1],report);
    *out=moves.a[i];out->canonical();
    return 0;
}
