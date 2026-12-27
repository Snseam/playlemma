// Offline data generator only. The deployed policy is a separate translation unit.
#include "records.hpp"
#include "../v8/search.cpp"

namespace {
using namespace student;

int annotate(const Public &p, const Hand &h, const Recent &recent, const Log &history,
             const Model &actor, const float *belief, const ReturnModel &critic,
             const List &moves, const Scores &base, Random &rng, int budget,
             Record &row, bool &saved, int &simulations) {
    float q[512], score[512];
    int ranking[512];
    for(int i=0;i<base.n;++i){
        float prob[6];
        q[i]=critic.predict(describe(p,h,moves,base,i),prob);
        score[i]=base.logit[i]+10*q[i];
        ranking[i]=i;
    }
    std::sort(ranking,ranking+base.n,[&](int a,int b){
        return score[a]!=score[b] ? score[a]>score[b] : a<b;
    });
    const int best=ranking[0];
    Deck pool(p,h);
    const int remaining=pool.n+h.size;
    int count=0,keep[MAX_ALTS],cap=remaining>70?5:remaining>42?7:MAX_ALTS;
    const float limit=remaining>70?10.f:remaining>40?14.f:24.f;
    // Keep pass and a bomb as candidates even if the base policy is reluctant.
    auto add=[&](int i){
        if(count>=cap || score[best]-score[i]>limit)return;
        const auto &m=moves.a[i];
        for(int j=0;j<count;++j){
            const auto &f=moves.a[keep[j]];
            if(m.kind==f.kind && m.rank==f.rank && m.len==f.len && m.pair==f.pair)
                return;
        }
        keep[count++]=i;
    };
    add(best);
    if(p.target.kind){
        add(0);
        for(int j=0;j<base.n;j++)if(moves.a[ranking[j]].kind>=BOMB){
            add(ranking[j]);break;
        }
    }
    for(int j=1;j<base.n && count<cap;++j)add(ranking[j]);
    if(count<2)return best;

    const int trials=p.finished==2?1:remaining>72?std::max(3,budget/2):
                      remaining<=34?budget*2:budget;
    row={};row.p=p;row.trail=recent;h.unpack(row.hand,p.level);
    row.n=count;row.trials=trials;
    for(int j=0;j<count;++j)row.options[j]=moves.a[keep[j]];
    float d2[MAX_ALTS]={};
    for(int t=0;t<trials;){
        Allocation chain(pool.sample(p,h,rng),history,belief);
        int batch=std::min(5,trials-t);
        for(int b=0;b<batch;++b,++t){
            chain.shuffle(history,belief,rng,b==0?pool.n:(remaining>60?18:12),.62f);
            float root=0;
            for(int j=0;j<count;++j){
                int gain=play(chain.world,row.options[j],actor);
                row.net[j]+=gain;
                row.wins[j]+=gain>0;
                float utility=gain+(gain>0?1:-1);
                if(!j)root=utility;
                d2[j]+=(utility-root)*(utility-root);
            }
        }
    }
    float top=0;
    for(int j=1;j<count;++j){
        float gain=(row.net[j]-row.net[0]+2*(row.wins[j]-row.wins[0]))/float(trials);
        float se=std::sqrt(std::max(0.f,d2[j]/trials-gain*gain)/trials);
        float advantage=gain+.24f*(q[keep[j]]-q[best])-.015f*(score[best]-score[keep[j]])-.24f*se-.02f;
        if(advantage>top){top=advantage;row.teacher=j;}
    }
    saved=true;simulations+=count*trials;
    return keep[row.teacher];
}
}

extern "C" int record_bytes(){return sizeof(student::Record);}

extern "C" int teaching(const Model *actor,const float *belief,const ReturnModel *critic,
                         uint64_t seed,int deals,int budget,student::Record *out,int *stats) {
    if(budget<4||budget>20)return -1;
    int n=0;
    for(int d=0;d<deals;++d){
        Random rng{seed+uint64_t(d)};
        Table t;t.deal(rng,2+rng.pick(13));
        Log history;
        student::Recent recent;
        int rows=0;
        while(t.pub.finished<3){
            auto &p=t.pub;
            const Hand &h=t.hands[p.seat];
            if(p.finished==2 && (p.order[0]^p.order[1])==2)break;
            List moves;Generator(h,p.level,p.target).fill(moves);
            Scores base;
            int chosen=base.eval(moves,*actor,p,h);
            if(base.n>1 && rows<96 && rng.pick(5)!=0){
                bool saved=false;
                chosen=annotate(p,h,recent,history,*actor,belief,*critic,moves,base,rng,
                                budget,out[n],saved,stats[0]);
                if(saved){
                    ++rows;
                    auto &r=out[n++];
                    stats[1]+=r.teacher!=0;stats[2]+=r.n;
                    stats[3+p.finished]++;
                }
            }
            auto m=moves.a[chosen];
            history.record(p,m);recent.record(p,m);
            t.play(m);
        }
    }
    return n;
}
