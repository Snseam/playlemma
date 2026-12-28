#include "shared.hpp"
#include "sample.hpp"

namespace {
using namespace ten;

// Diversity is fixed before dealing. Only the acting seat's hand is visible
// to each policy. The labeler below is the only extra consumer of other hands.
struct Lobby {
    int styles[4]={};
    int mode;
    Lobby(Random &rng,int suite){
        mode=suite>=0?suite:rng.pick(8);
        int a=rng.pick(4);
        if(mode>=4&&mode<=6)styles[a]=styles[a^2]=mode-3;
        if(mode==7){
            styles[a]=1;styles[a^2]=2;
            styles[(a+1)&3]=3;
        }
    }
};

int choose(const Choices &v,const Public &p,int style){
    if(!style||v.n==1)return v.best;
    int k=0;
    double best=-1e6;
    for(int i=0;i<v.n;++i){
        const Move &m=v[i];
        double score=v.score[i];
        bool mate=p.leader==(p.seat^2);
        if(style==1){ // takes the lead and spends more high cards
            if(m.kind&&p.target.kind&&!mate)score+=.24;
            if(m.kind>=BOMB)score+=.24;
            if(m.kind&&m.high(p.level)>=14)score+=.09;
        }else if(style==2){ // conservative, gives a leading teammate room
            if(m.kind>=BOMB)score-=.38;
            if(!m.kind&&mate)score+=.55;
            if(m.kind&&m.high(p.level)>=14)score-=.13;
            if(m.kind)score+=.045*m.len;
        }
        if(score>best){k=i;best=score;}
    }
    return k;
}

void facts(Label &z,const Table &t,const Move &m){
    // Joint 3-bit labels in downstream, partner, upstream order.
    const auto &p=t.pub;
    const Move &ref=m.kind?m:p.target;
    for(int j=0;j<3;++j){
        int other=(p.seat+j+1)&3;
        if(!p.counts[other])continue;
        List actions;
        Generator(t.hands[other],p.level,ref).fill(actions);
        for(int a=1;a<actions.count;++a){
            const auto &reply=actions.a[a];
            if(reply.kind>=BOMB)z.bomb|=1<<j;
            else z.regular|=1<<j;
            if(reply.len==p.counts[other])z.out|=1<<j;
        }
    }
}

void advance(Table &t,Recent &hist,Move move){
    hist.record(t.pub,move);
    t.play(move);
}
int initiative(const Public &p,int finished){
    if(p.finished!=finished)return p.order[finished];
    return !p.target.kind?p.seat:4;
}
void finish(Label &z,const Public &p,int seat){
    z.net=p.score(seat);
    z.rank=(p.order[0]+4-seat)&3;
}
bool resolved(const Public &p){
    return p.finished==3||(p.finished==2&&(p.order[0]^p.order[1])==2);
}

void branch(Label &label,Table t,Recent past,Move m,const Lobby &lobby,const Prior &prior){
    int root=t.pub.seat;
    while(true){
        int previous=t.pub.finished;
        advance(t,past,m);
        int held=initiative(t.pub,previous);
        if(label.control==4&&held!=4)label.control=(held+4-root)&3;
        if(resolved(t.pub))break;
        auto &p=t.pub;
        int style=lobby.styles[p.seat];
        const auto &h=t.hands[p.seat];
        if(style==3)m=decide(p,h,prior.first.actor);
        else {
            Choices v;v.read(prior,p,h,past);
            m=v[choose(v,p,style)];
        }
    }
    finish(label,t.pub,root);
}

int different(const Choices &v,int chosen,Random &rng){
    float temp=rng.pick(2)?.56f:1.9f;
    float mass=0;int pick=-1;
    for(int j=0;j<v.n;++j)if(j!=chosen){
        float w=.015f+std::exp(float(v.score[j]-v.score[v.best])/temp);
        mass+=w;if(rng.uniform()*mass<w)pick=j;
    }
    return pick;
}
}

extern "C" int row_size(){return sizeof(Example);}

extern "C" int collect(const Prior *prior,uint64_t seed,int deals,int suite,
                       Example *rows,int *counts){
    if(suite>7)return -1;
    int written=0;
    for(int d=0;d<deals;++d){
        Random rng{seed+uint64_t(d)};
        for(int i=0;i<8;++i)rng.bits();
        Lobby lobby(rng,suite);
        Table t;t.deal(rng,2+rng.pick(13));
        Recent recent;
        int start=written,pending=start;
        counts[lobby.mode]++;
        while(!resolved(t.pub)){
            auto &p=t.pub;
            const auto &h=t.hands[p.seat];
            int style=lobby.styles[p.seat];
            Move m;
            if(style==3)m=decide(p,h,prior->first.actor);
            else {
                Choices v;
                v.read(*prior,p,h,recent);
                int selected=choose(v,p,style);
                m=v[selected];
                if(v.n>1&&written-start<48){
                    int alt=different(v,selected,rng);
                    auto &row=rows[written++];
                    row={};
                    row.pub=p;row.recent=recent;
                    h.unpack(row.hand,p.level);
                    row.population=lobby.mode;
                    row.candidates[0]=selected;row.candidates[1]=alt;
                    facts(row.outcome[0],t,m);
                    facts(row.outcome[1],t,v[alt]);
                    branch(row.outcome[1],t,recent,v[alt],lobby,*prior);
                }
            }
            int prev=p.finished;
            advance(t,recent,m);
            int held=initiative(t.pub,prev);
            if(held!=4)for(;pending<written;++pending)
                rows[pending].outcome[0].control=(held+4-rows[pending].pub.seat)&3;
        }
        if(pending!=written)return -2;
        for(int j=start;j<written;++j){
            Example &r=rows[j];
            finish(r.outcome[0],t.pub,r.pub.seat);
            counts[8+lobby.mode]++;
            counts[16]+=r.outcome[0].net!=r.outcome[1].net;
            counts[17]+=r.outcome[0].net*r.outcome[1].net<0;
            counts[18]+=r.outcome[0].control!=r.outcome[1].control;
        }
    }
    return written;
}
