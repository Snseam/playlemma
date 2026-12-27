#pragma once
#include "cards.hpp"

namespace gd {
// Potential for the hand left after a concrete play. Lower burden is better.
// These are features and an initial bias, not probabilities or optimal bounds.
struct Shape {
    float burden=0, controls=0, powerSum=0;
    int bombs=0, rounds=0, loose=0, pairs=0, triples=0, sequences=0, small=0;
    int strong=0;
    bool last=false;
};
inline bool one(const Hand &h){
    int sz=h.size;
    if(sz<=1)return sz==1;
    unsigned m=0;
    int mx=0;
    for(int r=2;r<=16;++r)if(h.n[r]){
        int a=h.n[r];mx=std::max(mx,a);m|=1u<<r;
    }
    if(h.n[15]+h.n[16]==4&&sz==4)return true;
    if(pop(m)<=1 && (m<(1u<<15)||!h.wild))return true;
    if(sz==5&&pop(m)==2&&mx<=3){
        if(m<(1u<<15))return true;
        if((h.n[15]==2||h.n[16]==2) && (m&0x7ffcu))return true;
    }
    if(m>=1u<<15)return false;
    if(sz==5 && mx==1) {
        for(int e=5;e<=14;++e)if((m&~run(e,5))==0)return true;
    }
    if(sz==6 && mx<=3) {
        if(mx<=2)for(int e=3;e<=14;++e)if((m&~run(e,3))==0)return true;
        for(int e=2;e<=14;++e)if((m&~run(e,2))==0)return true;
    }
    return false;
}
inline Shape profile(const Hand &h,int l){
    Shape z;
    if(!h.size)return z;
    int w=h.wild;
    byte n[17];std::memcpy(n,h.n,sizeof n);
    if(h.size<=10)z.last=one(h);
    auto reserve=[&](int p,int k){
        ++z.bombs; ++z.rounds;
        z.strong+=k>=6;
        z.controls+=1.0f;
        z.burden-=.65f+.018f*p+.12f*(k-4);
    };
    if(n[15]+n[16]==4){reserve(17,10);n[15]=n[16]=0;}
    for(int r=2;r<=14;++r)if(n[r]>=4){
        reserve(power(r,l),n[r]);n[r]=0;
    }
    // Do not count the same natural card in two different bombs.
    if(h.size>=5){
        unsigned have=0;
        for(int r=2;r<=14;++r)have|=unsigned(n[r]>0)<<r;
        for(int need=0;need<=std::min(w,1);++need){
            for(int s=0;s<4&&need<=w;++s){
                unsigned avail=h.suit[s]&have;
                if(pop(avail)+need<5 || (!need&&!sequence(avail,5)))continue;
                for(int e=14;e>=5&&need<=w;--e){
                    unsigned match=avail&run(e,5);
                    if(pop(match)!=5-need)continue;
                    w-=need;reserve(e,6);avail&=~match;
                    for(;match;match&=match-1){
                        int r=first(match);
                        if(!--n[r])have&=~(1u<<r);
                    }
                }
            }
        }
    }
    // Spend flexible cards first on triples, then on a pair.
    for(int k=3;k>=2&&w>=4-k;--k)for(int r=2;r<=14&&w>=4-k;++r){
        if(n[r]==k){reserve(power(r,l),4);n[r]=0;w-=4-k;}
    }
    if(h.size>=5){
        // Greedy straight cover, prioritising weak singletons.
        unsigned m=0,single=0;
        for(int r=2;r<=14;++r)if(n[r]){
            m|=1u<<r;single|=unsigned(n[r]==1)<<r;
        }
        if(sequence(m,5))for(int e=5;e<=14;++e){
            unsigned a=run(e,5);
            if((a&m)!=a || pop(a&single)<3)continue;
            ++z.sequences;++z.rounds;z.burden+=.79f-.025f*e;
            for(;a;a&=a-1){
                int r=first(a);--n[r];
                if(!n[r])m&=~(1u<<r);
                else if(n[r]==1)single|=1u<<r;
            }
        }
    }
    unsigned pairs=0,trips=0;
    float paircost[16];int np=0;
    for(int r=2;r<=16;++r) if(n[r]){
        int v=power(r,l);
        float strength=std::max(0,v-9)*.07f+std::max(0,v-13)*.12f;
        z.powerSum+=strength*n[r];
        ++z.rounds;
        if(n[r]==1){
            z.loose++; z.small+=v<11;
            z.burden+=1.27f-.026f*v-strength;
            z.controls+=v>=15?.5f:0;
        }else if(n[r]==2){
            ++z.pairs; pairs|=1u<<r;
            float cost=1.16f-.035f*v-strength*.99f;
            z.burden+=cost;paircost[np++]=cost;
            z.controls+=v>=14?.6f:0;
        }else{
            ++z.triples;trips|=1u<<r;
            z.burden+=.94f-.035f*v-.75f*strength;
            z.controls+=v>=13?.6f:0;
        }
    }
    int houses=std::min(z.triples,np);
    for(int i=0;i<houses;++i){
        int p=i;
        for(int j=i+1;j<np;++j)if(paircost[j]>paircost[p])p=j;
        std::swap(paircost[p],paircost[i]);
        z.burden-=std::max(0.f,paircost[i]);--z.rounds;
    }
    if(np-houses>=2 && sequence(pairs&0x7ffcu,3)){
        z.burden-=houses?.55f:1.08f;z.rounds-=houses?1:2;z.sequences++;
    }
    if(z.triples>houses && sequence(trips,2)){
        z.burden-=.54f;--z.rounds;z.sequences++;
    }
    if(w){z.burden-=.59f*w;z.controls+=.60f*w;z.powerSum+=w;}
    if(z.last){z.rounds=1;z.burden=std::min(.53f,z.burden);}
    z.rounds=std::max(z.rounds,1);
    return z;
}

constexpr int D=64,H=16;
struct Feature { float x[D]; float prior; };
struct Situation {
    const Public &p;
    const Hand &h;
    int l,s,next,mate,prev,n,ally,foe,e1,e2,t;
    bool lead,friendly;
    Shape base;
    int higher[18]={},maybePair[18]={};
    Situation(const Public &pos,const Hand &hand):p(pos),h(hand){
        l=p.level;s=p.seat;next=(s+1)&3;mate=s^2;prev=(s+3)&3;
        n=h.size;ally=p.counts[mate];e1=p.counts[next];e2=p.counts[prev];
        foe=std::min(e1?e1:30,e2?e2:30);
        t=p.target.high(l);lead=!p.target.kind;friendly=p.leader==mate;
        base=profile(h,l);
        for(int r=2;r<=16;++r){
            int rem=r>=15?2:8;
            for(int c=4*r;c<4*r+(r>=15?1:4);++c)rem-=p.used[c];
            rem-=h.n[r]+(r==l?h.wild:0);
            int v=power(r,l);
            higher[v-1]=rem;maybePair[v-1]=rem>=2;
        }
        for(int i=15;i>=1;--i){higher[i]+=higher[i+1];maybePair[i]+=maybePair[i+1];}
    }
    Feature encode(Move m)const {
        Feature f{};
        if(!m.kind)return f;
        int v=m.high(l),k=m.kind;
        Hand left=h; left.play(m,l);
        Shape a=profile(left,l);
        float progress=base.burden-a.burden;
        float saved=a.bombs-base.bombs;
        float delta=base.rounds-a.rounds;
        float r=v/17.f;
        bool bomb=k>=BOMB;
        int wilds=h.wild-left.wild;
        bool close=a.rounds-a.bombs<=1;
        bool high=k==SINGLE?!higher[v]:k==PAIR?!maybePair[v]:bomb||v>=14;
        bool outSoon=foe<=5;
        float danger=std::max(0,9-foe)/8.f;
        float initiative=std::max(0,6-base.rounds+base.bombs)/5.f;
        float urgency=std::max(0,8-ally)/8.f;
        float pr=std::clamp(progress,-3.f,3.f);
        float winBack=high?1.f:(bomb?1.f:std::max(0.f,(v-8)/8.f));
        float block=(e1==m.len)+(e2==m.len);
        float cost=std::clamp(delta,-2.f,2.f);
        float passTax=friendly?(t>=12||ally<=5?5.f:2.55f):0;
        float limit=bomb? (lead?3.f:1.15f) : 0;
        // This prior bootstraps self-play. Learned logits can overturn it.
        float prior=3.2f*pr+.40f*cost+.25f*m.len-1.05f*wilds+
            .9f*saved+.8f*(winBack-r)-passTax-limit;
        if(lead)prior-=1.1f*r;
        else if(!friendly)prior+=.72f+danger*2.4f*winBack;
        if(bomb&&!lead&&!friendly)prior+=1.7f*danger+1.8f*initiative;
        if(a.last)prior+=1.1f+2.f*winBack;
        if(close&&a.bombs && !lead && !friendly)prior+=.85f;
        if(lead&&ally==m.len&&ally<=2)prior+=2.3f;
        if(!friendly)prior-=block*(1.8f-1.6f*winBack);
        if(friendly&&bomb)prior-=2.2f;
        f.prior=prior;
        float *x=f.x;
        x[0]=1;x[1]=lead;x[2]=friendly;x[3]=n/27.f;x[4]=ally/27.f;
        x[5]=e1/27.f;x[6]=e2/27.f;x[7]=foe/27.f;
        x[8]=danger;x[9]=urgency;x[10]=initiative;x[11]=!ally;
        x[12]=p.finished>0;x[13]=p.finished && !((p.order[0]^s)&1);
        x[14]=p.passes*.5f;x[15]=t/17.f;
        x[16]=base.burden*.16f;x[17]=base.rounds*.12f;x[18]=base.bombs*.5f;
        x[19]=a.bombs*.5f;x[20]=a.rounds*.12f;x[21]=a.burden*.16f;
        x[22]=base.loose*.2f;x[23]=base.small*.3f;
        x[24]=pr;x[25]=cost;x[26]=saved;x[27]=a.last;x[28]=close;
        x[29]=a.bombs>=a.rounds;x[30]=a.controls*.33f;
        x[31]=base.controls-a.controls;x[32]=a.powerSum*.2f;
        x[33]=base.powerSum-a.powerSum;x[34]=r;x[35]=high;
        x[36]=m.len*.2f;x[37]=wilds;x[38]=bomb;x[39]=m.tier()*.16f;
        x[40]=k==SINGLE;x[41]=k==PAIR;x[42]=k==TRIPLE;
        x[43]=k==HOUSE;x[44]=k==STRAIGHT;x[45]=k==PAIRS||k==PLATE;
        x[46]=k==FLUSH;x[47]=outSoon;
        x[48]=e1==m.len;x[49]=e2==m.len;x[50]=ally==m.len;
        x[51]=p.pass[next][k]/15.f;x[52]=p.pass[mate][k]/15.f;
        x[53]=p.pass[prev][k]/15.f;x[54]=p.lastLead[mate]==k;
        x[55]=k==HOUSE?power(m.pair,l)/17.f:0.f;
        x[56]=base.loose-a.loose;x[57]=base.small-a.small;
        x[58]=base.pairs-a.pairs;x[59]=base.triples-a.triples;
        x[60]=base.sequences-a.sequences;
        x[61]=m.kind==SINGLE?higher[v]*.02f:maybePair[v]*.1f;
        x[62]=v>=15;x[63]=friendly&&ally<=4;
        return f;
    }
};
struct Model{
    float matrix[D][H],head[H],linear[D];
    void add(const Model &b,float weight){
        for(int i=0;i<D;++i){
            for(int j=0;j<H;++j)matrix[i][j]+=weight*b.matrix[i][j];
            linear[i]+=weight*b.linear[i];
        }
        for(int j=0;j<H;++j)head[j]+=weight*b.head[j];
    }
    float eval(const Feature &f,float *z) const {
        float q=f.prior;
        std::fill(z,z+H,0.f);
        for(int i=0;i<D;++i){
            const float x=f.x[i]; if(!x)continue;
            q+=linear[i]*x;
            for(int j=0;j<H;++j)z[j]+=matrix[i][j]*x;
        }
        for(int j=0;j<H;++j){
            z[j]=std::max(z[j],0.f);
            q+=head[j]*z[j];
        }
        return q;
    }
};
static_assert(sizeof(Model)==(D*H+H+D)*sizeof(float));
struct Scores {
    int n=0,imax=0;
    Feature feat[512];float logit[512],z[512][H];
    int eval(const List &moves,const Model &model,const Public &p,const Hand &h){
        n=moves.count;
        imax=0;
        if(n==1)return 0;
        for(int i=0;i<n;++i)if(moves.a[i].len==h.size){n=1;return imax=i;}
        Situation state(p,h);
        for(int i=0;i<n;++i){
            feat[i]=state.encode(moves.a[i]);
            logit[i]=model.eval(feat[i],z[i]);
            if(logit[i]>logit[imax])imax=i;
        }
        return imax;
    }
    int draw(const Model &model,Random &rng,Model &gradient,float temperature){
        if(n<=1)return imax;
        float norm=0,weights[512];
        for(int i=0;i<n;++i){
            weights[i]=std::exp((logit[i]-logit[imax])/temperature);
            norm+=weights[i];
        }
        float dart=rng.uniform()*norm;
        int selected=0;
        while(selected+1<n && (dart-=weights[selected])>=0)++selected;
        for(int i=0;i<n;++i){
            float g=((i==selected)-weights[i]/norm)/temperature;
            if(std::abs(g)<.00001f)continue;
            float dz[H];
            for(int j=0;j<H;++j){
                dz[j]=z[i][j]>0?g*model.head[j]:0;
                gradient.head[j]+=g*z[i][j];
            }
            for(int k=0;k<D;++k){
                float v=feat[i].x[k]; if(!v)continue;
                gradient.linear[k]+=v*g;
                for(int j=0;j<H;++j)gradient.matrix[k][j]+=v*dz[j];
            }
        }
        return selected;
    }
};
} // namespace gd
