#pragma once
#include "belief.hpp"

namespace gd {
// Candidate afterstate plus information shared by all choices, including pass.
constexpr int INPUTS=160;
struct Row { float x[INPUTS]; };
inline Row describe(const Public &p,const Hand &h,const List &moves,const Scores &scores,int i){
    Row row{};
    float *x=row.x;
    std::copy_n(scores.feat[i].x,D,x);
    const Move &m=moves.a[i];
    int s=p.seat,l=p.level,ally=s^2,k=m.kind;
    Hand left=h;
    left.play(m,l);
    Shape a=profile(left,l);
    auto high=m.high(l);
    x[64]=scores.logit[i]*.05f;
    x[65]=scores.feat[i].prior*.2f;
    x[66]=p.finished*.5f;
    x[67]=p.finished && !((p.order[0]^s)&1);
    x[68]=p.target.high(l)/17.f;x[69]=p.target.tier()/7.f;
    x[70]=p.leader==ally;
    x[71]=p.leader==((s+3)&3);
    x[72]=p.passes*.5f;
    x[73]=p.target.kind && p.passes+1==4-p.finished-(p.counts[p.leader]>0);
    for(int j=0;j<4;++j){
        int who=(s+j)&3,n=p.counts[who];
        x[74+j]=n/27.f;
        x[78+j]=n==1;x[82+j]=n==2;x[86+j]=n>0&&n<=5;
        int above=0;
        for(int r=2;r<=16;++r)if(power(r,l)>=14)above+=p.shown[who][r];
        x[90+j]=above*.25f;
    }
    x[94]=p.target.kind&&p.counts[p.leader]==0;
    x[95]=!p.counts[ally];
    x[96]=left.size/27.f;x[97]=a.rounds*.125f;x[98]=a.burden*.15f;
    x[99]=a.controls*.25f;x[100]=a.powerSum*.2f;
    x[101]=a.bombs*.5f;x[102]=a.strong;x[103]=left.wild;
    x[104]=a.small*.3f;x[105]=a.loose*.2f;x[106]=a.pairs*.25f;
    x[107]=a.triples*.33f;x[108]=a.sequences*.5f;
    x[109]=a.last;x[110]=a.rounds<=a.bombs+1;x[111]=a.rounds==a.bombs;
    x[112+p.target.kind]=1;
    int stronger=0,weakest=18,maxSingle=0,maxPair=0,maxBomb=0;
    int possible=0,unseen=0,jokers=0;
    for(int r=2;r<=16;++r){
        int v=power(r,l),n=left.n[r];
        int count=(r<15?8:2)-h.n[r]-(r==l?h.wild:0);
        for(int j=0;j<4;++j)count-=p.shown[j][r];
        if(n){
            if(n==1)maxSingle=std::max(maxSingle,v);
            if(n==2)maxPair=std::max(maxPair,v);
            if(n>=4)maxBomb=std::max(maxBomb,n);
            if(n<4)weakest=std::min(weakest,v);
            if(v>high&&k>=SINGLE&&k<=TRIPLE&&n==k)stronger++;
        }
        if(v>high){
            possible+=count>=(k>=SINGLE&&k<=TRIPLE?k:1);
            unseen+=count;
        }
        if(v>=16)jokers+=count;
    }
    x[123]=stronger*.3f;x[124]=weakest/17.f;
    x[125]=maxSingle/17.f;x[126]=maxPair/17.f;x[127]=maxBomb*.2f;
    x[128]=possible*.1f;x[129]=unseen*.02f;x[130]=jokers*.25f;
    x[131]=left.n[15]*.5f;x[132]=left.n[16]*.5f;x[133]=left.n[l]*.25f;
    x[134]=left.size<=6;x[135]=left.size<=10;
    x[136]=maxSingle>=15;x[137]=maxPair>=14;
    x[138]=(maxSingle>=15&&k==SINGLE);x[139]=(maxPair>=14&&k==PAIR);
    for(int j=1;j<=3;++j){
        int other=(s+j)&3;
        x[139+j]=p.counts[other]&&p.counts[other]<m.len;
        x[142+j]=p.pass[other][SINGLE]/16.f;
        x[145+j]=p.pass[other][PAIR]/16.f;
        x[148+j]=p.pass[other][HOUSE]/16.f;
        x[151+j]=p.pass[other][STRAIGHT]/16.f;
    }
    x[155]=m.len&&m.len==h.n[m.rank];
    x[156]=m.kind==BOMB&&m.len>=5;
    x[157]=p.counts[(s+1)&3]<=2&&p.counts[(s+1)&3]>0;
    x[158]=p.counts[(s+3)&3]<=2&&p.counts[(s+3)&3]>0;
    x[159]=!p.target.kind;
    return row;
}
} // namespace gd
