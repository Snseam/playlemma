#pragma once
#include "shared.hpp"
namespace ten {
constexpr int DIMS=432;
struct Input {float x[DIMS]={};};

// Static upper bounds from the physical cards still outside the acting hand.
// No proposed deal and no test of a continuation enters these features.
struct Outside {
    int total=0,wild=0,n[17]={};
    unsigned suits[4]={};
    int maximum=0,highPair=0,highTriple=0;
    explicit Outside(const Public &p,const Hand &h){
        wild=2-p.used[4*p.level+1]-h.wild;
        for(int c=8;c<=64;++c)if(c!=4*p.level+1&&(c<=60||c==64)){
            int k=2-p.used[c]-h.f[c];
            n[c/4]+=k;total+=k;
            if(k&&c<60)suits[c%4]|=1u<<(c/4);
        }
        total+=wild;
        for(int r=2;r<=16;++r){
            int v=power(r,p.level),count=n[r]+(r<=14?wild:0);
            if(n[r]||(r==p.level&&wild))maximum=std::max(maximum,v);
            if(count>=2)highPair=std::max(highPair,v);
            if(count>=3)highTriple=std::max(highTriple,v);
        }
    }
};

inline void shape(float *x,const Hand &left,const Move &m,int level,const Outside &o){
    int low=18,high=0,weak=0,big=0;
    int distinct=0,singles=0,pairs=0,trips=0,poor=0;
    unsigned ranks=0,isolated=0,links=0,possible=0;
    for(int r=2;r<=16;++r){
        int n=left.n[r];
        if(!n)continue;
        ++distinct;
        if(r<=14)ranks|=1u<<r;
        int v=power(r,level);
        if(n==1){++singles;isolated|=1u<<r;}
        if(n==2)++pairs;
        if(n==3)++trips;
        if(n>=4){big=std::max(big,n);continue;}
        low=std::min(low,v);
        high=std::max(high,v);
        int cap=n==1?o.maximum:n==2?o.highPair:o.highTriple;
        if(v<cap){
            ++weak;
            if(v<11)++poor;
        }
        if(n<4&&r<=14&&n+left.wild>=4)++possible;
        if(v>=cap)x[22+n]+=.4f;
        if(n==1&&v<=8)x[26]+=.25f;
    }
    int flushes=0;
    for(int e=5;e<=14;++e){
        unsigned mask=run(e,5);
        if(pop(mask&ranks)+left.wild>=5)links|=mask;
        for(int s=0;s<4;++s)flushes+=pop(mask&left.suit[s])+left.wild>=5;
    }
    int free=pop(isolated&~links);
    x[0]=distinct*.1f;x[1]=low/17.f;x[2]=high/17.f;
    x[3]=weak*.2f;x[4]=poor*.25f;
    x[5]=big/8.f;x[6]=singles*.15f;x[7]=pairs*.25f;x[8]=trips*.33f;
    x[9]=possible*.33f;x[10]=flushes*.25f;
    x[11]=free*.2f;x[12]=pop(isolated&links)*.25f;
    x[13]=distinct<=2;x[14]=weak==0;x[15]=weak==1;
    x[16]=free==0;x[17]=poor==0;
    x[18]=left.size<=2&&weak==0;x[19]=left.size<=3&&low>=14;
    x[20]=high>=o.maximum;x[21]=m.kind==SINGLE&&high>=o.maximum;
    x[22]=m.kind==PAIR&&high>=o.highPair;
    x[27]=m.kind==PAIR&&free==0;
    x[28]=(pairs>trips);x[29]=pairs&&trips;
    x[30]=m.len>=4&&m.kind<BOMB;x[31]=left.wild&&possible>0;
}

inline Input encode(const Public &p,const Hand &hand,const Recent &trail,
                    const Outside &o,const Choices &v,int choice){
    Input row;
    float *x=row.x;
    std::copy_n(v.features[choice].x,288,x);
    auto &m=v[choice];
    auto &t=m.kind?m:p.target;
    const int level=p.level,s=p.seat,k=t.kind,high=t.high(level);
    Hand left=hand;
    left.play(m,level);
    double max=v.score[v.best],d=max-v.score[choice],runner=-100,pass=-100;
    for(int i=0;i<v.n;++i){
        if(i!=v.best)runner=std::max(runner,v.score[i]);
        if(!v[i].kind)pass=v.score[i];
    }
    x[288]=v.score[choice]*.25;x[289]=max*.25;x[290]=std::min(5.,d)*.5;
    x[291]=v.best==choice;x[292]=std::min(4.,max-runner)*.5;
    x[293]=v.n/8.f;x[294]=pass>-99;x[295]=std::min(4.,max-pass)*.5;
    x[296]=v[v.best].kind>=BOMB;x[297]=v[v.best].kind==PASS;
    x[298]=v[v.best].len*.2f;x[299]=v[v.best].high(level)/17.f;
    x[300]=v[v.best].kind==k;x[301]=v[v.best].kind==SINGLE;
    x[302]=v[v.best].kind==PAIR;x[303]=m.kind&&m.len==v[v.best].len;
    shape(x+304,left,m,level,o);

    int marks=0,ng=0,powerful=0,flushes=0,largest=0,least=20;
    int need=k==HOUSE?3:k;
    bool standard=false,bomb=false;
    int strongest=0;
    for(int r=2;r<=16;++r){
        int a=o.n[r]+(r<15?o.wild:0),u=power(r,level);
        if(r<=14){
            largest=std::max(largest,a);
            if(a>=4){
                Move group{BOMB,byte(r),0,byte(a)};
                if(group.beats(t,level)){
                    ++powerful;
                    bomb=true;
                    int minimum=4;
                    for(;minimum<a;++minimum)
                        if(Move{BOMB,byte(r),0,byte(minimum)}.beats(t,level))break;
                    least=std::min(least,minimum);
                }
            }
        }
        if(u<=high)continue;
        marks+=o.n[r]+(r==level?o.wild:0);
        if(a>=need && need>=1&&need<=3){
            standard=true;++ng;
            strongest=std::max(strongest,a);
        }
    }
    if(k==SINGLE)standard=marks>0;
    if(k>=STRAIGHT&&k<=PLATE){
        int per=k-STRAIGHT+1,extent=per==1?5:6/per;
        for(int e=high+1;e<=14;++e){
            int missing=0;
            for(unsigned mask=run(e,extent);mask;mask&=mask-1)
                missing+=std::max(0,per-o.n[first(mask)]);
            if(missing<=o.wild){++ng;standard=true;}
        }
    }
    for(int j=0;j<4;++j)for(int e=5;e<=14;++e){
        if(pop(o.suits[j]&run(e,5))+o.wild<5)continue;
        if(Move{FLUSH,byte(e),0,5}.beats(t,level)){
            bomb=true;++flushes;least=std::min(least,5);
        }
    }
    if(o.n[15]+o.n[16]==4&&k!=KINGS){bomb=true;least=std::min(least,4);}
    x[336]=marks*.04f;x[337]=ng*.12f;x[338]=powerful*.1f;x[339]=flushes*.04f;
    x[340]=largest*.125f;x[341]=strongest*.125f;
    x[342]=standard;x[343]=bomb;x[344]=!standard&&!bomb;
    x[345]=least<=4;x[346]=least==5;x[347]=least>=6&&bomb;
    x[348]=o.maximum/17.f;x[349]=o.highPair/17.f;x[350]=o.highTriple/17.f;
    x[351]=o.wild==0;x[352]=o.total/81.f;
    x[353]=high/17.f;x[354]=t.len/8.f;x[355]=t.tier()/10.f;
    x[356]=(o.maximum-high)/17.f;x[357]=(o.highPair-high)/17.f;
    x[358]=m.kind&&x[109]&&!standard&&!bomb;
    x[359]=m.kind&&x[109]&&!standard;
    x[360]=p.leader==(s^2)&&p.counts[s^2]==0;
    x[361]=p.leader<4&&p.counts[p.leader]==0&&p.leader!=(s^2);
    x[362]=m.kind&&m.kind>=BOMB&&p.leader==(s^2);
    x[363]=!m.kind&&x[179];x[364]=!m.kind&&p.leader!=(s^2);
    x[365]=p.finished==1&&p.order[0]==(s^2);
    x[366]=p.finished==1&&p.order[0]!=(s^2);
    x[367]=p.finished==2;
    int firstLive=0;
    for(int j=1;j<=3;++j){
        int seat=(s+j)&3,count=p.counts[seat];
        if(!count)continue;
        if(!firstLive)firstLive=seat+1;
        float *z=x+368+20*(j-1);
        z[0]=count==1;z[1]=count==2;z[2]=count==t.len;
        z[3]=count<t.len;z[4]=count<least;z[5]=count==o.total;
        z[6]=standard&&count>=t.len;z[7]=bomb&&count>=least;
        z[8]=(z[6]||z[7])&&count==t.len;
        z[9]=firstLive==seat+1;
        z[10]=p.leader==seat;
        z[11]=p.lastLead[seat]==SINGLE;
        z[12]=p.lastLead[seat]==PAIR;
        z[13]=p.lastLead[seat]>=BOMB;
        z[14]=p.shown[seat][level]*.25f;
        z[15]=(p.shown[seat][15]+p.shown[seat][16])*.5f;
        int age=0;
        for(auto e:trail.last){
            ++age;
            if(e.seat!=seat||(!e.kind&&!e.against))continue;
            float w=1.f/(1+.08f*age);
            if(!e.kind){
                if((e.ledBy^seat)==2)z[16]+=w*.33f;
                else if(e.against==k)z[17]=std::max(z[17],w*(high-e.required)/10.f);
            }else{
                if(e.against&&(e.ledBy^seat)==2)z[18]+=w*.5f;
                if(!e.against&&e.length==t.len)z[19]=std::max(w,z[19]);
            }
        }
    }
    bool threat=false,canCut=false;
    for(int j=0;j<3;j+=2){
        float *z=x+368+20*j;
        threat|=bool(z[8]);
        canCut|=z[6]||z[7];
    }
    x[428]=threat;x[429]=canCut;x[430]=!canCut&&m.kind&&x[109];
    x[431]=!x[408+6]&&!x[408+7]&&x[388+8]&&m.kind;
    return row;
}
} // namespace ten
