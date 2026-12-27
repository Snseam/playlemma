#pragma once
#include "records.hpp"
#include "../v8/value.hpp"

namespace student {
constexpr int F=288;
struct Features {float x[F]={};};

// Hypergeometric tail with small marked set. For a large set of high singles
// only the complement (no marked card) is needed.
inline float chance(int total,int marked,int draw,int need){
    if(draw<need || marked<need)return 0;
    if(draw+marked-total>=need)return 1;
    if(need==1){
        double zero=1;
        if(draw>marked)std::swap(draw,marked);
        for(int j=0;j<draw;++j)zero*=double(total-marked-j)/(total-j);
        return 1-zero;
    }
    double mass[11]={1};
    for(int j=0;j<marked;++j){
        for(int i=j+1;i>=0;--i){
            double p=mass[i]*(total-j-draw+i);
            if(i)p+=mass[i-1]*(draw-i+1);
            mass[i]=p/(total-j);
        }
    }
    double y=0;
    for(int i=need;i<=marked;++i)y+=mass[i];
    return std::clamp(y,0.,1.);
}

// Public rank inventory and seat evidence. No allocation of cards to seats.
struct Context {
    const Public &p;
    const Hand &h;
    const Recent &recent;
    int l,s,unseen=0,wild,n[17]={},higher[18]={},pairs[18]={},triples[18]={};
    float atLeast[3][11][5]={};
    int first=0,alive=0;
    Context(const Public &pos,const Hand &hand,const Recent &trail)
        :p(pos),h(hand),recent(trail),l(p.level),s(p.seat){
        wild=2-p.used[4*l+1]-h.wild;
        for(int j=1;j<=3;++j)if(p.counts[(s+j)&3]){
            if(!first)first=j;
            ++alive;
        }
        for(int r=2;r<=16;++r){
            n[r]=(r>=15?2:8)-h.n[r]-(r==l?h.wild+wild:0);
            for(int j=0;j<4;++j)n[r]-=p.shown[j][r];
            int v=power(r,l),any=n[r]+(r<15?wild:0);
            higher[v-1]=n[r]+(r==l?wild:0);
            pairs[v-1]=any>=2;triples[v-1]=any>=3;
            unseen+=n[r];
        }
        unseen+=wild;
        for(int j=15;j>=1;--j){
            higher[j]+=higher[j+1];pairs[j]+=pairs[j+1];triples[j]+=triples[j+1];
        }
        for(int j=0;j<3;++j){
            int draw=p.counts[(s+j+1)&3];
            for(int a=2;a<=std::min(unseen,10);++a)
                for(int b=2;b<=std::min(a,4);++b)atLeast[j][a][b]=chance(unseen,a,draw,b);
        }
    }

    Features encode(const List &moves,const Scores &scores,int idx,
                    const Row &basic,float q,float delta,bool top)const{
        const Move &m=moves.a[idx],&target=m.kind?m:p.target;
        int kind=target.kind,v=target.high(l),width=target.len;
        int leader=m.kind?s:p.leader;
        int required=kind==HOUSE?3:kind;
        Hand left=h;
        left.play(m,l);
        Features a;
        float *x=a.x;
        std::copy_n(basic.x,160,x);
        x[160]=q*.25f;x[161]=std::clamp(delta*.1f,-3.f,0.f);x[162]=top;
        x[163]=unseen/81.f;x[164]=wild*.5f;
        x[165]=!m.kind;x[166]=p.finished==2;
        x[167]=higher[v]==0;x[168]=pairs[v]==0;x[169]=triples[v]==0;
        x[170]=higher[v]*.045f;x[171]=pairs[v]*.15f;
        x[172]=kind==KINGS;x[173]=m.kind==BOMB&&m.len>=6;
        x[174]=kind==SINGLE && !higher[v];
        x[175]=kind==PAIR && !pairs[v];
        x[176]=(kind==TRIPLE||kind==HOUSE)&&!triples[v];
        x[177]=m.kind && m.rank==l;
        x[178]=!m.kind&&p.counts[leader]==0;
        x[179]=!m.kind&&p.passes+1==alive+1-int(p.counts[leader]>0);
        x[180]=!m.kind&&((leader^s)==2);
        x[181]=first==2;x[182]=first==3;
        x[183]=left.size==1;x[184]=left.size==2;
        x[185]=left.size==3;x[186]=left.size==4;
        x[187]=left.size==5;x[188]=left.size==6;
        x[189]=(h.wild==2);x[190]=(left.wild==2);
        x[191]=std::clamp(scores.logit[idx]*.1f,-2.f,2.f);
        // Static shape of the remaining cards. No continuation is evaluated.
        unsigned sets[4]={};
        int biggest=0,best=0,low=18,maxLen=0;
        for(int r=2;r<=16;++r){
            int k=left.n[r],u=power(r,l);
            if(!k)continue;
            if(r<=14)for(int j=1;j<=std::min(k,3);++j)sets[j]|=1u<<r;
            if(k<=3){
                x[191+k]+=(u<10)*.3f;
                x[194+k]+=(u>=14)*.5f;
                bool control=k==1?!higher[u]:k==2?!pairs[u]:!triples[u];
                x[197+k]+=.5f*control;
                x[200+k]+=.25f*!control;
                x[203+k]+=control&&kind==k;
                if(!control)low=std::min(low,u);
            }else{
                maxLen=std::max(maxLen,k);
                x[207]+=.5f;
            }
            if(u>v && k==required)x[208]+=.33f;
            if(u>v && k>=required)x[209]+=.25f;
            if(k+left.wild>=4&&r<=14)x[210]+=.33f;
            biggest=std::max(biggest,u);
            if(k>=2)best=std::max(best,u);
        }
        x[211]=biggest/17.f;x[212]=low==18;x[213]=best/17.f;
        x[214]=maxLen>=5;x[215]=maxLen>=6;
        x[216]=sequence(sets[1],5);x[217]=sequence(sets[2],3);
        x[218]=sequence(sets[3],2);
        x[219]=kind==SINGLE&&higher[biggest]==0&&biggest>v;
        x[220]=kind==PAIR&&pairs[best]==0&&best>v;
        x[221]=left.n[16]==2;x[222]=left.n[15]==2;
        x[223]=m.kind&&left.n[m.rank]>0;
        x[224]=m.kind==HOUSE&&left.n[m.pair]>0;
        x[225]=kind==SINGLE && width==left.size;
        x[226]=kind==PAIR && width==left.size;
        x[227]=higher[v]/float(unseen);
        float noResponse=1.f,noBomb=1.f;
        for(int j=0;j<3;++j){
            int seat=(s+j+1)&3;
            int count=p.counts[seat];
            float *z=x+228+18*j;
            if(!count)continue;
            z[0]=count==width;z[1]=count==3;z[2]=count==4;z[3]=count==5;
            z[4]=count==6;z[5]=count>width&&count<=width+2;
            z[6]=p.lastLead[seat]==kind;
            z[7]=p.pass[seat][kind]/16.f;
            float fail=1,bomb=1;
            for(int r=2;r<=16;++r){
                int avail=n[r]+(r<15?wild:0);
                if(required>=2 && required<=3 && power(r,l)>v)
                    fail*=1-atLeast[j][avail][required];
                if(r<15)bomb*=1-atLeast[j][avail][4];
            }
            // For several possible ranks these are correlated opportunity
            // features, not calibrated probabilities of playing a response.
            if(kind==SINGLE)fail=1-chance(unseen,higher[v],count,1);
            z[8]=count>=width?1-fail:0;
            z[9]=1-bomb;
            z[10]=z[8]*z[0];
            z[11]=((j+1)==first)*z[10];
            if(j!=1){
                noResponse*=1-z[8];
                noBomb*=bomb;
            }
            int age=0;
            for(auto e:recent.last){
                ++age;
                if(e.seat!=seat||(!e.kind&&!e.against))continue;
                float w=1.f/(1+.09f*age);
                if(!e.kind){
                    if(e.against==kind&&(seat^e.ledBy)!=2){
                        z[12]=std::max(z[12],w);
                        if(e.required<=v)z[13]=std::max(z[13],w);
                    }
                    z[14]+=w*.25f;
                }else{
                    if(e.kind==kind)z[15]=std::max(z[15],w);
                    if(e.kind>=BOMB)z[16]=std::max(z[16],w);
                    if(e.power>=14)z[17]+=w*.33f;
                }
            }
        }
        x[282]=noResponse;x[283]=noBomb;
        x[284]=noResponse*noBomb;
        x[285]=basic.x[109]*noResponse*noBomb;
        x[286]=basic.x[109]&&kind>=BOMB;
        x[287]=basic.x[109]&&kind< BOMB&&m.kind;
        return a;
    }
};
} // namespace student
