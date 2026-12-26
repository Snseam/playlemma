#pragma once
// Public observations only. Defining V10_EXTERNAL_RULES lets an existing native
// simulator supply the identical H / Move / Pass types and rule helpers.
#ifndef V10_EXTERNAL_RULES
#include "../challenge/rules.hpp"
#endif
#include <cstring>
#include <cmath>
#include <algorithm>
namespace v10 {
constexpr int RANKS=13,RANK_DIM=16,HISTORY_DIM=64,GLOBAL_DIM=32,ACTION_DIM=128,HISTORY_MAX=32;
inline int capacity(int r){return r<10?4:r==10?3:1;}
inline float nr(int r){return r<0?0.f:float(r)/12.f;}
struct Shape {int n=0,single=0,pair=0,triple=0,bomb=0,lo=-1,hi=-1;int longest[3]={},chains[3]={};};
inline Shape shape(H h){
    Shape z;int run[3]={};
    for(int r=0;r<13;r++){
        int c=cnt(h,r);z.n+=c;if(c){if(z.lo<0)z.lo=r;z.hi=r;}
        z.single+=c==1;z.pair+=c==2;z.triple+=c==3;z.bomb+=c==4;
        for(int q=1;q<=3;q++)if(r<12&&c>=q){run[q-1]++;z.longest[q-1]=std::max(z.longest[q-1],run[q-1]);}
        else{z.chains[q-1]+=run[q-1]>=(q==1?5:2);run[q-1]=0;}
    }return z;
}
inline void caps(H hand,H unseen,const int* actors,const Move* history,int n,int seat,int* cap){
    int later[13]={};int ours=sizeH(hand);
    for(int r=0;r<13;r++)cap[r]=cnt(unseen,r);
    for(int j=n-1;j>=0;j--){
        Move a=history[j];if(actors[j]==seat){ours+=a.n;continue;}
        if(!a.cards){
            if(!j||!history[j-1].cards)continue;Move target=history[j-1];
            for(int r=0;r<13;r++){
                if(target.kind==BOMB&&r<=target.rank)continue;
                int bound=3;if(r>target.rank&&(target.kind==SINGLE||target.kind==PAIR))bound=target.n-1;
                cap[r]=std::min(cap[r],bound-later[r]);
            }
        }else{
            if(ours==1&&a.kind==SINGLE)for(int r=a.rank+1;r<13;r++)cap[r]=0;
            for(int r=0;r<13;r++)later[r]+=cnt(a.cards,r);
        }
    }for(int r=0;r<13;r++)cap[r]=std::max(cap[r],0);
}
inline double absent_probability(int pool,int above,int enemy){
    if(!above)return 1.;if(pool-above<enemy||pool<enemy)return 0.;
    double p=1.;for(int i=0;i<enemy;i++)p*=double(pool-above-i)/(pool-i);return p;
}
inline Move canonical(Move m){
    m.k=!m.cards?0:m.kind==STRAIGHT?m.n:m.kind==PAIRS?m.n/2:m.kind==PLANE?std::max(2,m.n/5):1;return m;
}
inline H body(Move m){
    if(!m.cards)return 0;H h=0;
    int copies=m.kind==PAIR?2:m.kind==BOMB||m.kind==FOUR?4:m.kind==TRIPLE||m.kind==PLANE?3:1;
    int k=m.kind==STRAIGHT?m.n:m.kind==PAIRS?m.n/2:m.kind==PLANE?m.k:1;
    for(int j=0;j<k;j++){int r=m.rank-j;if(r<0)break;h+=std::min(copies,cnt(m.cards,r))*unit(r);}return h;
}
// Recent min(history_n,32) observations are written oldest first, without pad.
// pass16 is [our eight thresholds, opponent eight thresholds], 13 means none.
inline void encode(H hand,H unseen,int enemy,Move target,const int* pass16,const int* actors,
        const Move* history,int history_n,int seat,const Move* actions,int action_n,
        float* ranks,float* history_x,float* global_x,float* action_x){
    target=canonical(target);
    int t=std::min(history_n,HISTORY_MAX);
    std::memset(ranks,0,13*16*sizeof(float));if(t)std::memset(history_x,0,t*64*sizeof(float));
    std::memset(global_x,0,32*sizeof(float));if(action_n)std::memset(action_x,0,action_n*128*sizeof(float));
    int ownplayed[13]={},otherplayed[13]={},cap[13],initial[2]={sizeH(hand),enemy};
    for(int j=0;j<history_n;j++){
        int p=actors[j]==seat?0:1;initial[p]+=history[j].n;
        for(int r=0;r<13;r++)(p?otherplayed:ownplayed)[r]+=cnt(history[j].cards,r);
    }
    caps(hand,unseen,actors,history,history_n,seat,cap);
    Shape own=shape(hand),pool=shape(unseen);int anymine=0,anytheirs=0;
    for(int i=0;i<8;i++){anymine|=pass16[i]<13;anytheirs|=pass16[8+i]<13;}
    for(int r=0;r<13;r++){
        float* x=ranks+r*16;int h=cnt(hand,r),u=cnt(unseen,r);
        x[0]=capacity(r)/4.f;x[1]=nr(r);x[2]=r==12;x[3]=h/4.f;x[4]=u/4.f;
        x[5]=ownplayed[r]/4.f;x[6]=otherplayed[r]/4.f;x[7]=cnt(target.cards,r)/4.f;
        x[8]=cap[r]/4.f;x[9]=cap[r]>0;x[10]=pass16[SINGLE]<r;x[11]=pass16[8+SINGLE]<r;
        x[12]=pass16[8+PAIR]<r;x[13]=cap[r]>=4;x[14]=h==4;x[15]=own.hi==r;
    }
    int cumulative[2][13]={},left[2]={initial[0],initial[1]},banked[2]={},lastplayer=0;
    Move last={0,NONE,0,0,0};
    for(int j=0;j<history_n;j++){
        Move m=canonical(history[j]);int p=actors[j]==seat?0:1;
        if(!m.cards&&last.kind==BOMB)banked[lastplayer]++;left[p]-=m.n;
        for(int r=0;r<13;r++)cumulative[p][r]+=cnt(m.cards,r);
        if(j>=history_n-t){
            float* x=history_x+(j-(history_n-t))*64;
            x[0]=p==0;x[1]=p==1;x[2]=!m.cards;x[3]=j/60.f;x[4]=m.n/15.f;
            x[5]=m.cards?nr(m.rank):0.f;x[6]=m.k/15.f;x[7]=last.kind==NONE;x[8+m.kind]=1;
            if(m.cards)x[17+m.rank]=1;
            for(int r=0;r<13;r++){x[30+r]=cnt(m.cards,r)/4.f;x[43+r]=cumulative[p][r]/4.f;}
            x[56]=left[0]/15.f;x[57]=left[1]/15.f;x[58]=banked[0]/3.f;x[59]=banked[1]/3.f;
            x[60]=last.n/15.f;x[61]=last.kind==NONE?0.f:nr(last.rank);x[62]=!m.cards&&last.kind!=NONE;
            x[63]=(history_n-1-j)/60.f;
        }last=m.cards?m:Move{0,NONE,0,0,0};lastplayer=p;
    }
    global_x[0]=own.n/15.f;global_x[1]=enemy/15.f;global_x[2]=pool.n/30.f;global_x[3]=history_n/60.f;
    global_x[4]=(initial[0]+initial[1]-own.n-enemy)/30.f;global_x[5]=target.kind==NONE;global_x[6]=history_n==0;
    global_x[7+target.kind]=1;global_x[16]=target.kind==NONE?0.f:nr(target.rank);global_x[17]=target.n/15.f;
    global_x[18]=target.k/15.f;global_x[19]=nr(own.hi);global_x[20]=nr(pool.hi);global_x[21]=own.bomb/3.f;
    global_x[22]=own.triple/5.f;global_x[23]=own.pair/7.f;global_x[24]=own.single/13.f;
    global_x[25]=turns(hand)/10.f;global_x[26]=anytheirs;global_x[27]=anymine;global_x[28]=own.longest[0]/12.f;
    global_x[29]=banked[0]/3.f;global_x[30]=banked[1]/3.f;global_x[31]=own.n==15;
    for(int i=0;i<action_n;i++){
        Move m=canonical(actions[i]);H rest=hand-m.cards,b=body(m);Shape rem=shape(rest);float* x=action_x+i*128;
        int bb=0,bt=0,bp=0,broken=0,spent=0,above=0,bs=0,bpair=0,bbomb=0,secure=0,control=0;
        for(int r=0;r<13;r++){
            int h=cnt(hand,r),a=cnt(m.cards,r),c=cnt(rest,r);
            x[r]=a/4.f;x[13+r]=c/4.f;x[26+r]=cnt(b,r)/4.f;x[39+r]=(a-cnt(b,r))/4.f;
            if(a&&c){broken++;bb+=h==4;bt+=h==3;bp+=h==2;}if(r>=10)spent+=a;
            if(r>rem.hi)above+=cnt(unseen,r);
            if(r>m.rank){bs+=cap[r]>0;bpair+=cap[r]>=2;bbomb+=cap[r]>=4;}
            if(c){bool higher=false;for(int z=r+1;z<13;z++)higher|=cap[z]>=c;control+=!higher;}
            if(c==4){bool higher=false;for(int z=r+1;z<13;z++)higher|=cap[z]>=4;secure+=!higher;}
        }
        x[52+m.kind]=1;if(m.cards)x[61+m.rank]=1;
        x[74]=m.n/15.f;x[75]=rem.n/15.f;x[76]=m.cards?nr(m.rank):0.f;x[77]=m.k/15.f;
        x[78]=!rest;x[79]=m.kind==BOMB;x[80]=target.kind==NONE;x[81]=shape(b).longest[0]/12.f;
        x[82]=bb/3.f;x[83]=bt/5.f;x[84]=bp/7.f;x[85]=broken/13.f;x[86]=spent/5.f;
        x[87]=cnt(m.cards,12);x[88]=cnt(m.cards,11);x[89]=rem.single/13.f;x[90]=rem.pair/7.f;
        x[91]=rem.triple/5.f;x[92]=rem.bomb/3.f;x[93]=nr(rem.hi);x[94]=nr(rem.lo);x[95]=above/30.f;
        x[96]=rest&&above==0;x[97]=cnt(unseen,m.rank)/4.f;x[98]=enemy<=3;x[99]=m.n>enemy;
        x[100]=m.n==target.n;x[101]=target.kind==NONE?0.f:(m.rank-target.rank)/12.f;
        x[102]=turns(rest)/10.f;x[103]=global_x[25]-x[102];x[104]=rem.longest[0]/12.f;
        x[105]=rem.longest[1]/6.f;x[106]=rem.longest[2]/4.f;x[107]=rem.chains[0]/8.f;
        x[108]=rem.chains[1]/6.f;x[109]=rem.chains[2]/4.f;x[110]=control/13.f;x[111]=bs==0;
        x[112]=secure/3.f;x[113]=broken>0;x[114]=own.n==15;x[115]=enemy==15;
        x[116]=history_n==0&&target.kind==NONE;x[117]=rem.n==1;x[118]=rem.n==2;x[119]=rem.n==3;
        int higher=0;for(int r=m.rank+1;r<13;r++)higher+=cnt(unseen,r);
        x[120]=bs/13.f;x[121]=absent_probability(pool.n,higher,enemy);x[122]=bpair/13.f;x[123]=bbomb/13.f;
        x[124]=spent/15.f;x[125]=rem.bomb>0;x[126]=m.kind==PLANE&&m.n%5!=0;x[127]=m.kind==FOUR&&m.n==6;
    }
}
}
