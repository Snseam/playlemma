#pragma once
#include "rules.hpp"
#include <random>
#include <cstdio>
// 13 x 4 multiplicities for remaining, played, unseen. Public action context,
// threshold observations, high-card coverage and group preservation follow.
constexpr int D=384;
inline void encode(float *x,H h,H pool,int enemy,Move last,const Pass& pass,Move m){
    H rest=h-m.cards;
    int n=sizeH(rest),top=high(rest),single=0,bombs=0,pairs=0,trips=0,above=0,broken=0;
    for(int r=0;r<13;r++){
        int a=cnt(rest,r),b=cnt(m.cards,r),c=cnt(pool,r);
        for(int i=0;i<a;i++)x[4*r+i]=1;
        for(int i=0;i<b;i++)x[52+4*r+i]=1;
        for(int i=0;i<c;i++)x[104+4*r+i]=1;
        single+=a==1;pairs+=a==2;trips+=a==3;bombs+=a==4;
        if(r>top)above+=c;
        if(b && a)broken++;
    }
    x[156+m.kind]=1;x[165+m.k-1]=1;x[177+m.rank]=1;
    x[190+last.kind]=1;
    if(last.kind!=NONE){x[199+last.rank]=1;x[212+last.k-1]=1;}
    x[224+enemy]=1;x[240+n]=1;
    int slot=0;bool any=false;
    for(int i=0;i<8;i++){
        any|=pass[i]<13;if(i==BOMB)continue;
        if(pass[i]<13)x[256+13*slot+pass[i]]=1;
        slot++;
    }
    double cost=turns(rest);
    x[347]=cost/6;x[348]=above/10.f;x[349]=!above&&rest;
    x[350]=single/6.f;x[351]=bombs;x[352]=cost<=1;x[353]=any;
    x[354]=pairs/4.f;x[355]=trips/3.f;x[356]=broken/3.f;x[357]=enemy==15;
    x[358]=m.n/10.f;x[359]=m.rank/12.f;x[360]=n/15.f;x[361]=enemy/15.f;
    x[362]=n==0;x[363]=m.n>enemy;x[364]=n+ m.n==15;x[365]=m.kind==BOMB;
    for(int r=0;r<13;r++) if(cnt(rest,r))x[366+r]=cnt(rest,r)/4.f;
    x[379]=top>=0?(top+1)/13.f:0.f;x[380]=enemy<=3;x[381]=last.kind==NONE;
    x[382]=n==1;x[383]=above==0&&m.rank==top;
}
