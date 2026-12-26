// Portable scalar fallbacks and an ARM64 micro-kernel. Explicit FP32 FMA as
// in the optimized K8 control. The first layer accepts a sorted sparse vector.
#include "../challenge/encode.hpp"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

template<int N>
inline void project(float * __restrict a,const float* __restrict row,float x){
#if defined(__aarch64__)
    for(int j=0;j<N;j+=4)
        vst1q_f32(a+j,vfmaq_n_f32(vld1q_f32(a+j),vld1q_f32(row+j),x));
#else
    for(int j=0;j<N;j++)a[j]=std::fma(row[j],x,a[j]);
#endif
}
template<int N> inline void dense(const float* in,int width,const float *w,float *a){
    memcpy(a,w+width*N,4*N);
    for(int k=0;k<width;k++)if(in[k]>0)project<N>(a,w+k*N,in[k]);
    for(int j=0;j<N;j++)a[j]=max(a[j],0.f);
}
inline float fast_value(const float* w,H hand,H pool,int enemy,Move last,const Pass& pass,Move m){
    float a[64],b[32],c[16];
    H rest=hand-m.cards;
    int n=sizeH(rest),top=high(rest),single=0,bombs=0,pairs=0,trips=0,above=0,broken=0;
    int idx[72],len=0;
    // Feature order matches encode.hpp. A hand plus pool holds <=45 cards.
    for(int r=0;r<13;r++){
        int u=cnt(rest,r);
        for(int j=0;j<u;j++)idx[len++]=4*r+j;
        single+=u==1;pairs+=u==2;trips+=u==3;bombs+=u==4;
        if(cnt(m.cards,r) && u)broken++;
    }
    for(int r=0;r<13;r++)for(int j=0;j<cnt(m.cards,r);j++)idx[len++]=52+4*r+j;
    for(int r=0;r<13;r++){
        int u=cnt(pool,r);
        for(int j=0;j<u;j++)idx[len++]=104+4*r+j;
        if(r>top)above+=u;
    }
    idx[len++]=156+m.kind;idx[len++]=165+m.k-1;idx[len++]=177+m.rank;
    idx[len++]=190+last.kind;
    if(last.kind!=NONE){idx[len++]=199+last.rank;idx[len++]=212+last.k-1;}
    idx[len++]=224+enemy;idx[len++]=240+n;
    int slot=0;bool any=false;
    for(int i=0;i<8;i++){
        any|=pass[i]<13;if(i==BOMB)continue;
        if(pass[i]<13)idx[len++]=256+13*slot+pass[i];
        slot++;
    }
    memcpy(a,w+64*D,64*sizeof(float));
    for(int k=0;k<len;k++){
        const float *row=w+64*idx[k];
        for(int j=0;j<64;j++)a[j]+=row[j];
    }
    double cost=turns(rest);
    auto add=[&](int i,float x){if(x>0)project<64>(a,w+i*64,x);};
    add(347,cost/6);add(348,above/10.f);add(349,!above&&rest);add(350,single/6.f);
    add(351,bombs);add(352,cost<=1);add(353,any);add(354,pairs/4.f);
    add(355,trips/3.f);add(356,broken/3.f);add(357,enemy==15);
    add(358,m.n/10.f);add(359,m.rank/12.f);add(360,n/15.f);add(361,enemy/15.f);
    add(362,n==0);add(363,m.n>enemy);add(364,n+m.n==15);add(365,m.kind==BOMB);
    for(int r=0;r<13;r++)add(366+r,cnt(rest,r)/4.f);
    add(379,top>=0?(top+1)/13.f:0.f);add(380,enemy<=3);add(381,last.kind==NONE);
    add(382,n==1);add(383,above==0&&m.rank==top);
    for(float &x:a)x=max(x,0.f);
    w+=(D+1)*64;
    dense<32>(a,64,w,b);w+=65*32;
    dense<16>(b,32,w,c);w+=33*16;
    float y=w[16];for(int j=0;j<16;j++)y=std::fma(w[j],c[j],y);
    return y;
}
