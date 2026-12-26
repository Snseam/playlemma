// PP45 V9 lightweight continuations, one independent simulation per CUDA block.
// Public input plus hypothetical hidden hand only. CPU_TEST runs identical rules
// and ordered arithmetic for development on machines without a CUDA compiler.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <chrono>
#ifndef PP45_CPU_TEST
#include <cuda_runtime.h>
#define DEV __device__
#define SYNC() __syncthreads()
#define ADD(a,b) __fadd_rn(a,b)
#define MUL(a,b) __fmul_rn(a,b)
#else
#define DEV
#define SYNC() ((void)0)
#define ADD(a,b) ((a)+(b))
#define MUL(a,b) ((a)*(b))
#endif
using H=uint64_t;
constexpr int DIM=384, PARAMS=27265, MAX_MOVES=2048;
constexpr H DECK=(H(4)*((H(1)<<30)-1)/7)+(H(3)<<30)+(H(1)<<33)+(H(1)<<36);
enum {SINGLE,PAIR,BOMB,STRAIGHT,PAIRS,TRIPLE,PLANE,FOUR,NONE};
struct Move {H cards;int kind,rank,n,k;};
struct Task {H us,them,played;Move target,first;int info[16];};
struct Work {H hs[2],played;Move last,chosen;int pass[2][8],secured,count,valid,status,ended,p,n;float best;};
struct Network {float x[DIM],a[64],b[32],c[16];int ix[DIM],nz;};
DEV H unit(int r){return H(1)<<(3*r);}
DEV int cnt(H h,int r){return (h>>(3*r))&7;}
DEV int sizeH(H h){int n=0;for(;h;h>>=3)n+=h&7;return n;}
DEV int high(H h){int r=-1;for(;h;h>>=3)r++;return r;}
DEV int smaller(int a,int b){return a<b?a:b;}
DEV Move freeMove(){return {0,NONE,0,0,0};}
DEV void append(Move* out,int& count,int& status,H h,int kind,int rank,int k){
    if(kind==PLANE)for(int i=0;i<count;i++)if(out[i].kind==PLANE&&out[i].rank==rank&&out[i].cards==h)return;
    if(count>=MAX_MOVES){status=1;return;}
    out[count++]={h,kind,rank,sizeH(h),k};
}
// Nondecreasing rank DFS matches rules.hpp kick exactly, without device recursion.
DEV void kick(Move* out,int& count,int& status,H avail,H body,int need,int kind,int rank,int k){
    H av[7],parts[7];int next[7];
    if(need<0||need>6){status=2;return;}
    av[0]=avail;parts[0]=body;next[0]=0;int depth=0;
    while(depth>=0){
        if(depth==need){append(out,count,status,parts[depth],kind,rank,k);depth--;continue;}
        int r=next[depth];while(r<13&&!cnt(av[depth],r))r++;
        if(r==13){depth--;continue;}
        next[depth]=r+1;
        av[depth+1]=av[depth]-unit(r);parts[depth+1]=parts[depth]+unit(r);
        next[depth+1]=r;depth++;
    }
}
DEV void generate(H h,int kind,Move* out,int& count,int& status){
    count=0;int n=sizeH(h);
    for(int r=0;r<13;r++){
        int a=cnt(h,r);if(!a)continue;H b=unit(r);
        if(kind==NONE||kind==SINGLE)append(out,count,status,b,SINGLE,r,1);
        if(a>=2&&(kind==NONE||kind==PAIR))append(out,count,status,2*b,PAIR,r,1);
        if(a>=3&&(kind==NONE||kind==TRIPLE))kick(out,count,status,h-b*a,b*3,smaller(2,n-3),TRIPLE,r,1);
        if(a==4){
            append(out,count,status,b*4,BOMB,r,1);
            if(n>=6&&(kind==NONE||kind==FOUR))kick(out,count,status,h-b*4,b*4,smaller(3,n-4),FOUR,r,1);
        }
    }
    for(int t=STRAIGHT;t<=PLANE;t++){
        if(t==TRIPLE|| (kind!=NONE&&kind!=t))continue;
        int q=t==STRAIGHT?1:t==PAIRS?2:3;
        for(int i=0;i<12;i++){
            H body=0,other=h;
            for(int j=i;j<12&&cnt(h,j)>=q;j++){
                body+=q*unit(j);other-=cnt(h,j)*unit(j);int k=j-i+1;
                if(k<(q==1?5:2))continue;
                if(q==3)kick(out,count,status,other,body,smaller(2*k,n-3*k),t,j,k);
                else append(out,count,status,body,t,j,k);
            }
        }
    }
}
DEV bool allow(Move m,int enemy,H h,Move l){
    if(enemy==1&&m.kind==SINGLE&&m.rank!=high(h))return false;
    if(l.kind==NONE)return true;
    if(m.kind==BOMB)return l.kind!=BOMB||m.rank>l.rank;
    if(m.kind!=l.kind||m.n!=l.n||m.rank<=l.rank)return false;
    if(m.kind==PLANE){
        if(l.n%5||l.n<10)return false;
        for(int i=0;i<l.n/5;i++)if(m.rank<i||cnt(m.cards,m.rank-i)!=3)return false;
    }
    return true;
}
DEV double turns(H h){
    double t=0;int sets=0,loose=0;
    for(int i=0;i<13;i++)if(cnt(h,i)==4){h-=4*unit(i);t+=.3;}
    for(int i=0;i<13;i++)if(cnt(h,i)==3){h-=3*unit(i);sets++;}
    for(;;){bool again=false;for(int i=0;i<8;i++){
        int j=i;while(j<12&&cnt(h,j))j++;
        if(j-i>=5){while(i<j)h-=unit(i++);t++;again=true;break;}
    }if(!again)break;}
    for(int i=0;i<11;i++)if(cnt(h,i)==2&&cnt(h,i+1)==2){for(int j=i;j<12&&cnt(h,j)==2;j++)h-=2*unit(j);t++;}
    for(int i=0;i<13;i++)loose+=cnt(h,i)>0;
    return t+sets+(loose>2*sets?loose-2*sets:0);
}
DEV void encode(float* x,H h,H pool,int enemy,Move last,const int* pass,Move m){
    for(int i=0;i<DIM;i++)x[i]=0;
    H rest=h-m.cards;int n=sizeH(rest),top=high(rest),single=0,bombs=0,pairs=0,trips=0,above=0,broken=0;
    for(int r=0;r<13;r++){
        int a=cnt(rest,r),b=cnt(m.cards,r),c=cnt(pool,r);
        for(int i=0;i<a;i++)x[4*r+i]=1;
        for(int i=0;i<b;i++)x[52+4*r+i]=1;
        for(int i=0;i<c;i++)x[104+4*r+i]=1;
        single+=a==1;pairs+=a==2;trips+=a==3;bombs+=a==4;
        if(r>top)above+=c;if(b&&a)broken++;
    }
    x[156+m.kind]=1;x[165+m.k-1]=1;x[177+m.rank]=1;x[190+last.kind]=1;
    if(last.kind!=NONE){x[199+last.rank]=1;x[212+last.k-1]=1;}
    x[224+enemy]=1;x[240+n]=1;
    int slot=0;bool any=false;
    for(int i=0;i<8;i++){any|=pass[i]<13;if(i==BOMB)continue;if(pass[i]<13)x[256+13*slot+pass[i]]=1;slot++;}
    double cost=turns(rest);
    x[347]=cost/6;x[348]=above/10.f;x[349]=!above&&rest;x[350]=single/6.f;
    x[351]=bombs;x[352]=cost<=1;x[353]=any;x[354]=pairs/4.f;x[355]=trips/3.f;
    x[356]=broken/3.f;x[357]=enemy==15;x[358]=m.n/10.f;x[359]=m.rank/12.f;
    x[360]=n/15.f;x[361]=enemy/15.f;x[362]=n==0;x[363]=m.n>enemy;
    x[364]=n+m.n==15;x[365]=m.kind==BOMB;
    for(int r=0;r<13;r++)if(cnt(rest,r))x[366+r]=cnt(rest,r)/4.f;
    x[379]=top>=0?(top+1)/13.f:0.f;x[380]=enemy<=3;x[381]=last.kind==NONE;
    x[382]=n==1;x[383]=above==0&&m.rank==top;
}
DEV float predict(Network& net,const float* w,H h,H pool,int n,Move last,const int* pass,Move m,int lane){
    if(lane==0){encode(net.x,h,pool,n,last,pass,m);net.nz=0;for(int i=0;i<DIM;i++)if(net.x[i]>0)net.ix[net.nz++]=i;}
    SYNC();
#ifdef PP45_CPU_TEST
    for(int j=0;j<64;j++){
#else
    if(lane<64){int j=lane;
#endif
        float a=w[DIM*64+j];
        for(int k=0;k<net.nz;k++){int i=net.ix[k];a=ADD(a,MUL(w[i*64+j],net.x[i]));}
        net.a[j]=a>0?a:0;
    }SYNC();w+=(DIM+1)*64;
#ifdef PP45_CPU_TEST
    for(int j=0;j<32;j++){
#else
    if(lane<32){int j=lane;
#endif
        float a=w[64*32+j];for(int i=0;i<64;i++)if(net.a[i]>0)a=ADD(a,MUL(w[i*32+j],net.a[i]));net.b[j]=a>0?a:0;
    }SYNC();w+=65*32;
#ifdef PP45_CPU_TEST
    for(int j=0;j<16;j++){
#else
    if(lane<16){int j=lane;
#endif
        float a=w[32*16+j];for(int i=0;i<32;i++)if(net.b[i]>0)a=ADD(a,MUL(w[i*16+j],net.b[i]));net.c[j]=a>0?a:0;
    }SYNC();w+=33*16;
    float y=w[16];for(int j=0;j<16;j++)y=ADD(y,MUL(w[j],net.c[j]));return y;
}
DEV void simulate(const Task& task,Move* moves,const float* weights,Work& g,Network& net,int lane,int* points,int* wins,int* status){
    if(lane==0){
        g.hs[0]=task.us;g.hs[1]=task.them;g.played=task.played;g.last=task.target;g.secured=0;g.status=0;g.ended=0;
        for(int p=0;p<2;p++)for(int i=0;i<8;i++)g.pass[p][i]=task.info[8*p+i];
    }SYNC();
    for(int t=0;t<80;t++){
        int p=t%2,o=1-p;
        if(lane==0){
            g.p=p;g.n=sizeH(g.hs[o]);g.chosen=freeMove();g.valid=0;
            if(t==0)g.chosen=task.first;
            else{
                generate(g.hs[p],g.last.kind,moves,g.count,g.status);
                for(int j=0;j<g.count;j++)if(allow(moves[j],g.n,g.hs[p],g.last)){
                    g.chosen=moves[j];g.valid++;
                    if(moves[j].cards==g.hs[p]){g.valid=1;break;}
                }
            }
            g.best=-1e30f;
        }SYNC();
        if(g.status)break;
        if(t&&g.valid>1){
            for(int j=0;j<g.count;j++)if(allow(moves[j],g.n,g.hs[p],g.last)){
                float val=predict(net,weights,g.hs[p],DECK-g.played-g.hs[p],g.n,g.last,g.pass[o],moves[j],lane);
                if(lane==0&&val>g.best){g.best=val;g.chosen=moves[j];}SYNC();
            }
        }
        if(lane==0){
            Move m=g.chosen;int sign=p?-1:1;
            if(!m.cards){
                if(g.last.kind==BOMB)g.secured-=sign*10;
                if(g.last.kind!=NONE)g.pass[p][g.last.kind]=smaller(g.pass[p][g.last.kind],g.last.rank);
                g.last=freeMove();
            }else{
                g.hs[p]-=m.cards;g.played+=m.cards;
                if(!g.hs[p]){*points=g.secured+sign*((g.n==15?30:g.n)+10*(m.kind==BOMB));*wins=sign;g.ended=1;}
                g.last=m;
            }
        }SYNC();if(g.ended)break;
    }
    if(lane==0){if(!g.ended&&!g.status)g.status=3;*status=g.status;}
}
#ifndef PP45_CPU_TEST
__global__ void kernel(const Task* tasks,int n,Move* scratch,const float* weights,int* points,int* wins,int* status){
    int i=blockIdx.x;if(i>=n)return;
    __shared__ Work g;__shared__ Network net;
    simulate(tasks[i],scratch+size_t(i)*MAX_MOVES,weights,g,net,threadIdx.x,points+i,wins+i,status+i);
}
static float* deviceWeights=nullptr;
static Task* deviceTasks=nullptr;static Move* scratch=nullptr;
static int* devicePoints=nullptr;static int* deviceWins=nullptr;static int* deviceStatus=nullptr;
static int capacity=0;static char errorText[512]={};
static int error(cudaError_t code){if(code==cudaSuccess)return 0;snprintf(errorText,sizeof(errorText),"%s",cudaGetErrorString(code));return int(code);}
extern "C" const char* gpu_error(){return errorText;}
extern "C" int gpu_set_weights(const float* values,int n){
    if(n!=PARAMS)return -1;
    if(!deviceWeights){int e=error(cudaMalloc(&deviceWeights,PARAMS*sizeof(float)));if(e)return e;}
    return error(cudaMemcpy(deviceWeights,values,PARAMS*sizeof(float),cudaMemcpyHostToDevice));
}
extern "C" int gpu_evaluate(const Task* tasks,int n,int* points,int* wins,int* status){
    if(n<0||n>8192||!deviceWeights)return -2;if(!n)return 0;
    if(n>capacity){
        cudaFree(deviceTasks);cudaFree(scratch);cudaFree(devicePoints);cudaFree(deviceWins);cudaFree(deviceStatus);
        deviceTasks=nullptr;scratch=nullptr;devicePoints=deviceWins=deviceStatus=nullptr;capacity=0;
        int e=error(cudaMalloc(&deviceTasks,n*sizeof(Task)));if(e)return e;
        e=error(cudaMalloc(&scratch,size_t(n)*MAX_MOVES*sizeof(Move)));if(e)return e;
        e=error(cudaMalloc(&devicePoints,n*sizeof(int)));if(e)return e;
        e=error(cudaMalloc(&deviceWins,n*sizeof(int)));if(e)return e;
        e=error(cudaMalloc(&deviceStatus,n*sizeof(int)));if(e)return e;capacity=n;
    }
    int e=error(cudaMemcpy(deviceTasks,tasks,n*sizeof(Task),cudaMemcpyHostToDevice));if(e)return e;
    kernel<<<n,64>>>(deviceTasks,n,scratch,deviceWeights,devicePoints,deviceWins,deviceStatus);
    e=error(cudaGetLastError());if(e)return e;e=error(cudaDeviceSynchronize());if(e)return e;
    e=error(cudaMemcpy(points,devicePoints,n*sizeof(int),cudaMemcpyDeviceToHost));if(e)return e;
    e=error(cudaMemcpy(wins,deviceWins,n*sizeof(int),cudaMemcpyDeviceToHost));if(e)return e;
    return error(cudaMemcpy(status,deviceStatus,n*sizeof(int),cudaMemcpyDeviceToHost));
}
#else
static float hostWeights[PARAMS];
extern "C" const char* gpu_error(){return "CPU emulation";}
extern "C" int gpu_set_weights(const float* p,int n){if(n!=PARAMS)return -1;memcpy(hostWeights,p,4*n);return 0;}
extern "C" int gpu_evaluate(const Task* tasks,int n,int* points,int* wins,int* status){
    Move moves[MAX_MOVES];for(int i=0;i<n;i++){Work g;Network net;simulate(tasks[i],moves,hostWeights,g,net,0,points+i,wins+i,status+i);}return 0;
}
#endif
