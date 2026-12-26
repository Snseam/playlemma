// The same exact FP32 continuation kernel with grouped host inputs and a
// batched 384-128-64-32-1 root evaluator. Never reads the second player's cards.
#include "rollouts.cu"
#include <vector>
struct Combo { Task first; int offset, count; };
extern "C" int expand_evaluate(const Combo *jobs,int nj,const H *hands,int nh,int n,
                               int chunk,int *p,int *w,int *status){
    if(chunk<1||chunk>8192||nj<0||n<0||nh<0)return -3;
    std::vector<Task> scratchBatch(chunk);
    int start=0,left=0;
    for(int k=0;k<nj;k++){
        auto &c=jobs[k];
        if(c.offset<0||c.count<0||c.offset>nh-c.count||c.count>n-start-left)return -4;
        for(int j=0;j<c.count;j++){
            auto &x=scratchBatch[left++];x=c.first;x.them=hands[c.offset+j];
            if(left==chunk){
                int e=gpu_evaluate(scratchBatch.data(),left,p+start,w+start,status+start);
                if(e)return e;
                start+=left;left=0;
            }
        }
    }
    if(start+left!=n)return -5;
    if(left)return gpu_evaluate(scratchBatch.data(),left,p+start,w+start,status+start);
    return 0;
}
#ifndef PP45_CPU_TEST
struct RootLayer {float x[DIM],a[128],b[64],c[32];int ix[DIM],nz;};
__global__ void roots(const Task* inputs,const float *w,float* preds){
    __shared__ RootLayer t;
    int j=threadIdx.x;const Task& r=inputs[blockIdx.x];
    if(j==0){
        encode(t.x,r.us,DECK-r.us-r.played,(int)r.them,r.target,r.info+8,r.first);
        t.nz=0;for(int i=0;i<DIM;i++)if(t.x[i]>0)t.ix[t.nz++]=i;
    }
    SYNC();
    float a=w[DIM*128+j];
    for(int k=0;k<t.nz;k++){int i=t.ix[k];a=ADD(a,MUL(w[i*128+j],t.x[i]));}
    t.a[j]=a>0?a:0;
    SYNC();w+=(DIM+1)*128;
    if(j<64){
        float b=w[128*64+j];
        for(int i=0;i<128;i++)if(t.a[i]>0)b=ADD(b,MUL(w[i*64+j],t.a[i]));
        t.b[j]=b>0?b:0;
    }
    SYNC();w+=129*64;
    if(j<32){
        float c=w[64*32+j];
        for(int i=0;i<64;i++)if(t.b[i]>0)c=ADD(c,MUL(w[i*32+j],t.b[i]));
        t.c[j]=c>0?c:0;
    }
    SYNC();w+=65*32;
    if(j==0){
        float y=w[32];for(int i=0;i<32;i++)y=ADD(y,MUL(w[i],t.c[i]));
        preds[blockIdx.x]=y;
    }
}
static float *rootWeights=nullptr,*rootValues=nullptr;
static Task* rootTasks=nullptr;
constexpr int MAX_ROOT=65536;
extern "C" int set_root(const float *w,int n){
    if(n!=59649)return -7;
    if(!rootWeights){int e=error(cudaMalloc(&rootWeights,n*sizeof(float)));if(e)return e;}
    if(!rootValues){int e=error(cudaMalloc(&rootValues,MAX_ROOT*sizeof(float)));if(e)return e;}
    if(!rootTasks){int e=error(cudaMalloc(&rootTasks,sizeof(Task)*MAX_ROOT));if(e)return e;}
    return error(cudaMemcpy(rootWeights,w,n*sizeof(float),cudaMemcpyHostToDevice));
}
extern "C" int root_values(const Task *src,int n,float *values){
    if(n<1||n>MAX_ROOT||!rootTasks)return -6;
    int e=error(cudaMemcpy(rootTasks,src,sizeof(Task)*n,cudaMemcpyHostToDevice));if(e)return e;
    roots<<<n,128>>>(rootTasks,rootWeights,rootValues);
    e=error(cudaGetLastError());if(e)return e;
    return error(cudaMemcpy(values,rootValues,n*sizeof(float),cudaMemcpyDeviceToHost));
}
#endif
