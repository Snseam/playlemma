// Public-information PP45 player. This translation unit has no teacher calls.
#include "../challenge/encode.hpp"
#include <stdexcept>
#include <utility>
const float *params=nullptr;
template<int N> inline void affine_sparse(const float* in,int width,const float *w,float *a){
    memcpy(a,w+width*N,4*N);
    for(int k=0;k<width;k++)if(in[k]>0){
        float v=in[k];
        const float *r=w+k*N;
        for(int j=0;j<N;j++)a[j]+=r[j]*v;
    }
    for(int j=0;j<N;j++)a[j]=max(a[j],0.f);
}
inline float student(H hand,H pool,int enemy,Move last,const Pass& pass,Move m){
    float x[D]={},a[64],b[32],c[16];
    encode(x,hand,pool,enemy,last,pass,m);
    const float *w=params;
    affine_sparse<64>(x,D,w,a);w+=(D+1)*64;
    affine_sparse<32>(a,64,w,b);w+=65*32;
    affine_sparse<16>(b,32,w,c);w+=33*16;
    float y=w[16];for(int j=0;j<16;j++)y+=w[j]*c[j];
    return y;
}

struct Observation{
    H h,pool;
    uint64_t flags;
    bool operator==(const Observation& b)const{return h==b.h&&pool==b.pool&&flags==b.flags;}
};
struct Hasher{
    size_t operator()(const Observation &s)const{
        return (s.h*0x94d049bb133111ebULL)^(s.pool*0xbf58476d1ce4e5b9ULL)^(s.flags*0x9e3779b97f4a7c15ULL);
    }
};
unordered_map<Observation,Move,Hasher> memory;
Move student_move(H h,H pool,int enemy,Move last,const Pass& pass){
    uint64_t code=last.kind|(uint64_t(last.rank)<<4)|(uint64_t(last.n)<<8)|
                  (uint64_t(last.k)<<12)|(uint64_t(enemy)<<16);
    for(auto p:pass)code=(code<<4)|p;
    Observation obs={h,pool,code};
    auto it=memory.find(obs);if(it!=memory.end())return it->second;
    const auto& all=gen(h,last.kind);
    int n=0;Move m=Free;
    for(auto a:all)if(allow(a,enemy,h,last)){
        if(a.cards==h)return memory[obs]=a;
        m=a;n++;
    }
    if(n>1){
        float best=-1e30f;
        for(auto a:all)if(allow(a,enemy,h,last)){
            float val=student(h,pool,enemy,last,pass,a);
            if(val>best){best=val;m=a;}
        }
    }
    return memory[obs]=m;
}

struct Result{int points;int sign;};
Result rollout(H us,H them,H played,Move last,Move first,Pass ours,Pass theirs){
    H hs[]={us,them};Pass observations[]={ours,theirs};
    int secured=0;
    for(int p=0,t=0;t<80;p=1-p,t++){
        int o=1-p, sign=p?-1:1;
        int n=sizeH(hs[o]);
        Move m=!t?first:student_move(hs[p],DECK-played-hs[p],n,last,observations[o]);
        if(!m.cards){
            if(last.kind==BOMB)secured-=sign*10;
            observe(observations[p],last);
            last=Free;
        }else{
            hs[p]-=m.cards;played+=m.cards;
            if(!hs[p])return {secured+sign*((n==15?30:n)+10*(m.kind==BOMB)),sign};
            last=m;
        }
    }
    return {-9999,0};
}

extern "C" {
int set_student(const float *w,int size){
    if(size!=(D+1)*64+65*32+33*16+17)return 0;
    params=w;memory.clear();return 1;
}
void score_samples(H h,H pool,int n,Move *last,int* info,Move *actions,int count,
                   H* worlds,int nw,int shortlist,double* values,int* scores,int* wins,float* features){
    clearCache();if(memory.size()>170000)memory.clear();
    Pass my,his;copy(info,info+8,my.begin());copy(info+8,info+16,his.begin());
    vector<int> order;
    for(int i=0;i<count;i++){
        values[i]=student(h,pool,n,*last,his,actions[i]);
        if(features)encode(features+D*i,h,pool,n,*last,his,actions[i]);
        order.push_back(i);
    }
    stable_sort(order.begin(),order.end(),[&](int a,int b){return values[a]>values[b];});
    if(int(order.size())>shortlist)order.resize(shortlist);
    for(int i:order)for(int j=0;j<nw;j++){
        Result res=rollout(h,worlds[j],DECK-h-pool,*last,actions[i],my,his);
        scores[i*nw+j]=res.points;
        wins[i*nw+j]=res.sign;
    }
}
}
