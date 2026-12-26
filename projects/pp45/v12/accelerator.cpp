// Independent small-5 continuation kernel. No symbols or caches are shared
// with the V9 library. FP32 addition/FMA order follows compact/fast.cpp.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>
#include <random>
#include <cstdio>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace f11 {
#include "../compact/fast.cpp"

constexpr int PARAMS=(D+1)*64+65*32+33*16+17;
std::array<float,PARAMS> storage;
bool ready=false;

struct Rest {
    H key=~H(0);
    double cost=0;
    uint16_t present=0;
    uint8_t counts[13]={};
    uint8_t indices[15]={};
    uint8_t size=0,singles=0,pairs=0,trips=0,bombs=0;
    int8_t top=-1;
};
constexpr size_t REST_CAP=1<<16;
std::array<Rest,REST_CAP> rest_cache;

inline uint64_t mix(H key) {
    key^=key>>23;
    key*=0x2127599bf4325c37ULL;
    return key^(key>>47);
}

const Rest& rest_features(H h) {
    Rest& r=rest_cache[mix(h)&(REST_CAP-1)];
    if(r.key==h)return r;
    r=Rest{};r.key=h;r.cost=turns(h);r.top=high(h);
    for(int k=0;k<13;k++){
        int n=cnt(h,k);r.counts[k]=n;
        r.singles+=n==1;r.pairs+=n==2;r.trips+=n==3;r.bombs+=n==4;
        if(n)r.present|=uint16_t(1)<<k;
        for(int j=0;j<n;j++)r.indices[r.size++]=4*k+j;
    }
    return r;
}

struct Context {
    H hand,pool;
    int enemy;
    Move last;
    int pool_indices[45],pool_len=0;
    int context_indices[4],context_len=0;
    int pass_indices[8],pass_len=0;
    int above[14]={};
    bool any=false;
    Context(H h,H p,int e,Move l,const Pass& pass):hand(h),pool(p),enemy(e),last(l){
        for(int r=0;r<13;r++)for(int j=0;j<cnt(p,r);j++)pool_indices[pool_len++]=104+4*r+j;
        for(int r=12;r>=0;r--)above[r]=above[r+1]+cnt(p,r);
        context_indices[context_len++]=190+l.kind;
        if(l.kind!=NONE){context_indices[context_len++]=199+l.rank;context_indices[context_len++]=212+l.k-1;}
        context_indices[context_len++]=224+e;
        int slot=0;
        for(int k=0;k<8;k++){
            any|=pass[k]<13;
            if(k==BOMB)continue;
            if(pass[k]<13)pass_indices[pass_len++]=256+13*slot+pass[k];
            slot++;
        }
    }
};

inline void add_one(float* a,const float* row){
#if defined(__aarch64__)
    for(int j=0;j<64;j+=4)vst1q_f32(a+j,vaddq_f32(vld1q_f32(a+j),vld1q_f32(row+j)));
#else
    for(int j=0;j<64;j++)a[j]+=row[j];
#endif
}

inline float value(const Context& ctx,Move m){
    const float* w=storage.data();
    const Rest& r=rest_features(ctx.hand-m.cards);
    float a[64],b[32],c[16];
    memcpy(a,w+64*D,sizeof(a));
    for(int k=0;k<r.size;k++)add_one(a,w+64*r.indices[k]);
    uint16_t played=0;
    for(int k=0;k<13;k++){
        int n=cnt(m.cards,k);
        if(n)played|=uint16_t(1)<<k;
        for(int j=0;j<n;j++)add_one(a,w+64*(52+4*k+j));
    }
    for(int k=0;k<ctx.pool_len;k++)add_one(a,w+64*ctx.pool_indices[k]);
    add_one(a,w+64*(156+m.kind));add_one(a,w+64*(165+m.k-1));add_one(a,w+64*(177+m.rank));
    for(int k=0;k<ctx.context_len;k++)add_one(a,w+64*ctx.context_indices[k]);
    add_one(a,w+64*(240+r.size));
    for(int k=0;k<ctx.pass_len;k++)add_one(a,w+64*ctx.pass_indices[k]);
    const int above=ctx.above[r.top+1];
    const int broken=__builtin_popcount(unsigned(played&r.present));
    auto add=[&](int k,float x){if(x>0)project<64>(a,w+64*k,x);};
    add(347,r.cost/6);add(348,above/10.f);add(349,!above&&r.key);add(350,r.singles/6.f);
    add(351,r.bombs);add(352,r.cost<=1);add(353,ctx.any);add(354,r.pairs/4.f);
    add(355,r.trips/3.f);add(356,broken/3.f);add(357,ctx.enemy==15);
    add(358,m.n/10.f);add(359,m.rank/12.f);add(360,r.size/15.f);add(361,ctx.enemy/15.f);
    add(362,r.size==0);add(363,m.n>ctx.enemy);add(364,r.size+m.n==15);add(365,m.kind==BOMB);
    for(int k=0;k<13;k++)add(366+k,r.counts[k]/4.f);
    add(379,r.top>=0?(r.top+1)/13.f:0.f);add(380,ctx.enemy<=3);add(381,ctx.last.kind==NONE);
    add(382,r.size==1);add(383,above==0&&m.rank==r.top);
    for(float& v:a)v=std::max(v,0.f);
    w+=(D+1)*64;
    dense<32>(a,64,w,b);w+=65*32;
    dense<16>(b,32,w,c);w+=33*16;
    float y=w[16];for(int k=0;k<16;k++)y=std::fma(w[k],c[k],y);
    return y;
}

#if defined(__aarch64__)
#define EACH16(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#define EACH8(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define EACH4(X) X(0) X(1) X(2) X(3)

inline void register_first(const float* w,const int* ids,int count,const float* tail,float* output){
    const float* bias=w+D*64;
#define DECL(J) float32x4_t a##J=vld1q_f32(bias+4*(J));
    EACH16(DECL)
#undef DECL
    for(int k=0;k<count;k++){
        const float* row=w+64*ids[k];
#define ADD(J) a##J=vaddq_f32(a##J,vld1q_f32(row+4*(J)));
        EACH16(ADD)
#undef ADD
    }
    for(int k=0;k<37;k++)if(tail[k]>0){
        const float* row=w+64*(347+k);const float x=tail[k];
#define SCALE(J) a##J=vfmaq_n_f32(a##J,vld1q_f32(row+4*(J)),x);
        EACH16(SCALE)
#undef SCALE
    }
    const auto zero=vdupq_n_f32(0.f);
#define STORE(J) vst1q_f32(output+4*(J),vmaxq_f32(a##J,zero));
    EACH16(STORE)
#undef STORE
}

inline void register32(const float* in,const float* w,float* out){
    const float* bias=w+64*32;
#define DECL(J) float32x4_t a##J=vld1q_f32(bias+4*(J));
    EACH8(DECL)
#undef DECL
    for(int k=0;k<64;k++)if(in[k]>0){
        const float* row=w+32*k;const float x=in[k];
#define SCALE(J) a##J=vfmaq_n_f32(a##J,vld1q_f32(row+4*(J)),x);
        EACH8(SCALE)
#undef SCALE
    }
    const auto zero=vdupq_n_f32(0.f);
#define STORE(J) vst1q_f32(out+4*(J),vmaxq_f32(a##J,zero));
    EACH8(STORE)
#undef STORE
}

inline void register16(const float* in,const float* w,float* out){
    const float* bias=w+32*16;
#define DECL(J) float32x4_t a##J=vld1q_f32(bias+4*(J));
    EACH4(DECL)
#undef DECL
    for(int k=0;k<32;k++)if(in[k]>0){
        const float* row=w+16*k;const float x=in[k];
#define SCALE(J) a##J=vfmaq_n_f32(a##J,vld1q_f32(row+4*(J)),x);
        EACH4(SCALE)
#undef SCALE
    }
    const auto zero=vdupq_n_f32(0.f);
#define STORE(J) vst1q_f32(out+4*(J),vmaxq_f32(a##J,zero));
    EACH4(STORE)
#undef STORE
}

inline float optimized_value(const Context& ctx,Move m){
    const float* w=storage.data();
    const Rest& r=rest_features(ctx.hand-m.cards);
    int ids[80],count=0;
    for(int k=0;k<r.size;k++)ids[count++]=r.indices[k];
    uint16_t played=0;
    for(int k=0;k<13;k++){
        int n=cnt(m.cards,k);if(n)played|=uint16_t(1)<<k;
        for(int j=0;j<n;j++)ids[count++]=52+4*k+j;
    }
    for(int k=0;k<ctx.pool_len;k++)ids[count++]=ctx.pool_indices[k];
    ids[count++]=156+m.kind;ids[count++]=165+m.k-1;ids[count++]=177+m.rank;
    for(int k=0;k<ctx.context_len;k++)ids[count++]=ctx.context_indices[k];
    ids[count++]=240+r.size;
    for(int k=0;k<ctx.pass_len;k++)ids[count++]=ctx.pass_indices[k];
    int above=ctx.above[r.top+1],broken=__builtin_popcount(unsigned(played&r.present));
    float t[37];
    t[0]=r.cost/6;t[1]=above/10.f;t[2]=!above&&r.key;t[3]=r.singles/6.f;
    t[4]=r.bombs;t[5]=r.cost<=1;t[6]=ctx.any;t[7]=r.pairs/4.f;
    t[8]=r.trips/3.f;t[9]=broken/3.f;t[10]=ctx.enemy==15;
    t[11]=m.n/10.f;t[12]=m.rank/12.f;t[13]=r.size/15.f;t[14]=ctx.enemy/15.f;
    t[15]=r.size==0;t[16]=m.n>ctx.enemy;t[17]=r.size+m.n==15;t[18]=m.kind==BOMB;
    for(int k=0;k<13;k++)t[19+k]=r.counts[k]/4.f;
    t[32]=r.top>=0?(r.top+1)/13.f:0.f;t[33]=ctx.enemy<=3;t[34]=ctx.last.kind==NONE;
    t[35]=r.size==1;t[36]=above==0&&m.rank==r.top;
    float a[64],b[32],c[16];
    register_first(w,ids,count,t,a);w+=(D+1)*64;
    register32(a,w,b);w+=65*32;register16(b,w,c);w+=33*16;
    float y=w[16];for(int j=0;j<16;j++)y=std::fma(w[j],c[j],y);
    return y;
}
#else
inline float optimized_value(const Context& ctx,Move m){return value(ctx,m);}
#endif

struct Memo {
    H h=0,pool=0;
    uint64_t flags=0;
    Move move=Free;
};
constexpr size_t MEM_CAP=1<<18;
std::array<Memo,MEM_CAP> memory;

struct Generated {H key=~H(0);Moves moves;};
constexpr size_t GEN_CAP=1<<16;
std::array<Generated,GEN_CAP> generated;

const Moves& fast_gen(H h,int kind){
    H key=h|(H(kind)<<40);
    auto& slot=generated[mix(key)&(GEN_CAP-1)];
    if(slot.key!=key){slot.moves=generate(h,kind);slot.key=key;}
    return slot.moves;
}

// Resolve empty/unique single, pair and bomb responses directly from the
// thirteen packed counters. This follows the same legality and finish rules.
inline bool short_response(H h,int enemy,Move last,Move& result){
    if(last.kind!=SINGLE&&last.kind!=PAIR&&last.kind!=BOMB)return false;
    constexpr H fields=((H(1)<<39)-1)/7;
    H bombs=(h>>2)&fields;
    H higher=fields&(~H(0)<<(3*(last.rank+1)));
    H ordinary=0;
    if(last.kind==SINGLE){
        ordinary=(h|(h>>1)|(h>>2))&higher;
        if(enemy==1)ordinary&=H(1)<<(3*high(h));
    }else if(last.kind==PAIR)ordinary=((h>>1)|(h>>2))&higher;
    else bombs&=higher;
    if(bombs && (bombs&(bombs-1))==0 && h==4*bombs){
        result={h,BOMB,high(bombs),4,1};return true;
    }
    int count=__builtin_popcountll(ordinary)+__builtin_popcountll(bombs);
    if(!count){result=Free;return true;}
    if(count!=1)return false;
    if(bombs){result={4*bombs,BOMB,high(bombs),4,1};return true;}
    int n=last.kind==PAIR?2:1;
    result={ordinary*n,last.kind,high(ordinary),n,1};return true;
}

Move next(H h,H pool,int enemy,Move last,const Pass& pass){
    uint64_t code=last.kind|(uint64_t(last.rank)<<4)|(uint64_t(last.n)<<8)|
                  (uint64_t(last.k)<<12)|(uint64_t(enemy)<<16);
    for(auto p:pass)code=(code<<4)|p;
    auto& memo=memory[mix((h*0x94d049bb133111ebULL)^(pool*0xbf58476d1ce4e5b9ULL)^(code*0x9e3779b97f4a7c15ULL))&(MEM_CAP-1)];
    if(memo.h==h&&memo.pool==pool&&memo.flags==code)return memo.move;
    Move forced;
    if(short_response(h,enemy,last,forced)){
        memo={h,pool,code,forced};return forced;
    }
    const auto& all=fast_gen(h,last.kind);
    Move result=Free;
    int count=0;
    for(const auto& a:all)if(allow(a,enemy,h,last)){
        if(a.cards==h){result=a;count=1;break;}
        result=a;count++;
    }
    if(count>1){
        Context ctx(h,pool,enemy,last,pass);
        float best=-1e30f;
        for(const auto& a:all)if(allow(a,enemy,h,last)){
            float q=optimized_value(ctx,a);
            if(q>best){best=q;result=a;}
        }
    }
    memo={h,pool,code,result};
    return result;
}

struct Result {int points,sign;};
Result rollout(H us,H them,H played,Move last,Move first,Pass ours,Pass theirs){
    H hands[]={us,them};Pass passes[]={ours,theirs};int secured=0;
    int remaining[]={sizeH(us),sizeH(them)};
    for(int p=0,t=0;t<80;p=1-p,t++){
        int o=1-p,sign=p?-1:1,n=remaining[o];
        Move m=!t?first:next(hands[p],DECK-played-hands[p],n,last,passes[o]);
        if(!m.cards){
            if(last.kind==BOMB)secured-=sign*10;
            observe(passes[p],last);last=Free;
        }else{
            hands[p]-=m.cards;played+=m.cards;remaining[p]-=m.n;
            if(!hands[p])return {secured+sign*((n==15?30:n)+10*(m.kind==BOMB)),sign};
            last=m;
        }
    }
    return {-9999,0};
}
}

#define EXPORT extern "C" __attribute__((visibility("default")))
EXPORT int fast11_init(const float* w,int count){
    if(count!=f11::PARAMS)return 0;
    if(!f11::ready||memcmp(w,f11::storage.data(),sizeof(f11::storage))){
        memcpy(f11::storage.data(),w,sizeof(f11::storage));
        for(auto& item:f11::memory)item.h=0;
        f11::ready=true;
    }
    return 1;
}

EXPORT int fast11_evaluate(f11::H hand,f11::H pool,int enemy,const f11::Move* last,
                           const int* info,const f11::Move* actions,int count,
                           const f11::H* worlds,int nw,int* points,int* signs){
    if(!f11::ready||count<0||nw<0)return 0;
    f11::Pass ours,theirs;
    std::copy(info,info+8,ours.begin());std::copy(info+8,info+16,theirs.begin());
    for(int j=0;j<nw;j++)for(int i=0;i<count;i++){
        auto r=f11::rollout(hand,worlds[j],f11::DECK-hand-pool,*last,actions[i],ours,theirs);
        if(!r.sign)return 0;
        points[i*nw+j]=r.points;signs[i*nw+j]=r.sign;
    }
    return 1;
}

EXPORT int fast11_values(f11::H hand,f11::H pool,int enemy,const f11::Move* last,
                        const int* info,const f11::Move* actions,int count,float* values){
    if(!f11::ready)return 0;
    f11::Pass pass;std::copy(info+8,info+16,pass.begin());
    f11::Context ctx(hand,pool,enemy,*last,pass);
    for(int i=0;i<count;i++)values[i]=f11::optimized_value(ctx,actions[i]);
    return 1;
}
