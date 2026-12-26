// Native PP45 continuation engine and Kuapao checkpoint reader interface.
// Rank indexes 0..12 are 3..A,2. One packed 3-bit field per rank.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>
using namespace std;
using H=uint64_t;
enum Kind {SINGLE,PAIR,BOMB,STRAIGHT,PAIRS,TRIPLE,PLANE,FOUR,NONE};
inline H unit(int r){return H(1)<<(3*r);}
inline int cnt(H h,int r){return (h>>(3*r))&7;}
int sizeH(H h){int n=0;for(;h;h>>=3)n+=h&7;return n;}
int high(H h){return h?(63-__builtin_clzll(h))/3:-1;}
constexpr H DECK= (H(4)*((H(1)<<30)-1)/7) + (H(3)<<30) + (H(1)<<33) + (H(1)<<36);
struct Move{H cards;int kind,rank,n,k;};
const Move Free={0,NONE,0,0,0};
using Moves=vector<Move>;
void kick(Moves& v,H avail,H body,int need,int kind,int rank,int k,int start=0){
    if(!need){
        if(kind==PLANE)for(auto &m:v)if(m.kind==kind && m.rank==rank && m.cards==body)return;
        v.push_back({body,kind,rank,sizeH(body),k}); return;
    }
    for(int r=start;r<13;r++)if(cnt(avail,r))
        kick(v,avail-unit(r),body+unit(r),need-1,kind,rank,k,r);
}
Moves generate(H h,int kind){
    Moves v;
    int n=sizeH(h);
    for(int r=0;r<13;r++){
        int a=cnt(h,r); if(!a)continue;
        H b=unit(r);
        if(kind==NONE||kind==SINGLE)v.push_back({b,SINGLE,r,1,1});
        if(a>=2&&(kind==NONE||kind==PAIR))v.push_back({b*2,PAIR,r,2,1});
        if(a>=3&&(kind==NONE||kind==TRIPLE))
            kick(v,h-b*a,b*3,min(2,n-3),TRIPLE,r,1);
        if(a==4){
            v.push_back({b*4,BOMB,r,4,1});
            if(n>=6&&(kind==NONE||kind==FOUR))
                kick(v,h-b*4,b*4,min(3,n-4),FOUR,r,1);
        }
    }
    for(int t:{STRAIGHT,PAIRS,PLANE}){
        if(kind!=NONE&&kind!=t)continue;
        int q=t==STRAIGHT?1:t==PAIRS?2:3;
        for(int i=0;i<12;i++){
            H body=0,other=h;
            for(int j=i;j<12&&cnt(h,j)>=q;j++){
                body+=q*unit(j); other-=cnt(h,j)*unit(j);
                int k=j-i+1; if(k<(q==1?5:2))continue;
                if(q==3)kick(v,other,body,min(2*k,n-3*k),t,j,k);
                else v.push_back({body,t,j,k*q,k});
            }
        }
    }
    return v;
}
unordered_map<H,Moves> gen_cache;
const Moves& gen(H h,int t){
    H key=h|(H(t)<<40);
    auto pos=gen_cache.find(key);
    if(pos==gen_cache.end())pos=gen_cache.emplace(key,generate(h,t)).first;
    return pos->second;
}
bool allow(Move m,int enemy,H h,Move l){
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
unordered_map<H,int> depth_cache;
int depth(H h){
    if(!h)return 0;
    auto it=depth_cache.find(h);if(it!=depth_cache.end())return it->second;
    auto &v=gen(h,NONE);int n=sizeH(h),best=n;
    for(auto &m:v)if(m.cards==h)return depth_cache[h]=1;
    for(auto &m:v){best=min(best,1+depth(h-m.cards));if(best==2)break;}
    return depth_cache[h]=best;
}
int rankPP(int r){return r==12?16:r+3;}
unordered_map<H,Move> pcache;
Move v2next(H h,int enemy,Move last,int mode){
    H key=h|(H(enemy)<<39)|(H(last.kind)<<43)|(H(last.rank)<<47)|(H(last.n)<<51)|(H(mode)<<55);
    auto it=pcache.find(key);if(it!=pcache.end())return it->second;
    const auto &v=gen(h,last.kind);
    int n=sizeH(h),valid=0;
    Move bomb=Free, finish=Free, best=Free;
    for(auto &m:v) if(allow(m,enemy,h,last)){
        if(m.kind==BOMB)bomb=m;
        if(m.cards==h&&finish.kind==NONE)finish=m;
        best=m;valid++;
    }
    if(valid<2)return pcache[key]=best;
    if(bomb.kind==BOMB&&(n<=7||enemy<=3||last.kind==BOMB))return pcache[key]=bomb;
    if(finish.kind!=NONE)return pcache[key]=finish;
    double peak=-1e9;
    for(auto &m:v) if(allow(m,enemy,h,last)){
        double score;
        if(m.kind==BOMB)score=last.kind==NONE||enemy<=5?13:(mode?5:0);
        else{
            H rest=h-m.cards;
            int broken=0,lost=0,spill=0;
            for(int r=0;r<13;r++)if(int a=cnt(m.cards,r)){
                broken+=cnt(h,r)==4;
                if(rankPP(r)>=13)lost+=a*(rankPP(r)-11);
                spill+=cnt(rest,r)==1&&cnt(h,r)>=2;
            }
            bool soon=n-m.n<=7&&depth(rest)==1;
            bool urgent=enemy<=3||soon;
            score=(mode?1.4:1.05)*m.n-12*broken-1.3*spill;
            score-=(mode?.12:.32)*lost;
            if(n<=7)score-=2.3*depth(rest);
            if(last.kind==NONE)score+=4*(m.n>enemy)+(soon?.5:-.12)*rankPP(m.rank);
            else score+=(urgent?.45:-.28)*rankPP(m.rank);
            score+=4*soon;
        }
        if(score>peak){peak=score;best=m;}
    }
    return pcache[key]=best;
}
// Actual Kuapao neural weights. Reproduce JS Float32Array stores and double-precision accumulation.
const float *W;
int offsetKind(int t){return t==NONE?8:t;}
using Pass=array<int,8>;
const Pass emptyPass={13,13,13,13,13,13,13,13};
void observe(Pass &p,Move last){if(last.kind!=NONE)p[last.kind]=min(p[last.kind],last.rank);}
double turns(H h){
    double t=0; int sets=0,loose=0;
    for(int i=0;i<13;i++)if(cnt(h,i)==4){h-=4*unit(i);t+=.3;}
    for(int i=0;i<13;i++)if(cnt(h,i)==3){h-=3*unit(i);sets++;}
    for(;;){
        bool again=false;
        for(int i=0;i<8;i++){
            int j=i;while(j<12&&cnt(h,j))j++;
            if(j-i>=5){while(i<j)h-=unit(i++);t++;again=true;break;}
        }
        if(!again)break;
    }
    for(int i=0;i<11;i++)if(cnt(h,i)==2&&cnt(h,i+1)==2){
        for(int j=i;j<12&&cnt(h,j)==2;j++)h-=2*unit(j);
        t++;
    }
    for(int i=0;i<13;i++)loose+=cnt(h,i)>0;
    return t+sets+max(0,loose-2*sets);
}
template<int N> void layer(const float* x,int dim,const float* w,float* out){
    memcpy(out,w+dim*N,N*sizeof(float));
    for(int i=0;i<dim;i++)if(x[i]>0)
        for(int j=0;j<N;j++)out[j]=float(double(out[j])+double(x[i])*w[N*i+j]);
    for(int j=0;j<N;j++)out[j]=max(0.f,out[j]);
}
double net(H h,H pool,int opp,Move l,const Pass& pass,Move m){
    float a[256],b[128],c[128];
    const float* w1=W+354*256+256;
    const float* w2=w1+256*128+128;
    const float* w3=w2+128*128+128;
    memcpy(a,W+354*256,sizeof(a));
    auto add=[&](int pos,double x=1.0){
        if(!x)return;
        for(int j=0;j<256;j++)a[j]=float(double(a[j])+x*W[pos*256+j]);
    };
    H rest=h-m.cards;
    int singles=0,bombs=0,above=0;
    for(int r=0;r<13;r++){
        for(int i=0;i<cnt(rest,r);i++)add(4*r+i);
        for(int i=0;i<cnt(m.cards,r);i++)add(52+4*r+i);
        for(int i=0;i<cnt(pool,r);i++)add(104+4*r+i);
        singles+=cnt(rest,r)==1; bombs+=cnt(rest,r)==4;
        if(r>high(rest))above+=cnt(pool,r);
    }
    add(156+m.kind);add(165+m.k-1);add(177+m.rank);
    add(190+offsetKind(l.kind));
    if(l.kind!=NONE){add(199+l.rank);add(212+l.k-1);}
    add(224+opp);add(240+sizeH(rest));
    int slot=0;bool any=false;
    for(int i=0;i<8;i++){
        any|=pass[i]<13;if(i==BOMB)continue;
        if(pass[i]<13)add(256+13*slot+pass[i]);
        slot++;
    }
    double d=turns(rest);
    add(347,d/6);add(348,above/10.0);
    if(!above&&rest)add(349);
    add(350,singles/6.0);add(351,bombs);
    if(d<=1)add(352);
    if(any)add(353);
    for(auto& x:a)x=max(0.f,x);
    layer<128>(a,256,w1,b);layer<128>(b,128,w2,c);
    double y=w3[128];for(int j=0;j<128;j++)y+=double(c[j])*w3[j];
    return y;
}
Move knext(H h,int enemy,H pool,Move last,const Pass& pass){
    auto &v=gen(h,last.kind);
    int valid=0; Move best=Free;
    for(auto &m:v)if(allow(m,enemy,h,last)){
        if(m.cards==h)return m;
        best=m;valid++;
    }
    if(valid<2)return best;
    double peak=-1e100;
    for(auto &m:v)if(allow(m,enemy,h,last)){
        double x=net(h,pool,enemy,last,pass,m);
        if(x>peak){peak=x;best=m;}
    }
    return best;
}
// Forced pass banks the previous bomb. Replying with a bomb erases any pending one.
int simulate(H ours,H enemy,H played,Move last,Move first,Pass my,Pass his,int mode){
    H hs[]={ours,enemy};Pass passes[]={my,his};
    int score=0;
    for(int p=0,step=0;step<80;p=1-p,step++){
        int o=1-p, sign=p?-1:1;
        int n=sizeH(hs[o]);
        Move m=!step?first:mode==2?knext(hs[p],n,DECK-played-hs[p],last,passes[o]):v2next(hs[p],n,last,mode);
        if(!m.cards){
            if(last.kind==BOMB)score-=sign*10;
            observe(passes[p],last);last=Free;
        }else{
            hs[p]-=m.cards;played+=m.cards;
            if(!hs[p])return score+sign*((n==15?30:n)+10*(m.kind==BOMB));
            last=m;
        }
    }
    return -9999;
}
void clearCache(){
    if(gen_cache.size()>50000)gen_cache.clear();
    if(pcache.size()>150000)pcache.clear();
    if(depth_cache.size()>100000)depth_cache.clear();
}
extern "C" {
void init(const float *w){W=w;}
int legalset(H hand,int n,Move *last,Move* out,int cap){
    clearCache();int count=0;
    for(auto m:gen(hand,last->kind))if(allow(m,n,hand,*last)){
        if(count<cap)out[count]=m;count++;
    }
    return count;
}
void evaluate(H h,H pool,int n,Move *last,int* info,Move *actions,int count,H* worlds,int nw,int mode,double* values,int* scores){
    clearCache();
    Pass my,his;copy(info,info+8,my.begin());copy(info+8,info+16,his.begin());
    vector<int> order;
    for(int i=0;i<count;i++){
        values[i]=mode==2?net(h,pool,n,*last,his,actions[i]):0;
        order.push_back(i);
    }
    if(mode==2){
        stable_sort(order.begin(),order.end(),[&](int a,int b){return values[a]>values[b];});
        if(order.size()>5)order.resize(5);
    }
    for(int i:order)for(int j=0;j<nw;j++){
        scores[i*nw+j]=simulate(h,worlds[j],DECK-h-pool,*last,actions[i],my,his,mode==2?2:j%2);
    }
}
}
