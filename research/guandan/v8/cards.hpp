// GD108-v1. Native self-play uses representatives of tactical actions.
// The independent Python referee is authoritative for evaluation.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace gd {
using byte = unsigned char;
inline int pop(unsigned m) { return __builtin_popcount(m); }
inline int first(unsigned m) { return __builtin_ctz(m); }
inline int power(int r, int level) { return r>14 ? r+1 : r==level ? 15 : r; }

struct Random {
    uint64_t x;
    uint32_t bits() {
        x ^= x>>12; x ^= x<<25; x ^= x>>27;
        return (x*2685821657736338717ULL)>>32;
    }
    int pick(int n) { return (uint64_t(bits())*n)>>32; }
    float uniform() { return (bits()>>8)*(1.f/16777216.f); }
    template<class T> void shuffle(T *a,int n) {
        for(int i=n-1;i>0;--i) std::swap(a[i],a[pick(i+1)]);
    }
};

enum Kind {PASS,SINGLE,PAIR,TRIPLE,HOUSE,STRAIGHT,PAIRS,PLATE,BOMB,FLUSH,KINGS};
struct Move {
    byte kind=0,rank=0,pair=0,len=0,card[10]={};
    int tier() const {
        return kind<BOMB?0:kind==KINGS?12:kind==FLUSH?6:len+(len>=6);
    }
    int high(int l) const { return (kind>=STRAIGHT && kind<=PLATE) || kind==FLUSH ? rank:power(rank,l); }
    bool beats(const Move &t,int l) const {
        if (!t.kind) return true;
        if (kind!=t.kind && kind<BOMB) return false;
        return tier()!=t.tier()?tier()>t.tier():high(l)>t.high(l);
    }
    void push(int c){ card[len++]=c; }
    void canonical(){ std::sort(card,card+len); }
};
static_assert(sizeof(Move)==14);
struct Hand {
    byte size=0, wild=0, n[17]={}, f[65]={};
    // Natural suit masks use the rank as bit index; the heart wildcard is separate.
    unsigned suit[4]={};
    void add(int c,int l) {
        ++size;
        if(c==4*l+1) {++wild;return;}
        ++f[c]; ++n[c/4]; if(c<60) suit[c%4]|=1u<<(c/4);
    }
    void remove(int c,int l) {
        --size;
        if(c==4*l+1) {--wild;return;}
        --n[c/4]; if(!--f[c] && c<60) suit[c%4]&=~(1u<<(c/4));
    }
    void play(const Move &m,int l){for(int i=0;i<m.len;++i)remove(m.card[i],l);}
    void unpack(byte *out,int l) const {
        for(int i=0;i<wild;++i)*out++=4*l+1;
        for(int c=8;c<=64;++c)for(int j=0;j<f[c];++j)*out++=c;
    }
};

constexpr unsigned run(int end,int len){
    unsigned m=((1u<<len)-1)<<(end+1-len);
    return end==len ? (m^2u)|(1u<<14):m;
}
inline unsigned extend(unsigned m){return m|((m>>13)&2u);}
inline bool sequence(unsigned m,int k){
    m=extend(m);
    unsigned t=m&(m>>1);
    if(k==2)return t;
    if(k==3)return t&(m>>2);
    return t&(t>>2)&(m>>4);
}
struct List {
    // 54 singles + 15*15 houses + 40 flushes + 35 runs + 30 groups
    // + 13*7 ordinary bombs + pass and kings < 512.
    Move a[512]; int count=0;
    void emit(Move m) { a[count++]=m; }
};
struct Generator {
    const Hand &h;
    const int l;
    const Move t;
    // Within a rank prefer using duplicates and preserve likely straight flushes.
    int protection[65]={};
    byte sorted[17][8]={};
    Generator(const Hand &hand,int level,Move target):h(hand),l(level),t(target) {
        if(h.size>=5) for(int s=0;s<4;s++) {
            for(int end=5;end<=14;++end){
                unsigned m=run(end,5), part=h.suit[s]&m;
                int lost=5-pop(part);
                if(lost>h.wild)continue;
                for(;part;part&=part-1)protection[4*first(part)+s]+=3-lost;
            }
        }
        for(int r=2;r<=16;++r) if(h.n[r]){
            int k=0;
            for(int s=0;s<(r>=15?1:4);++s) {
                int c=4*r+s;
                for(int j=0;j<h.f[c];++j) {
                    int v=j+1<h.f[c]?0:protection[c];
                    int pos=k++;
                    while(pos && protection[sorted[r][pos-1]]>v) {
                        sorted[r][pos]=sorted[r][pos-1]; --pos;
                    }
                    sorted[r][pos]=c;
                }
            }
        }
    }
    void take(Move &m,int r,int n) const {
        for(int j=0;j<n;++j) m.push(j<h.n[r]? sorted[r][j] : 4*l+1);
    }
    void fill(List &out) const {
        const int w=h.wild, wc=4*l+1;
        out.count=0;
        if(t.kind)out.emit({});
        if(t.kind==KINGS)return;
        if(h.n[15]+h.n[16]==4)out.emit({KINGS,0,0,4,{60,60,64,64}});
        if(!t.kind||t.kind==SINGLE) {
            for(int c=8;c<=64;++c)if(h.f[c] || (c==wc&&w)){
                Move m{SINGLE,byte(c/4),0,1,{byte(c)}};
                if(m.beats(t,l))out.emit(m);
            }
        }
        for(int r=2;r<=16;++r){
            int n=h.n[r], total=n+(r<15?w:0);
            if(total<2) continue;
            for(int k=PAIR;k<=TRIPLE && k<=total;++k)if(!t.kind||t.kind==k){
                Move m{byte(k),byte(r)};
                if(m.beats(t,l)){take(m,r,k);out.emit(m);}
            }
            if(total>=3 && (!t.kind||t.kind==HOUSE) && h.size>=5){
                Move pre{HOUSE,byte(r)};
                if(pre.beats(t,l)){
                    take(pre,r,3);
                    int rest=w-std::max(0,3-n);
                    for(int p=2;p<=16;++p)if(p!=r && h.n[p]+(p<15?rest:0)>=2){
                        Move m=pre; m.pair=p; take(m,p,2);out.emit(m);
                    }
                }
            }
            for(int k=4;k<=total;++k){
                Move m{BOMB,byte(r)}; take(m,r,k);
                if(m.beats(t,l))out.emit(m);
            }
        }
        if(h.size<5)return;
        for(int e=5;e<=14;++e)for(int s=0;s<4;++s) {
            unsigned mask=run(e,5);
            if(pop(h.suit[s]&mask)+w<5)continue;
            Move m{FLUSH,byte(e)};
            if(!m.beats(t,l))continue;
            for(;mask;mask&=mask-1){
                int c=4*first(mask)+s;
                m.push(h.f[c]?c:wc);
            }
            out.emit(m);
        }
        if(t.kind>=BOMB)return;
        for(int k=STRAIGHT;k<=PLATE;++k)if(!t.kind||k==t.kind) {
            int each=k-STRAIGHT+1, len=each==1?5:6/each;
            for(int e=len;e<=14;++e){
                Move m{byte(k),byte(e)};
                if(!m.beats(t,l))continue;
                int need=0;
                unsigned mask=run(e,len);
                for(unsigned a=mask;a && need<=w;a&=a-1)
                    need+=std::max(0,each-h.n[first(a)]);
                if(need>w)continue;
                for(;mask;mask&=mask-1)take(m,first(mask),each);
                if(k==STRAIGHT && !need) {
                    int i=1;
                    while(i<5 && m.card[i]%4==m.card[0]%4)++i;
                    if(i==5){
                        bool changed=false;
                        for(int j=0;j<5&&!changed;++j){
                            int r=m.card[j]/4;
                            for(int s=0;s<4;++s)if(h.f[4*r+s] && s!=m.card[j]%4){
                                changed=true;m.card[j]=4*r+s;break;
                            }
                        }
                        if(!changed)continue;
                    }
                }
                out.emit(m);
            }
        }
    }
};

struct Public {
    byte level=2,seat=0,leader=4,passes=0,finished=0;
    byte counts[4]={27,27,27,27},order[4]={};
    Move target;
    // What is publicly known about previous plays.
    byte used[65]={}, shown[4][17]={},pass[4][11]={},lastLead[4]={};
    void play(Move m) {
        int s=seat;
        if(!m.kind){
            ++passes;
            if(leader%2!=s%2)pass[s][target.kind]=std::max(int(pass[s][target.kind]),18-target.high(level));
            if(passes==4-finished-(counts[leader]>0)){
                int owner=leader;
                target={}; leader=4; passes=0;
                if(counts[owner]){seat=owner;return;}
                if(counts[owner^2]){seat=owner^2;return;}
                seat=owner;
            }
        }else{
            if(!target.kind)lastLead[s]=m.kind;
            counts[s]-=m.len;
            for(int i=0;i<m.len;++i){++used[m.card[i]];++shown[s][m.card[i]/4];}
            target=m;leader=s;passes=0;
            if(!counts[s]){
                order[finished++]=s;
                if(finished==3){
                    for(int j=0;j<4;++j)if(counts[j])order[3]=j;
                    seat=4;return;
                }
            }
        }
        do{seat=(seat+1)&3;}while(!counts[seat]);
    }
    int score(int s)const {
        int g=order[0]==(order[1]^2)?3:order[0]==(order[2]^2)?2:1;
        return ((s^order[0])&1)?-g:g;
    }
};
struct Table {
    Public pub;
    Hand hands[4];
    void play(Move m){hands[pub.seat].play(m,pub.level);pub.play(m);}
    void deal(Random &rng,int l){
        *this={};pub.level=l;pub.seat=rng.pick(4);
        byte deck[108];
        for(int i=0;i<108;++i)deck[i]=i%54==53?64:8+i%54;
        rng.shuffle(deck,108);
        for(int i=0;i<108;++i)hands[i/27].add(deck[i],l);
    }
};
} // namespace gd
