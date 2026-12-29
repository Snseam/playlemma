#pragma once
#include "../v8/cards.hpp"

namespace student {
using namespace gd;
constexpr int MAX_ALTS=8;
constexpr int MEMORY=24;

struct Signal {
    byte seat,kind,power,length,ledBy,against,required;
};

inline Signal observed(const Public &p,const Move &m) {
    return {p.seat,m.kind,byte(m.high(p.level)),m.len,
            p.leader,p.target.kind,byte(p.target.high(p.level))};
}

struct Recent {
    Signal last[MEMORY]={};
    void record(const Public &p,const Move &m){
        std::memmove(last+1,last,(MEMORY-1)*sizeof(Signal));
        last[0]=observed(p,m);
    }
};

// One student information set. No deal id, shuffle seed or other hand is stored.
// The supervision fields are aggregated over hypothetical allocations only.
struct Record {
    Public p;
    Recent trail;
    byte hand[27]={};
    byte n=0,trials=0;
    Move options[MAX_ALTS];
    int8_t net[MAX_ALTS]={};
    byte wins[MAX_ALTS]={};
    byte teacher=0;
};
static_assert(alignof(Record)==1);
}
