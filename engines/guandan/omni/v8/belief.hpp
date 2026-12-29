#pragma once
#include "policy.hpp"

namespace gd {
// A joint density ratio over complete allocations versus dealing unseen
// physical cards uniformly. No opponent identifiers or outside observations.
constexpr int B=48;
struct Evidence {
    float x[B]={};
    float dot(const float *weights)const {
        float y=0;
        for(int i=0;i<B;++i)y+=x[i]*weights[i];
        return y;
    }
};
struct Event {
    Move move,target;
    int seat,leader;
};
struct Log {
    Event event[440]; int n=0;
    void record(const Public &p,Move m){event[n++]={m,p.target,p.seat,p.leader};}
    // Reconstruct only a hypothetical holder's previous hands from public
    // actions. A pass, even with a winning card, is soft evidence.
    void features(Evidence &f,const Public &p,const Hand &h,int s)const{
        if(!h.size)return;
        float *x=f.x;
        int l=p.level;
        Shape z=profile(h,l);
        x[0]+=z.loose;x[1]+=z.small;x[2]+=z.pairs;x[3]+=z.triples;
        x[4]+=z.sequences;x[5]+=z.bombs;x[6]+=z.last;x[7]+=z.burden;
        x[8]+=z.controls;x[9]+=z.powerSum;x[10]+=z.rounds;
        for(int r=2;r<=16;++r)if(h.n[r]){
            int seen=p.shown[s][r],v=power(r,l);
            x[11]+=seen>0;x[12]+=seen>1;x[13]+=(seen>0&&h.n[r]==1);
            x[14]+=(seen>0&&v<13);x[15]+=(h.n[r]==1&&v>=15);
            x[16]+=(h.n[r]>=4&&seen==0);
            x[17]+=(h.n[r]>=2&&v>=14);
        }
        float phase=1-h.size/27.f;
        x[18]+=phase*z.burden;x[19]+=phase*z.loose;x[20]+=phase*z.powerSum;
        x[21]+=phase*h.wild;x[22]+=phase*z.bombs;x[23]+=phase*z.small;
        Hand before=h;
        int decisions=0;
        for(int i=n-1;i>=0&&decisions<7;--i){
            auto &e=event[i];
            if(e.seat!=s)continue;
            ++decisions;
            int k=e.move.kind,tk=e.target.kind;
            float w=1.f/(.8f+.2f*decisions);
            if(!k){
                if(one(before)&&before.size<=e.target.len+5){
                    List options;
                    Generator(before,l,e.target).fill(options);
                    for(int j=1;j<options.count;++j)if(options.a[j].len==before.size){
                        x[24]+=w;break;
                    }
                }
                if((e.leader^s)==2)continue;
                if(tk>=SINGLE && tk<=TRIPLE){
                    bool possible=false,cheap=false,top=false;
                    int b=e.target.high(l);
                    for(int r=2;r<=16;++r)if(power(r,l)>b && before.n[r]>=tk){
                        possible=true;cheap|=before.n[r]==tk&&power(r,l)<14;
                        top|=before.n[r]==tk&&power(r,l)>=14;
                    }
                    x[24+tk]+=w*possible;x[27+tk]+=w*cheap;x[30+tk]+=w*top;
                }
                if(z.bombs&&tk<BOMB)x[34]+=w;
                if(z.bombs&&tk>=BOMB)x[35]+=w;
                continue;
            }
            if(k==SINGLE||k==PAIR||k==TRIPLE||k==HOUSE){
                int v=e.move.high(l),r=e.move.rank;
                int a=before.n[r];
                x[36]+=w*(a>0);x[37]+=w*(a>0&&v<=12);
                if(k==SINGLE&&v>=15)x[38]+=w*before.n[r];
                int left=0,lower=0;
                for(int j=2;j<=16;++j){
                    int u=power(j,l);
                    if(before.n[j]==(k==HOUSE?3:k)&&u<v){
                        lower++;
                        if(!tk||u>e.target.high(l))left++;
                    }
                }
                x[39]+=w*(left>0);x[40]+=w*(lower>0&&!tk);
                x[41]+=w*(left>0&&tk&&v<=13);
            }
            if(!tk&&k<BOMB){x[42]+=w*z.small;x[43]+=w*z.bombs;}
            if(k>=BOMB){x[44]+=w*z.last;x[45]+=w*z.bombs;}
            if(decisions==1){x[46]+=z.last*(k>=BOMB||e.move.high(l)>=14);x[47]+=z.bombs*(!tk);}
            for(int j=0;j<e.move.len;++j)before.add(e.move.card[j],l);
            if(before.size>22)break;
        }
    }
    Evidence evaluate(const Table &hypothesis)const {
        Evidence z;
        for(int s=0;s<4;++s)if(s!=hypothesis.pub.seat)
            features(z,hypothesis.pub,hypothesis.hands[s],s);
        return z;
    }
};

struct Deck {
    byte cards[108];int n=0;
    Deck(const Public &p,const Hand &h){
        for(int c=8;c<=64;++c){
            if(c>60&&c<64)continue;
            int remaining=2-int(p.used[c])-h.f[c]-(c==p.level*4+1?h.wild:0);
            for(int j=0;j<remaining;++j)cards[n++]=c;
        }
    }
    // The only inputs to sampling are private hand and public ledger.
    Table sample(const Public &p,const Hand &h,Random &rng) {
        rng.shuffle(cards,n);
        Table t;t.pub=p;
        int off=0;
        for(int s=0;s<4;++s){
            if(s==p.seat)t.hands[s]=h;
            else for(int j=0;j<p.counts[s];++j)t.hands[s].add(cards[off++],p.level);
        }
        return t;
    }
};
inline Move decide(const Public &p,const Hand &h,const Model &actor){
    List moves;
    Generator(h,p.level,p.target).fill(moves);
    Scores scores;
    return moves.a[scores.eval(moves,actor,p,h)];
}
} // namespace gd
