// Public-history rule features. No learned model, actual hidden hand, or search.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
using H=uint64_t;
enum Kind {SINGLE,PAIR,BOMB,STRAIGHT,PAIRS,TRIPLE,PLANE,FOUR,NONE};
struct Move {H cards;int kind,rank,n,k;};
constexpr int D=128;
constexpr H DECK=(H(4)*((H(1)<<30)-1)/7)+(H(3)<<30)+(H(1)<<33)+(H(1)<<36);
inline int count(H h,int r){return (h>>(3*r))&7;}
inline H unit(int r){return H(1)<<(3*r);}
int size(H h){int n=0;while(h){n+=h&7;h>>=3;}return n;}
int highest(H h){return h?(63-__builtin_clzll(h))/3:-1;}
int lowest(H h){if(!h)return -1;int i=0;while(!(h&7)){h>>=3;i++;}return i;}
bool subset(H h,H stock){for(int r=0;r<13;r++)if(count(h,r)>count(stock,r))return false;return true;}
unsigned present(H h){unsigned m=0;for(int r=0;r<13;r++)if(count(h,r))m|=1u<<r;return m;}
unsigned coverage(H h,int copies,int minimum){
    unsigned out=0;
    for(int r=0;r<12;){
        if(count(h,r)<copies){r++;continue;}
        int end=r+1;while(end<12&&count(h,end)>=copies)end++;
        if(end-r>=minimum)out|=((1u<<(end-r))-1)<<r;
        r=end;
    }
    return out;
}
int run_length(H h,int copies){
    int best=0,current=0;
    for(int r=0;r<12;r++){current=count(h,r)>=copies?current+1:0;best=std::max(best,current);}
    return best;
}
float turns(H h){
    // Fast, deterministic grouping heuristic. It is not the minimum turns.
    float result=0;int groups=0;
    for(int r=0;r<13;r++)if(count(h,r)==4){h-=4*unit(r);result+=.3f;}
    for(int r=0;r<13;r++)if(count(h,r)==3){h-=3*unit(r);groups++;}
    for(int r=0;r<12;){
        int end=r;while(end<12&&count(h,end))end++;
        if(end-r>=5){for(int j=r;j<end;j++)h-=unit(j);result++;}
        r=end==r?r+1:end;
    }
    for(int r=0;r<11;){
        int end=r;while(end<12&&count(h,end)>=2)end++;
        if(end-r>=2){for(int j=r;j<end;j++)h-=2*unit(j);result++;}
        r=end==r?r+1:end;
    }
    int leftovers=__builtin_popcount(present(h));
    return result+groups+std::max(0,leftovers-2*groups);
}
bool allowed(Move m,int other,H h,Move last){
    if(other==1&&m.kind==SINGLE&&m.rank!=highest(h))return false;
    if(last.kind==NONE)return true;
    if(m.kind==BOMB)return last.kind!=BOMB||m.rank>last.rank;
    if(m.kind!=last.kind||m.n!=last.n||m.rank<=last.rank)return false;
    if(m.kind==PLANE){
        if(last.n%5||last.n<10)return false;
        for(int j=0;j<last.n/5;j++)if(m.rank<j||count(m.cards,m.rank-j)!=3)return false;
    }
    return true;
}
unsigned alternatives(H h,int other,Move last,Move action){
    const int kind=action.kind;
    const int copies=kind==PAIR||kind==PAIRS?2:kind==TRIPLE||kind==PLANE?3:kind==BOMB||kind==FOUR?4:1;
    const int k=kind==STRAIGHT?action.n:kind==PAIRS?action.n/2:kind==PLANE?action.k:1;
    const int wings=action.n-copies*k;
    const int handsize=wings||kind==TRIPLE||kind==PLANE||kind==FOUR?size(h):0;
    unsigned mask=0;
    for(int high=k-1;high<13;high++){
        if(k>1&&high>=12)continue;
        H body=0;int unavailable=0;bool okay=true;
        for(int r=high-k+1;r<=high;r++){
            int c=count(h,r);
            if(c<copies){okay=false;break;}
            body+=copies*unit(r);unavailable+=c;
        }
        if(!okay||(wings&&handsize-unavailable<wings))continue;
        // A non-finishing triple/plane must include all its required wings.
        if((kind==TRIPLE||kind==PLANE||kind==FOUR)&&wings<std::min(kind==FOUR?3:2*k,handsize-copies*k))continue;
        Move m{body,kind,high,action.n,k};
        if(allowed(m,other,h,last))mask|=1u<<high;
    }
    return mask;
}
bool can_finish(H h,int other,Move last){
    int n=size(h);
    if(last.kind!=NONE&&n!=last.n&&n!=4)return false;
    for(int r=0;r<13;r++){
        int c=count(h,r);
        auto check=[&](int kind,int k=1){return allowed(Move{h,kind,r,n,k},other,h,last);};
        if(n==1&&c==1&&check(SINGLE))return true;
        if(n==2&&c==2&&check(PAIR))return true;
        if(n==4&&c==4&&check(BOMB))return true;
        if(n>=3&&n<=5&&c==3&&check(TRIPLE))return true;
        if(n>=6&&n<=7&&c==4&&check(FOUR))return true;
    }
    for(int copies=1;copies<=3;copies++){
        int minimum=copies==1?5:2;
        for(int start=0;start<12;start++)for(int end=start;end<12;end++){
            if(count(h,end)!=copies)break;
            int k=end-start+1;
            if(k<minimum)continue;
            int need=k*copies;
            if((copies<=2&&need!=n)||(copies==3&&(n<need||n>5*k)))continue;
            int kind=copies==1?STRAIGHT:copies==2?PAIRS:PLANE;
            if(allowed(Move{h,kind,end,n,k},other,h,last))return true;
        }
    }
    return false;
}
void structure(H h,float* out,float cost){
    int singles=0,pairs=0,trips=0,bombs=0,controls=0,different=0,sum=0;
    for(int r=0;r<13;r++){
        int c=count(h,r);singles+=c==1;pairs+=c==2;trips+=c==3;bombs+=c==4;
        controls+=r>=10?c:0;different+=c>0;sum+=r*c;
    }
    out[0]=singles/13.f;out[1]=pairs/7.f;out[2]=trips/5.f;out[3]=bombs/3.f;
    out[4]=(highest(h)+1)/13.f;out[5]=(lowest(h)+1)/13.f;out[6]=controls/5.f;
    out[7]=run_length(h,1)/12.f;out[8]=__builtin_popcount(coverage(h,1,5))/12.f;
    out[9]=run_length(h,2)/6.f;out[10]=cost/10.f;out[11]=different/13.f;
    int maximum=0;for(int r=0;r<13;r++)maximum=std::max(maximum,count(h,r));
    out[12]=maximum/4.f;out[13]=sum/180.f;
}
struct Event {Move move,last;int other;int prior_free_single;bool active;};
void evidence(H before,H after,const Event& e,float a,float b,bool free_before,bool free_after,float* out){
    const auto m=e.move;
    int n=size(before),left=size(after),pairs=0,trips=0,bombs=0,controls=0,playedhi=0,split=0;
    int retainedbombs=0;
    for(int r=0;r<13;r++){
        int a=count(before,r),b=count(after,r),used=count(m.cards,r);
        if(used&&b){pairs+=a==2;trips+=a==3;bombs+=a==4;split++;}
        if(r>=10){controls+=b;playedhi+=used;}
        retainedbombs+=b==4;
    }
    unsigned alt=alternatives(before,e.other,e.last,m);
    unsigned lower=alt&((1u<<m.rank)-1),higher=alt&~((1u<<(m.rank+1))-1);
    int lower_cards=0;
    for(int r=0;r<m.rank;r++)lower_cards+=count(after,r);
    int brokenrun=__builtin_popcount(coverage(before,1,5)&present(after)&~coverage(after,1,5));
    out[0]=m.rank/12.f;out[1]=m.n/15.f;out[2]=n/15.f;out[3]=e.other/15.f;
    out[4]=a/10.f;out[5]=b/10.f;out[6]=(b-a+1)/5.f;
    out[7]=alt?(m.rank-__builtin_ctz(alt))/12.f:0;
    out[8]=__builtin_popcount(lower)/13.f;out[9]=__builtin_popcount(higher)/13.f;
    out[10]=pairs/3.f;out[11]=trips/3.f;out[12]=bombs/3.f;out[13]=brokenrun/12.f;
    out[14]=controls/5.f;out[15]=retainedbombs/3.f;
    out[16]=left>0&&(e.last.kind==NONE?free_before:can_finish(before,e.other,e.last));
    int observed_free=e.prior_free_single;
    if(e.last.kind==NONE&&m.kind==SINGLE)observed_free=std::max(observed_free,m.rank);
    int low_singletons=0;
    for(int r=0;r<observed_free;r++)low_singletons+=count(after,r)==1;
    out[17]=low_singletons/13.f;
    out[18]=left>0&&lowest(after)<lowest(m.cards);
    out[19]=m.kind==SINGLE?lower_cards/15.f:0;
    out[20]=left>0&&alternatives(after,e.other,m,m)!=0;
    out[21]=playedhi/5.f;out[22]=split/5.f;
    out[23]=lower!=0&&split>0;
    out[24]=left>0&&free_after;
    out[25]=lower!=0&&e.other<=3;
}
}

extern "C" __attribute__((visibility("default"))) int posterior_features(
        H own,int other_count,int seat,const int* actors,const Move* history,int nh,
        const H* hands,int count_hands,float* output){
    if(nh<0||nh>64||count_hands<0||other_count<1||other_count>15||seat<0||seat>1)return -1;
    std::fill(output,output+size_t(count_hands)*D,0.f);
    std::vector<Event> events;events.reserve(nh);
    Move last{0,NONE,0,0,0};int ours=15,his=15,free_single=-1,leads=0,replies=0,passes=0;
    H played=0,later=0;
    for(int i=0;i<nh;i++){
        const auto m=history[i];int p=actors[i];
        if(p!=0&&p!=1)return -2;
        if(p!=seat){
            bool active=m.cards!=0;
            events.push_back(Event{m,last,ours,free_single,active});
            if(active){
                if(last.kind==NONE){leads++;if(m.kind==SINGLE)free_single=std::max(free_single,m.rank);}
                else replies++;
                later+=m.cards;
            }else passes++;
            his-=m.n;
        }else ours-=m.n;
        played+=m.cards;
        last=m.cards?m:Move{0,NONE,0,0,0};
    }
    if(!leads&&!replies)return count_hands;
    const H stock=DECK-played-own;
    if(ours!=size(own)||his!=other_count)return -3;
    for(int k=0;k<count_hands;k++){
        H current=hands[k],initial=current+later;
        if(size(current)!=other_count||!subset(current,stock)||size(initial)!=15||!subset(initial,DECK))return -4;
        float* row=output+size_t(k)*D;
        for(int r=0;r<13;r++){row[r]=count(current,r)/4.f;row[13+r]=count(initial,r)/4.f;}
        float current_turns=turns(current),initial_turns=turns(initial);
        structure(current,row+26,current_turns);structure(initial,row+40,initial_turns);
        H after=current;bool recent=true;int violations=0;
        float after_turns=current_turns;
        bool free_after=can_finish(after,2,Move{0,NONE,0,0,0});
        for(int i=int(events.size())-1;i>=0;i--){
            const auto& e=events[i];
            if(!e.active)continue;
            H before=after+e.move.cards;
            if(!subset(before,DECK))return -5;
            float before_turns=before==initial?initial_turns:turns(before);
            bool free_before=can_finish(before,2,Move{0,NONE,0,0,0});
            float x[26];evidence(before,after,e,before_turns,after_turns,free_before,free_after,x);
            float* avg=row+(e.last.kind==NONE?54:80);
            float denom=e.last.kind==NONE?leads:replies;
            for(int j=0;j<26;j++)avg[j]+=x[j]/denom;
            if(recent){
                for(int j=0;j<8;j++)row[106+j]=e.move.kind==j;
                row[114]=x[10];row[115]=x[11];row[116]=x[12];row[117]=x[16];row[118]=x[8];row[119]=x[17];
                recent=false;
            }
            violations+=e.other==1&&e.move.kind==SINGLE&&e.move.rank!=highest(before);
            after=before;
            after_turns=before_turns;free_after=free_before;
        }
        row[120]=leads/15.f;row[121]=replies/15.f;row[122]=passes/15.f;
        row[123]=(leads+replies)/15.f;row[124]=free_single<0?0:(free_single+1)/13.f;
        row[125]=other_count/15.f;row[126]=ours/15.f;row[127]=violations/15.f;
    }
    return count_hands;
}
