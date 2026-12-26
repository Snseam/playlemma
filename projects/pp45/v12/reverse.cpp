// Likelihood of observed opponent choices under a hypothetical remaining hand.
// No access to actual hidden cards. A public action that was forced has likelihood 1.
#include "../compact/fast.cpp"
#include <cmath>
extern "C" int reverse_eval(int seat,const int* actors,const Move* past,int count,
    const H* hands,int n,const float* p,double* out,int last_events) {
    clearCache();
    struct Obs{Move prev,seen; H played,later;int ours;Pass observed;};
    vector<Obs> events; H played=0, later=0;int ours=15;Move prev=Free;Pass observed=emptyPass;
    for(int t=0;t<count;t++){
        Move m=past[t];
        if(actors[t]!=seat){
            if(m.cards){events.push_back({prev,m,played,0,ours,observed});later+=m.cards;}
        }else{
            ours-=m.n;
            if(!m.cards)observe(observed,prev);
        }
        played+=m.cards;prev=m.cards?m:Free;
    }
    for(auto& e:events){e.later=later;later-=e.seen.cards;}
    int begin=max(0,int(events.size())-last_events);
    double inv[3]={1/.025,1/.055,1/.12};
    for(int i=0;i<n;i++){
        double* x=out+7*i;
        for(int j=0;j<7;j++)x[j]=0;
        for(int z=begin;z<int(events.size());z++){
            auto& e=events[z];H h=hands[i]+e.later,pool=DECK-e.played-h;
            const auto& all=gen(h,e.prev.kind);int legal=0;bool found=false;
            for(auto m:all)if(allow(m,e.ours,h,e.prev)){
                if(m.cards==e.seen.cards && m.kind==e.seen.kind && m.rank==e.seen.rank)found=true;
                ++legal;
            }
            if(!found)return -1;
            if(legal==1)continue;
            double q=fast_value(p,h,pool,e.ours,e.prev,e.observed,e.seen);
            double sums[3]={};int better=0;
            for(auto m:all)if(allow(m,e.ours,h,e.prev)){
                double r=fast_value(p,h,pool,e.ours,e.prev,e.observed,m)-q;
                better+=(r>0.);
                for(int k=0;k<3;k++)sums[k]+=exp(min(40.,r*inv[k]));
            }
            for(int k=0;k<3;k++){
                double ll=log(.94/sums[k]+.06/legal);
                x[k]+=ll;
                if(e.prev.kind==NONE)x[k+3]+=ll;
            }
            x[6]-=log1p(better);
        }
    }
    return n;
}
