// Reconstruct each opponent's observation using a candidate remainder. Score
// its chosen play and alternatives with a small, frozen continuation policy.
#include "../v12/accelerator.cpp"
using namespace f11;
struct Event {Move prev,seen; H used,later;int ours;Pass pass;};
EXPORT int signals(int seat,const int* actors,const Move* past,int length,
                   const H* hands,int n,float* out){
    if(!ready)return -2;
    std::vector<Event> events;
    H used=0,later=0; int ours=15;Move prev=Free;Pass pass=emptyPass;
    for(int j=0;j<length;j++){
        Move m=past[j];
        if(actors[j]!=seat){
            if(m.cards){events.push_back({prev,m,used,0,ours,pass});later+=m.cards;}
        }else{
            ours-=m.n;
            if(!m.cards)observe(pass,prev);
        }
        used+=m.cards;prev=m.cards?m:Free;
    }
    for(auto& e:events){e.later=later;later-=e.seen.cards;}
    for(int i=0;i<n;i++){
        float* row=out+48*i;
        for(auto& e:events){
            H h=hands[i]+e.later;
            Context ctx(h,DECK-e.used-h,e.ours,e.prev,e.pass);
            const auto& all=fast_gen(h,e.prev.kind);
            int legal=0,better=0,forced=0; bool found=false;
            float chosen=optimized_value(ctx,e.seen),gap=0,near=0,lower=0,larger=0;
            double cold=0,warm=0;
            for(auto m:all)if(allow(m,e.ours,h,e.prev)){
                bool match=m.cards==e.seen.cards&&m.kind==e.seen.kind&&m.rank==e.seen.rank;
                found|=match;
                legal++;forced+=m.cards==h;
                float adv=match?0:optimized_value(ctx,m)-chosen;
                better+=adv>0;gap=std::max(adv,gap);
                near+=adv>-.05;
                lower+=m.kind==e.seen.kind&&m.rank<e.seen.rank;
                larger+=m.n>e.seen.n;
                cold+=std::exp(std::min(45.f,adv/.025f));
                warm+=std::exp(std::min(45.f,adv/.085f));
            }
            if(!found)return -1;
            float x[16]={float(std::log(.995/cold+.005/legal)),float(std::log(.995/warm+.005/legal)),
                -std::log1p(float(better)),-std::log(float(legal)),float(better==0),float(better>=6),
                gap,float(forced>0),float(legal==1),chosen,near/8,lower/8,larger/8,
                float(gap>.205),float(gap>.07),float(better<=1)};
            int k=e.prev.kind==NONE?0:16;
            for(int j=0;j<16;j++){row[k+j]+=x[j];row[32+j]=x[j];}
        }
    }
    return n;
}
