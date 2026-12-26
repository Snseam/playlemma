// Hypothetical histories only. Recreate the opponent's observation at each play.
#include "../challenge/student.cpp"
#include "../compact/fast.cpp"
extern "C" int evidence(int seat,const int* actors,const Move* past,int count,
 const H* hands,int n,const float* root,const float* light,double* out) {
    clearCache();params=root;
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
    for(int i=0;i<n;i++){
        double* x=out+24*i;fill(x,x+24,0.);
        for(auto& e:events){
            H h=hands[i]+e.later,pool=DECK-e.played-h;
            const auto& all=gen(h,e.prev.kind);int legal=0;bool found=false,finish=false;
            for(auto m:all)if(allow(m,e.ours,h,e.prev)){
                if(m.cards==e.seen.cards && m.kind==e.seen.kind && m.rank==e.seen.rank)found=true;
                finish|=m.cards==h;++legal;
            }
            if(!found)return -1;
            if(legal==1)continue;
            double q=student(h,pool,e.ours,e.prev,e.observed,e.seen);
            double l=fast_value(light,h,pool,e.ours,e.prev,e.observed,e.seen);
            double sums[3]={},gap=0.;int better=0;
            for(auto m:all)if(allow(m,e.ours,h,e.prev)){
                double r=student(h,pool,e.ours,e.prev,e.observed,m)-q;
                double d=fast_value(light,h,pool,e.ours,e.prev,e.observed,m)-l;
                better+=r>0.;gap=max(gap,r);
                sums[0]+=exp(min(50.,r/.025));sums[1]+=exp(min(50.,r/.075));sums[2]+=exp(min(50.,d/.055));
            }
            // Separate leads and responses. Last 4 features are the most recent play.
            int base=e.prev.kind==NONE?0:10;
            double z[]={log(.995/sums[0]+.005/legal), log(.995/sums[1]+.005/legal),
                log(.98/sums[2]+.02/legal),-log1p(better),-log(legal),double(better==0),
                -double(better>=6 || gap>.205),-min(1.,gap),-double(finish),1.};
            for(int j=0;j<10;j++)x[base+j]+=z[j];
            if(&e==&events.back())for(int j=0;j<4;j++)x[20+j]=z[j];
        }
    }
    return n;
}
