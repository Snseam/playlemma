// Approximate the likelihood of a public action given each possible hand.
// This library sees only cards from the public history and a hypothetical hand.
#include "student.cpp"

extern "C" void likelihood(int n, Move* history, int count, H* worlds, double temperature,
                           int length, double* log_probs){
    clearCache();
    H played=0;int ours=15;
    vector<Pass> past;
    Pass obs=emptyPass;
    for(int j=0;j<n;j++){
        past.push_back(obs);
        played+=history[j].cards;
        if((n-j)%2==0){
            ours-=history[j].n;
            if(!history[j].cards && j)observe(obs,history[j-1]);
        }
    }
    H add=0;
    int steps=0;
    for(int i=n-1;i>=0 && steps<length;i--){
        Move a=history[i];
        played-=a.cards;
        if((n-i)%2==0){ours+=a.n;continue;}
        if(!a.cards)continue; // already enforced by conditional samples
        add+=a.cards;
        Move last=(i>0 && history[i-1].cards)?history[i-1]:Free;
        steps++;
        unordered_map<H,double> memo;
        for(int j=0;j<count;j++){
            H h=worlds[j]+add;
            auto found=memo.find(h);
            if(found!=memo.end()){log_probs[j]+=found->second;continue;}
            H pool=DECK-played-h;
            const auto& moves=gen(h,last.kind);
            int choices=0;
            for(auto m:moves)if(allow(m,ours,h,last))choices++;
            double logp=0;
            if(choices>1){
                bool finish=false;
                double chosen=student(h,pool,ours,last,past[i],a);
                double denom=0;
                for(auto m:moves)if(allow(m,ours,h,last)){
                    if(m.cards==h)finish=true;
                    double q=student(h,pool,ours,last,past[i],m);
                    denom+=exp(min(35.,(q-chosen)/temperature));
                }
                double prob=finish?0.:1./max(1.,denom);
                logp=log(.91*prob+.09/choices);
            }
            memo[h]=logp;
            log_probs[j]+=logp;
        }
    }
}
