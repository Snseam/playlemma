#include "policy.hpp"
using namespace gd;
namespace {
int game(Table game,Random &rng,const Model* players[2],Model* gradients,float temp){
    List moves;
    Scores scores;
    while(game.pub.finished<3){
        auto &p=game.pub;
        auto &h=game.hands[p.seat];
        Generator(h,p.level,p.target).fill(moves);
        int team=p.seat%2;
        int i=scores.eval(moves,*players[team],p,h);
        if(gradients)i=scores.draw(*players[team],rng,gradients[team],temp);
        game.play(moves.a[i]);
    }
    return game.pub.score(0);
}
}
extern "C" {
int selfplay(const Model *model,uint64_t seed,int deals,float temp,Model *result,double *stats){
    Random rng{seed};
    const Model* sides[2]={model,model};
    Model total{};
    int flips=0; double diff=0;
    for(int d=0;d<deals;++d){
        Table t; t.deal(rng,2+rng.pick(13));
        // Independent continuations of the same deal. Each one serves as an
        // action-independent control variate for the other's score gradient.
        Model gr[4]={};
        int a=game(t,rng,sides,gr,temp);
        int b=game(t,rng,sides,gr+2,temp);
        flips+=a*b<0; diff+=std::abs(a-b);
        float g=(a-b+((a>0)-(b>0))*1.f)/(2*deals);
        for(int i=0;i<4;++i)total.add(gr[i],i==0||i==3?g:-g);
    }
    stats[0]=flips;stats[1]=diff;
    *result=total;
    return 0;
}
int compare(const Model *a,const Model *b,uint64_t seed,int deals,int *scores){
    Random rng{seed};
    const Model *sides[2]={a,b};
    for(int i=0;i<deals;++i){
        Table t; t.deal(rng,2+i%13);
        scores[2*i]=game(t,rng,sides,nullptr,1);
        std::swap(sides[0],sides[1]);
        scores[2*i+1]=-game(t,rng,sides,nullptr,1);
        std::swap(sides[0],sides[1]);
    }
    return 0;
}
int select_native(const Model *model,int level,int firstSeat,const Move *history,
                  int steps,const byte *cards,int n,Move *out,float *logits,int *size){
    Public p; p.level=level;p.seat=firstSeat;
    for(int i=0;i<steps;++i)p.play(history[i]);
    Hand h;
    for(int i=0;i<n;++i)h.add(cards[i],level);
    if(p.seat>=4||p.counts[p.seat]!=h.size)return -1;
    Scores scores;
    List moves;
    Generator(h,p.level,p.target).fill(moves);
    int chosen=scores.eval(moves,*model,p,h);
    for(int i=0;i<moves.count;++i){
        out[i]=moves.a[i];out[i].canonical();
        logits[i]=scores.n>1?scores.logit[i]:i==chosen?100.f:-100.f;
    }
    *size=moves.count;
    return chosen;
}
}
