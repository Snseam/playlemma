// Inference only. Read the public history, construct static features and score
// current legal representatives. No hidden allocation or future play here.
#include "features.hpp"
using namespace student;

namespace {
struct Network {
    float w1[F][160],b1[160],w2[160][96],b2[96],w3[96][48],b3[48],w4[48][3],b4[3];
    void forward(const Features &a,float *out)const{
        float x[160],y[96],z[48];
        ReturnModel::layer(a.x,w1,b1,x,true);
        ReturnModel::layer(x,w2,b2,y,true);
        ReturnModel::layer(y,w3,b3,z,true);
        ReturnModel::layer(z,w4,b4,out,false);
    }
};

struct Parameters {
    Model actor;
    ReturnModel value;
    Network net;
    float weights[5];
};
static_assert(sizeof(Parameters)==(1104+22054+F*160+160+160*96+96+96*48+48+48*3+3+5)*4);

int policy(const Parameters &params,const Public &p,const Hand &h,const Recent &trail,
           const List &moves,int *indices,float *scores,int &n,Features *features){
    Scores base;
    int fast=base.eval(moves,params.actor,p,h);
    n=1;indices[0]=fast;scores[0]=0;
    if(base.n<=1)return fast;
    Row basic[512];
    float value[512],prior[512];
    int ranking[512];
    for(int i=0;i<base.n;++i){
        basic[i]=describe(p,h,moves,base,i);
        float pr[6];
        value[i]=params.value.predict(basic[i],pr);
        prior[i]=base.logit[i]+10*value[i];
        ranking[i]=i;
    }
    std::sort(ranking,ranking+base.n,[&](int a,int b){
        return prior[a]!=prior[b]?prior[a]>prior[b]:a<b;
    });
    const int best=ranking[0];
    int remaining=p.counts[0]+p.counts[1]+p.counts[2]+p.counts[3];
    const int cap=remaining>70?5:remaining>42?7:MAX_ALTS;
    const float limit=remaining>70?10.f:remaining>40?14.f:24.f;
    n=0;
    auto add=[&](int i){
        if(n>=cap || prior[best]-prior[i]>limit)return;
        const Move &m=moves.a[i];
        for(int j=0;j<n;++j){
            const Move &f=moves.a[indices[j]];
            if(m.kind==f.kind && m.rank==f.rank && m.len==f.len && m.pair==f.pair)
                return;
        }
        indices[n++]=i;
    };
    add(best);
    if(p.target.kind){
        add(0);
        for(int j=0;j<base.n;j++)if(moves.a[ranking[j]].kind>=BOMB){
            add(ranking[j]);break;
        }
    }
    for(int j=1;j<base.n && n<cap;++j)add(ranking[j]);
    if(n==1)return best;
    Context context(p,h,trail);
    const float *w=params.weights;
    int selected=0;
    for(int k=0;k<n;++k){
        int i=indices[k];
        Features x=context.encode(moves,base,i,basic[i],value[i],prior[i]-prior[best],k==0);
        if(features)features[k]=x;
        float output[3];
        params.net.forward(x,output);
        float win=2.f/(1+std::exp(-output[2]))-1;
        scores[k]=w[0]*output[0]+w[1]*base.logit[i]+w[2]*value[i]
                 +w[3]*(output[1]+.12f*prior[i])+w[4]*win;
        if(scores[k]>scores[selected])selected=k;
    }
    return indices[selected];
}
}

extern "C" int parameter_bytes(){return sizeof(Parameters);}
extern "C" void forward(const Parameters *params,const Features *x,float *y){
    params->net.forward(*x,y);
}

extern "C" int infer(const Parameters *params,int level,int firstSeat,const Move *past,
                     int steps,const byte *cards,int count,int seat,Move *out,
                     float *scores,int *size,Features *features){
    if(level<2||level>14||count<1||count>27||steps<0||steps>=440||
       firstSeat<0||firstSeat>3||seat<0||seat>3)return -1;
    Public p;p.level=level;p.seat=firstSeat;
    Recent trail;
    for(int i=0;i<steps;++i){
        if(p.seat>=4||past[i].kind>KINGS||past[i].len>10)return -2;
        trail.record(p,past[i]);p.play(past[i]);
    }
    if(p.seat!=seat||p.counts[p.seat]!=count)return -3;
    Hand h;
    for(int i=0;i<count;++i)h.add(cards[i],level);
    List moves;Generator(h,level,p.target).fill(moves);
    int indices[MAX_ALTS],n;
    int best=policy(*params,p,h,trail,moves,indices,scores,n,features);
    *size=n;
    int chosen=-1;
    for(int i=0;i<n;++i){
        out[i]=moves.a[indices[i]];
        out[i].canonical();
        if(indices[i]==best)chosen=i;
    }
    return chosen;
}
