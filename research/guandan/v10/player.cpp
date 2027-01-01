// Inference: no allocation, game rollout or endgame solver is linked.
#include "encode.hpp"
namespace ten {
constexpr int OUTPUTS=38;
struct Prediction {float prob[OUTPUTS];};
inline void normalize(float *x,int n){
    float peak=*std::max_element(x,x+n),norm=0;
    for(int i=0;i<n;++i)norm+=(x[i]=std::exp(x[i]-peak));
    for(int i=0;i<n;++i)x[i]/=norm;
}
struct Trained {
    float a[DIMS][144],ab[144],b[144][96],bb[96],joint[96][28],jb[28];
    float value[124][64],vb[64],end[64][10],eb[10];
    void forward(const Input &x,Prediction &out)const{
        float hidden[144],shared[124],last[64],y[10];
        ReturnModel::layer(x.x,a,ab,hidden,true);
        ReturnModel::layer(hidden,b,bb,shared,true);
        ReturnModel::layer(shared,joint,jb,out.prob,false);
        for(int i=0;i<24;i+=8)normalize(out.prob+i,8);
        normalize(out.prob+24,4);
        std::copy_n(out.prob,28,shared+96);
        ReturnModel::layer(shared,value,vb,last,true);
        ReturnModel::layer(last,end,eb,y,false);
        normalize(y,6);normalize(y+6,4);
        std::copy_n(y+6,4,out.prob+28);
        std::copy_n(y,6,out.prob+32);
    }
};
static_assert(sizeof(Trained)==350552);
struct Settings {
    float anchor,bonus,disagreement,minimum;
};
struct Result {
    Move m;
    float score,prior;
    Prediction forecast;
};
static_assert(sizeof(Result)==176);
inline float value(const Prediction &z,float bonus){
    const float *x=z.prob;
    // Mean signed team levels, plus two estimates of which team is first.
    float team=x[28]+x[30]-x[29]-x[31];
    return 3*(x[37]-x[32])+2*(x[36]-x[33])+x[35]-x[34]
           +.5f*bonus*(team+x[37]+x[36]+x[35]-x[34]-x[33]-x[32]);
}

int select(const Trained *nets,const Settings &cfg,const Public &p,const Hand &h,
           const Recent &recent,const Choices &v,Result *out,Input *inputs){
    for(int i=0;i<v.n;++i){
        out[i]={};out[i].m=v[i];out[i].m.canonical();out[i].prior=v.score[i];
    }
    if(v.n==1)return 0;
    Outside o(p,h);
    float pred[MAX_ALTS][2];
    for(int i=0;i<v.n;++i){
        Input x=encode(p,h,recent,o,v,i);
        if(inputs)inputs[i]=x;
        for(int j=0;j<2;++j){
            Prediction z;
            nets[j].forward(x,z);
            pred[i][j]=value(z,cfg.bonus);
            for(int k=0;k<OUTPUTS;++k)out[i].forecast.prob[k]+=.5f*z.prob[k];
        }
    }
    int pick=v.best;
    for(int i=0;i<v.n;++i)if(i!=v.best){
        float d0=pred[i][0]-pred[v.best][0],d1=pred[i][1]-pred[v.best][1];
        out[i].score=.5f*(d0+d1)-cfg.disagreement*std::abs(d0-d1)
                     +cfg.anchor*(v.score[i]-v.score[v.best])-cfg.minimum;
        if(out[i].score>out[pick].score)pick=i;
    }
    return pick;
}
}

extern "C" int choose10(const ten::Prior *prior,const ten::Trained *nets,
                         const ten::Settings *settings,int level,int start,const Move *past,
                         int length,const byte *hand,int count,int seat,
                         ten::Result *output,int *n,ten::Input *features){
    if(level<2||level>14||start<0||start>=4||length<0||length>=440||
       count<=0||count>27||seat<0||seat>3)return -1;
    Public p;p.seat=start;p.level=level;
    Recent recent;
    for(int i=0;i<length;++i){
        if(p.seat>=4||past[i].kind>KINGS||past[i].len>10)return -2;
        recent.record(p,past[i]);p.play(past[i]);
    }
    if(p.seat!=seat||p.counts[seat]!=count)return -3;
    Hand h;
    for(int i=0;i<count;++i)h.add(hand[i],level);
    ten::Choices v;
    v.read(*prior,p,h,recent);
    *n=v.n;
    return ten::select(nets,*settings,p,h,recent,v,output,features);
}
