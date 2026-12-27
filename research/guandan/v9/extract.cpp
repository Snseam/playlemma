#include "features.hpp"
using namespace student;

extern "C" int width(){return sizeof(Record);}

// Encoders receive only hand, public information and the current candidate.
// Chosen move, terminal returns and number of continuations are labels only.
extern "C" int extract(const Model *actor,const ReturnModel *critic,const Record *data,
                       int count,int capacity,Features *features,float *labels,int *sizes){
    int pos=0;
    for(int i=0;i<count;++i){
        const Record &r=data[i];
        if(r.n<2 || r.n>MAX_ALTS || !r.trials || r.trials>40 || r.teacher>=r.n ||
           r.p.seat>=4 || r.p.counts[r.p.seat]>27 || pos+r.n>capacity)return -1;
        Hand h;
        for(int j=0;j<r.p.counts[r.p.seat];++j)h.add(r.hand[j],r.p.level);
        List list;
        for(int j=0;j<r.n;++j)list.emit(r.options[j]);
        Scores sc;
        sc.eval(list,*actor,r.p,h);
        if(sc.n!=r.n)return -2;
        Context ctx(r.p,h,r.trail);
        float top=0;
        sizes[i]=r.n;
        for(int j=0;j<r.n;++j,++pos){
            auto basic=describe(r.p,h,list,sc,j);
            float prob[6];
            float q=critic->predict(basic,prob);
            float value=sc.logit[j]+10*q;
            if(j==0)top=value;
            if(value>top+1.e-4f)return -3;
            features[pos]=ctx.encode(list,sc,j,basic,q,value-top,j==0);
            float *y=labels+pos*6;
            y[0]=float(r.net[j])/r.trials;
            y[1]=float(r.wins[j])/r.trials;
            y[2]=j==r.teacher;
            y[3]=q;
            y[4]=sc.logit[j];
            y[5]=r.trials;
        }
    }
    return pos;
}
