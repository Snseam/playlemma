#include "encode.hpp"
#include "sample.hpp"

using namespace ten;
extern "C" int width(){return sizeof(Example);}
extern "C" int extract(const Prior *prior,const Example *examples,int count,Input *out,int *labels){
    for(int i=0;i<count;++i){
        const auto &e=examples[i];
        const Public &p=e.pub;
        Hand h;
        if(p.seat>=4||p.counts[p.seat]>27)return -1;
        for(int j=0;j<p.counts[p.seat];++j)h.add(e.hand[j],p.level);
        Choices v;
        v.read(*prior,p,h,e.recent);
        Outside outside(p,h);
        if(v.n<2||e.candidates[0]==e.candidates[1])return -2;
        for(int j=0;j<2;++j){
            int a=e.candidates[j];
            if(a>=v.n)return -3;
            out[2*i+j]=encode(p,h,e.recent,outside,v,a);
            const auto &z=e.outcome[j];
            if(z.control>3||z.net==0||z.net<-3||z.net>3||z.rank>3)return -4;
            int *y=labels+7*(2*i+j);
            y[0]=z.regular;y[1]=z.bomb;y[2]=z.out;y[3]=z.control;
            y[4]=z.rank;y[5]=z.net;y[6]=e.population;
        }
    }
    return count;
}
