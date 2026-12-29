#pragma once
// Import the frozen V9 forward pass and its candidate encoder, never a roll-out.
#include "../v9/student.cpp"

namespace ten {
using namespace student;
struct Prior {
    Parameters first;
    Network second;
};
static_assert(sizeof(Prior)==624644);

struct Choices {
    List moves;
    int id[MAX_ALTS],n=0,best=0;
    Features features[MAX_ALTS];
    double score[MAX_ALTS]={};
    const Move &operator[](int i) const {return moves.a[id[i]];}

    void read(const Prior &prior,const Public &p,const Hand &h,const Recent &hist){
        Generator(h,p.level,p.target).fill(moves);
        float first[MAX_ALTS];
        policy(prior.first,p,h,hist,moves,id,first,n,features);
        best=0;
        if(n<=1)return;
        const float *w=prior.first.weights;
        for(int i=0;i<n;++i){
            float y[3];
            prior.second.forward(features[i],y);
            float a=features[i].x[64]*20.f,v=features[i].x[160]*4.f;
            float ally=2.f/(1.f+std::exp(-y[2]))-1;
            float second=w[0]*y[0]+w[1]*a+w[2]*v+w[3]*(y[1]+.12f*(a+10*v))+w[4]*ally;
            score[i]=(double(first[i])+second)*.5;
            if(score[i]>score[best])best=i;
        }
    }
};
} // namespace ten
