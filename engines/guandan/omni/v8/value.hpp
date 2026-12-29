#pragma once
#include "counter.hpp"
namespace gd {
struct ReturnModel {
    float w1[160][96], b1[96], w2[96][64], b2[64], w3[64][6], b3[6];
    template<int N,int M>
    static void layer(const float *x,const float (&w)[N][M],const float *b,float *y,bool nonlinear){
        std::copy_n(b,M,y);
        for(int i=0;i<N;++i){
            float v=x[i];
            if(v!=0)for(int j=0;j<M;++j)y[j]+=v*w[i][j];
        }
        if(nonlinear)for(int j=0;j<M;++j)y[j]/=1+std::exp(-y[j]);
    }
    float predict(const Row &r,float *prob)const{
        float a[96],b[64];
        layer(r.x,w1,b1,a,true);layer(a,w2,b2,b,true);layer(b,w3,b3,prob,false);
        float peak=*std::max_element(prob,prob+6);
        float total=0,result=0;
        constexpr float value[]={-4,-3,-2,2,3,4};
        for(int i=0;i<6;++i)total+=(prob[i]=std::exp(prob[i]-peak));
        for(int i=0;i<6;++i)result+=value[i]*(prob[i]/=total);
        return result;
    }
};
static_assert(sizeof(ReturnModel)==22054*sizeof(float));
} // namespace gd
extern "C" float predict(const gd::ReturnModel *model,const gd::Row *row,float *prob){
    return model->predict(*row,prob);
}
