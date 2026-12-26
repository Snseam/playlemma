#include <algorithm>
#include <cmath>
extern "C" {
void forward(const float* x,const float* w,float* logits,float* kicks,float* value){
 float a[256],b[256];
 auto layer=[](const float* x,int n,int m,const float* w,float* y,bool relu){
  const float* bias=w+n*m;
  for(int j=0;j<m;j++){
   float z=bias[j];for(int i=0;i<n;i++)z+=x[i]*w[j*n+i];
   y[j]=relu?std::max(0.f,z):z;
  }
 };
 layer(x,80,256,w,a,true);w+=81*256;
 layer(a,256,256,w,b,true);w+=257*256;
 layer(b,256,294,w,logits,false);w+=257*294;
 layer(b,256,1,w,value,false);w+=257;
 layer(b,256,13,w,kicks,false);
}
}
