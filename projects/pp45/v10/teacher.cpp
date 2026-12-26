// CPU inference for the frozen AxisTeacher. Inputs contain public observations.
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using Vec=std::vector<float>;
using Store=std::unordered_map<std::string,Vec>;
thread_local std::string last_error;
constexpr int D=192, INNER=128, HEADS=4, HD=32, FF=384, NR=14;

struct SingleThread {
    BLAS_THREADING previous;
    SingleThread():previous(BLASGetThreading()) {
        if(BLASSetThreading(BLAS_THREADING_SINGLE_THREADED)!=0)
            throw std::runtime_error("Accelerate single-thread mode unavailable");
    }
    ~SingleThread(){BLASSetThreading(previous);}
};

const Vec& weight(const Store& s,const std::string& name,size_t n){
    auto i=s.find(name);
    if(i==s.end() || i->second.size()!=n)
        throw std::runtime_error("Missing or wrong-sized weight "+name);
    return i->second;
}

Vec linear(const Store& s,const std::string& name,const float* x,int rows,int in,int out){
    const auto& w=weight(s,name+".weight",size_t(in)*out);
    const auto& b=weight(s,name+".bias",out);
    Vec y(size_t(rows)*out);
    if(!rows)return y;
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,rows,out,in,
                1.f,x,in,w.data(),in,0.f,y.data(),out);
    for(int i=0;i<rows;i++)for(int j=0;j<out;j++)y[size_t(i)*out+j]+=b[j];
    return y;
}

void relu(Vec& v){for(float &x:v)x=std::max(0.f,x);}
void add(Vec& a,const Vec& b){
    if(a.size()!=b.size())throw std::runtime_error("Internal residual dimensions");
    for(size_t i=0;i<a.size();i++)a[i]+=b[i];
}
Vec norm(const Store& s,const std::string& name,const Vec& x,int width=D){
    const auto& w=weight(s,name+".weight",width);
    const auto& b=weight(s,name+".bias",width);
    Vec y(x.size());
    for(size_t k=0;k<x.size();k+=width){
        float mean=0.f;
        for(int j=0;j<width;j++)mean+=x[k+j];
        mean/=width;
        float variance=0.f;
        for(int j=0;j<width;j++){float d=x[k+j]-mean;variance+=d*d;}
        float scale=1.f/std::sqrt(variance/width+1e-5f);
        for(int j=0;j<width;j++)y[k+j]=(x[k+j]-mean)*scale*w[j]+b[j];
    }
    return y;
}

Vec attend(const Store& s,const std::string& name,const Vec& context,int start,int count){
    const int n=int(context.size())/D;
    Vec q=linear(s,name+".query",context.data()+size_t(start)*D,count,D,INNER);
    Vec k=linear(s,name+".key",context.data(),n,D,INNER);
    Vec v=linear(s,name+".value",context.data(),n,D,INNER);
    Vec scores(size_t(count)*n),value(size_t(count)*INNER);
    constexpr float scale=1.f/5.6568542494923801952f;
    for(int h=0;h<HEADS;h++){
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,count,n,HD,
                    scale,q.data()+h*HD,INNER,k.data()+h*HD,INNER,
                    0.f,scores.data(),n);
        for(int i=0;i<count;i++){
            float* row=scores.data()+size_t(i)*n;
            float peak=*std::max_element(row,row+n);
            for(int j=0;j<n;j++)row[j]-=peak;
        }
        int total=count*n;
        vvexpf(scores.data(),scores.data(),&total);
        for(int i=0;i<count;i++){
            float* row=scores.data()+size_t(i)*n;
            float sum=0.f;
            for(int j=0;j<n;j++)sum+=row[j];
            for(int j=0;j<n;j++)row[j]/=sum;
        }
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,count,HD,n,
                    1.f,scores.data(),n,v.data()+h*HD,INNER,
                    0.f,value.data()+h*HD,INNER);
    }
    return linear(s,name+".out",value.data(),count,INNER,D);
}

struct Teacher {
    Store s;

    explicit Teacher(Store data):s(std::move(data)){}

    Vec predict(const float* ranks,const float* history,int nt,const float* global,
                const float* actions,int count)const{
        const int n=NR+nt+1;
        Vec rank=linear(s,"rank_in",ranks,13,16,D);
        Vec g=linear(s,"global_in",global,1,32,D);
        rank.insert(rank.end(),g.begin(),g.end());
        add(rank,weight(s,"rank_pos",NR*D));
        Vec time=weight(s,"history_summary",D);
        Vec hist=linear(s,"history_in",history,nt,64,D);
        time.insert(time.end(),hist.begin(),hist.end());
        const auto& pos=weight(s,"time_pos",33*D);
        for(size_t i=0;i<time.size();i++)time[i]+=pos[i];
        Vec whole(size_t(n)*D);
        for(int b=0;b<4;b++){
            const std::string p="blocks."+std::to_string(b);
            std::copy(rank.begin(),rank.end(),whole.begin());
            std::copy(time.begin(),time.end(),whole.begin()+NR*D);
            Vec context=norm(s,p+".rank_norm",whole);
            add(rank,attend(s,p+".rank_attn",context,0,NR));
            std::copy(rank.begin(),rank.end(),whole.begin());
            context=norm(s,p+".time_norm",whole);
            add(time,attend(s,p+".time_attn",context,NR,nt+1));
            std::copy(time.begin(),time.end(),whole.begin()+NR*D);
            context=norm(s,p+".ff_norm",whole);
            Vec gate=linear(s,p+".ff.gate",context.data(),n,D,FF);
            Vec up=linear(s,p+".ff.up",context.data(),n,D,FF);
            Vec exponent(gate.size());
            for(size_t i=0;i<gate.size();i++)exponent[i]=-gate[i];
            int total=int(exponent.size());
            vvexpf(exponent.data(),exponent.data(),&total);
            for(size_t i=0;i<gate.size();i++)gate[i]=gate[i]/(1.f+exponent[i])*up[i];
            add(whole,linear(s,p+".ff.down",gate.data(),n,FF,D));
            std::copy(whole.begin(),whole.begin()+NR*D,rank.begin());
            std::copy(whole.begin()+NR*D,whole.end(),time.begin());
        }
        Vec pooled(3*D);
        std::copy(rank.begin()+13*D,rank.end(),pooled.begin());
        std::copy(time.begin(),time.begin()+D,pooled.begin()+D);
        for(int j=0;j<D;j++){
            float sum=0.f;
            for(int i=0;i<13;i++)sum+=rank[size_t(i)*D+j];
            pooled[2*D+j]=sum/13.f;
        }
        Vec state=linear(s,"state_in",pooled.data(),1,3*D,256);relu(state);
        Vec x=linear(s,"state_blocks.0.fc1",state.data(),1,256,256);relu(x);
        add(state,linear(s,"state_blocks.0.fc2",x.data(),1,256,256));relu(state);
        Vec u=linear(s,"state_out",state.data(),1,256,64);relu(u);
        Vec v=linear(s,"action_in",actions,count,128,64);relu(v);
        v=linear(s,"action_out",v.data(),count,64,64);relu(v);
        Vec joint(size_t(count)*192);
        for(int i=0;i<count;i++)for(int j=0;j<64;j++){
            const float a=v[size_t(i)*64+j];
            joint[size_t(i)*192+j]=u[j];
            joint[size_t(i)*192+64+j]=a;
            joint[size_t(i)*192+128+j]=u[j]*a;
        }
        x=linear(s,"joint_in",joint.data(),count,192,32);relu(x);
        return linear(s,"joint_out",x.data(),count,32,3);
    }
};
}

extern "C" {
const char* teacher_error(){return last_error.c_str();}

void* teacher_create(const char** names,const float** values,const int64_t* sizes,int n){
    try{
        last_error.clear();
        if(n<=0 || !names || !values || !sizes)throw std::runtime_error("Empty checkpoint");
        Store s;
        for(int i=0;i<n;i++){
            if(!names[i] || !values[i] || sizes[i]<=0 || sizes[i]>20000000)
                throw std::runtime_error("Invalid checkpoint tensor");
            if(!s.emplace(names[i],Vec(values[i],values[i]+sizes[i])).second)
                throw std::runtime_error("Duplicate checkpoint tensor");
        }
        return new Teacher(std::move(s));
    }catch(const std::exception& e){last_error=e.what();return nullptr;}
}

void teacher_destroy(void* handle){delete static_cast<Teacher*>(handle);}

int teacher_predict(void* handle,const float* ranks,const float* history,int nt,
                    const float* global,const float* actions,int count,float* output){
    try{
        last_error.clear();
        if(!handle || !ranks || !global || nt<0 || nt>32 || count<0 ||
           (nt&&!history) || (count&&(!actions||!output)))
            throw std::runtime_error("Invalid teacher input dimensions or pointers");
        if(!count)return 0;
        SingleThread threading;
        Vec y=static_cast<const Teacher*>(handle)->predict(ranks,history,nt,global,actions,count);
        std::memcpy(output,y.data(),y.size()*sizeof(float));
        return 0;
    }catch(const std::exception& e){last_error=e.what();return -1;}
}
}
