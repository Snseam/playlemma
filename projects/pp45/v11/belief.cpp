// Fixed-size subsets of physical unseen cards. Every row is uniformly marginal
// after a uniform physical-card permutation, including the balanced designs.
#include <cstdint>
#include <vector>
#include <algorithm>
struct Rng {
    uint64_t s;
    uint64_t next(){uint64_t z=(s+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
    uint64_t below(uint64_t n){uint64_t x,threshold=-n%n;do{x=next();}while(x<threshold);return x%n;}
};
static uint64_t comb(int n,int k){if(k<0||k>n)return 0;uint64_t v=1;for(int j=1;j<=k;j++)v=v*(n-j+1)/j;return v;}
static uint64_t bitpick(uint64_t bits,Rng& rng){int n=__builtin_popcountll(bits),k=rng.below(n);while(k--)bits&=bits-1;return bits&-bits;}
extern "C" int belief_sample(const int* physical,int N,int K,int count,int method,uint64_t seed,uint64_t* out){
    if(N<2||N>45||K<1||K>N||count<0||count>65536||method<0||method>5)return -1;
    for(int i=0;i<N;i++)if(physical[i]<0||physical[i]>=13)return -2;
    Rng rng{seed};std::vector<int> cards(physical,physical+N);
    auto shuffle=[&](){for(int i=N-1;i>0;i--)std::swap(cards[i],cards[rng.below(i+1)]);};
    auto from=[&](int offset){uint64_t h=0;for(int j=0;j<K;j++)h+=1ULL<<(3*cards[(offset+j)%N]);return h;};
    if(method>=4){
        int threshold=method==4?9:10;
        std::vector<int> hi,lo;
        for(int r:cards)(r>=threshold?hi:lo).push_back(r);
        uint64_t total=comb(N,K),shift=rng.below(total);
        for(int j=0;j<count;j++){
            uint64_t u=(shift+(uint64_t(j)*total/count))%total,sum=0;int h=0;
            for(;h<=K;h++){sum+=comb(hi.size(),h)*comb(lo.size(),K-h);if(u<sum)break;}
            if(h>K)return -3;
            for(int k=int(hi.size())-1;k>0;k--)std::swap(hi[k],hi[rng.below(k+1)]);
            for(int k=int(lo.size())-1;k>0;k--)std::swap(lo[k],lo[rng.below(k+1)]);
            uint64_t value=0;
            for(int k=0;k<h;k++)value+=1ULL<<(3*hi[k]);
            for(int k=0;k<K-h;k++)value+=1ULL<<(3*lo[k]);
            out[j]=value;
        }return count;
    }
    if(method<2){
        for(int j=0;j<count;j++){
            if(method==0||j%2==0)shuffle();
            out[j]=from(method==1&&j%2?N-K:0);
        }return count;
    }
    std::vector<uint64_t> rows(count);
    for(int j=0;j<count;j++)for(int k=0;k<K;k++){
        int start=method==2?(int64_t(j)*N/count):(int64_t(j)*K%N);
        rows[j]|=1ULL<<((start+k)%N);
    }
    if(method==3&&count>1){
        // Random 2x2 trades preserve each row's size and physical-card column
        // totals. Row marginal uniformity needs only the final independent
        // random permutation, not convergence of this switching chain.
        for(int t=0;t<std::max(64,count*32);t++){
            int a=rng.below(count),b=rng.below(count);if(a==b)continue;
            uint64_t x=rows[a]&~rows[b],y=rows[b]&~rows[a];if(!x||!y)continue;
            uint64_t swap=bitpick(x,rng)|bitpick(y,rng);rows[a]^=swap;rows[b]^=swap;
        }
    }
    shuffle();
    for(int j=0;j<count;j++){
        uint64_t h=0,bits=rows[j];while(bits){int i=__builtin_ctzll(bits);h+=1ULL<<(3*cards[i]);bits&=bits-1;}out[j]=h;
    }return count;
}
