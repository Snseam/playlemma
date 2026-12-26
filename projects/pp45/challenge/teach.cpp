// Offline teacher only. Emits synthetic, public-observation regression examples.
// The playing student library has no link or include dependency on this teacher.
#include "sim.cpp"
#include <random>
#include <cstdio>
#include <cstdlib>
using namespace std;

struct Row {
    H hand,pool,action;
    int enemy,kind,rank,n,k,lastkind,lastrank,lastn,lastk;
    int pass[8];
    float score;
};
static_assert(sizeof(Row)==96);
int main(int argc,char**argv){
 if(argc!=6)return 2;
 vector<float>w(140417);
 FILE* in=fopen(argv[1],"rb"); if(!in || fread(w.data(),4,w.size(),in)!=w.size())return 3;
 fclose(in);init(w.data());
 FILE* out=fopen(argv[2],"wb");if(!out)return 4;
 mt19937_64 rng(strtoull(argv[3],nullptr,10)); int deals=atoi(argv[4]); int top=atoi(argv[5]);
 vector<int> deck;for(int i=0;i<13;i++)for(int k=0;k<cnt(DECK,i);k++)deck.push_back(i);
 long long choices=0,rows=0;
 for(int t=0;t<deals;t++){
    shuffle(deck.begin(),deck.end(),rng);
    H hs[2]={}; for(int i=0;i<30;i++)hs[i/15]+=unit(deck[i]);
    H played=0;Move last=Free;Pass passes[2]={emptyPass,emptyPass};
    for(int p=0;hs[0]&&hs[1];p=1-p){
        int o=1-p,n=sizeH(hs[o]);H h=hs[p],pool=DECK-played-h;
        vector<Move> moves;
        for(auto m:gen(h,last.kind))if(allow(m,n,h,last))moves.push_back(m);
        if(moves.empty()){observe(passes[p],last);last=Free;continue;}
        Move m=moves.front();
        if(moves.size()>1){
            vector<pair<float,int>> order;
            for(int j=0;j<int(moves.size());j++)
                order.push_back({-float(net(h,pool,n,last,passes[o],moves[j])),j});
            sort(order.begin(),order.end());
            int take=min(int(order.size()),top);
            if(take<int(order.size()))shuffle(order.begin()+take/2,order.end(),rng);
            m=moves[order[0].second];
            if(rng()%100<12)m=moves[order[rng()%min(take,5)].second];
            if(rng()%100<3)m=moves[rng()%moves.size()];
            // Keep an equal budget of top and diverse legal alternatives.
            unsigned short count=take;fwrite(&count,2,1,out);
            for(int i=0;i<take;i++){
                auto a=moves[order[i].second];
                Row r={h,pool,a.cards,n,a.kind,a.rank,a.n,a.k,last.kind,last.rank,last.n,last.k,{},-order[i].first};
                copy(passes[o].begin(),passes[o].end(),r.pass);
                fwrite(&r,sizeof(r),1,out);
            }
            rows+=take;choices++;
        }
        hs[p]-=m.cards;played+=m.cards;last=m;
    }
    if(!(t%100))clearCache();
 }
 fclose(out);printf("%d deals %lld groups %lld rows\n",deals,choices,rows);
}
