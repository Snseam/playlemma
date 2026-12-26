// The real hidden hands drive the referee only. Scorers and features receive
// each acting player's own hand and the public transcript exclusively.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <filesystem>
#include <fstream>
#include <string>
#include <numeric>
#include <set>
#include "../challenge/encode.hpp"
namespace teacher {
#include "../challenge/sim.cpp"
}
namespace rootmodel {
#include "../challenge/student.cpp"
}
#include "features.hpp"
namespace fs=std::filesystem;
struct Files {
 FILE *ranks,*global,*hist,*actions,*q,*sizes,*audit;
 static FILE* open(const fs::path& p,const char* n){FILE*f=fopen((p/n).c_str(),"wb");if(!f)throw std::runtime_error("Cannot create output");return f;}
 Files(const fs::path&p):ranks(open(p,"ranks.bin")),global(open(p,"global.bin")),hist(open(p,"hist.bin")),actions(open(p,"actions.bin")),q(open(p,"q.bin")),sizes(open(p,"sizes.bin")),audit(open(p,"audit.jsonl")){}
 ~Files(){for(FILE*f:{ranks,global,hist,actions,q,sizes,audit})if(f)fclose(f);}
};
template<class T>void put(FILE*f,const T*p,size_t n){if(n&&fwrite(p,sizeof(T),n,f)!=n)throw std::runtime_error("Short write");}
std::vector<float> read(const char*p,size_t n){FILE*f=fopen(p,"rb");if(!f)throw std::runtime_error("Missing weights");std::vector<float>w(n);if(fread(w.data(),4,n,f)!=n||fgetc(f)!=EOF){fclose(f);throw std::runtime_error("Weights size");}fclose(f);return w;}
teacher::Move teacher_move(Move m){return {m.cards,m.kind,m.rank,m.n,m.k};}
void pm(FILE*f,Move m){fprintf(f,"[%llu,%d,%d,%d,%d]",(unsigned long long)m.cards,m.kind,m.rank,m.n,m.k);}
void audit(FILE*f,uint64_t group,H h,H unseen,int enemy,int seat,Move target,const int*pass,
 const std::vector<int>&actors,const Moves&hist,const Moves&actions,const std::vector<float>&q){
 fprintf(f,"{\"group\":%llu,\"hand\":%llu,\"unseen\":%llu,\"enemy\":%d,\"seat\":%d,\"target\":",(unsigned long long)group,(unsigned long long)h,(unsigned long long)unseen,enemy,seat);
 pm(f,target);fprintf(f,",\"pass16\":[");for(int i=0;i<16;i++)fprintf(f,"%s%d",i?",":"",pass[i]);
 fprintf(f,"],\"history\":[");for(size_t i=0;i<hist.size();i++){if(i)fputc(',',f);fprintf(f,"[%d,",actors[i]);pm(f,hist[i]);fputc(']',f);}
 fprintf(f,"],\"actions\":[");for(size_t i=0;i<actions.size();i++){if(i)fputc(',',f);pm(f,actions[i]);}
 fprintf(f,"],\"q\":[");for(size_t i=0;i<actions.size();i++)fprintf(f,"%s[%.9g,%.9g]",i?",":"",q[2*i],q[2*i+1]);fprintf(f,"]}\n");
}
int main(int argc,char**argv){try{
 if(argc!=9){fprintf(stderr,"generate TEACHER ROOT OUT SEED DEALS CAP EXPLORE ROOT_FRACTION\n");return 2;}
 uint16_t endian=1;if(*(unsigned char*)&endian!=1)throw std::runtime_error("Little endian required");
 auto tw=read(argv[1],140417),rw=read(argv[2],59649);teacher::init(tw.data());rootmodel::params=rw.data();
 fs::path dir=argv[3];if(!fs::is_directory(dir))throw std::runtime_error("Output directory missing");
 uint64_t seed=strtoull(argv[4],nullptr,10);int deals=atoi(argv[5]),cap=atoi(argv[6]);double explore=atof(argv[7]),fraction=atof(argv[8]);
 if(deals<1||cap<2||cap>512||explore<0||explore>1||fraction<0||fraction>1)throw std::runtime_error("Invalid options");
 std::mt19937_64 rng(seed);std::uniform_real_distribution<double>uniform(0,1);
 std::vector<int>deck;for(int r=0;r<13;r++)for(int j=0;j<cnt(DECK,r);j++)deck.push_back(r);
 uint64_t groups=0,rows=0,events=0,passes=0,candidates=0,explored=0,root_decisions=0,root_seats=0,teacher_seats=0;int longest=0;
 Files out(dir);
 for(int game=0;game<deals;game++){
  std::shuffle(deck.begin(),deck.end(),rng);H hs[2]={};for(int j=0;j<30;j++)hs[j/15]+=unit(deck[j]);
  H played=0;Move last=Free;Pass observed[2]={emptyPass,emptyPass};Moves history;std::vector<int>actors;
  bool policy[2]={uniform(rng)<fraction,uniform(rng)<fraction};for(bool b:policy)b?root_seats++:teacher_seats++;
  for(int p=int(rng()%2);hs[0]&&hs[1];p=1-p){
   if(history.size()>90)throw std::runtime_error("Unterminated game");
   int o=1-p,n=sizeH(hs[o]);H h=hs[p],unseen=DECK-played-h;Moves moves;
   for(auto m:gen(h,last.kind))if(allow(m,n,h,last)){
    if(m.kind==PLANE)m.k=std::max(2,m.n/5);
    else if(m.kind==STRAIGHT)m.k=m.n;
    else if(m.kind==PAIRS)m.k=m.n/2;
    else m.k=1;
    moves.push_back(m);
   }
   Move chosen=Free;
   if(!moves.empty()){
    int actual=0;
    if(moves.size()>1){
     std::vector<float>tq(moves.size()),rq(moves.size());std::vector<int>a(moves.size()),b;
     std::iota(a.begin(),a.end(),0);b=a;
     for(size_t j=0;j<moves.size();j++){
      tq[j]=float(teacher::net(h,unseen,n,teacher_move(last),observed[o],teacher_move(moves[j])));
      rq[j]=rootmodel::student(h,unseen,n,last,observed[o],moves[j]);
      if(!std::isfinite(tq[j])||!std::isfinite(rq[j]))throw std::runtime_error("Nonfinite label");
     }
     std::stable_sort(a.begin(),a.end(),[&](int i,int j){return tq[i]>tq[j];});
     std::stable_sort(b.begin(),b.end(),[&](int i,int j){return rq[i]>rq[j];});
     actual=policy[p]?b[0]:a[0];root_decisions+=policy[p];
     if(uniform(rng)<explore){actual=int(rng()%moves.size());explored++;}
     std::vector<int>keep;std::vector<bool>taken(moves.size());
     auto add=[&](int j){if(int(keep.size())<cap&&!taken[j]){taken[j]=true;keep.push_back(j);}};
     add(a[0]);add(b[0]);add(actual);
     for(int j=1;j<std::min(6,int(moves.size()));j++){add(a[j]);add(b[j]);}
     std::set<std::pair<int,int>>families;auto random=a;std::shuffle(random.begin(),random.end(),rng);
     for(int j:random)if(families.insert({moves[j].kind,moves[j].n}).second)add(j);
     for(int j:random)add(j);
     Moves selected;std::vector<float>q;for(int j:keep){selected.push_back(moves[j]);q.push_back(tq[j]);q.push_back(rq[j]);}
     int pass16[16];std::copy(observed[p].begin(),observed[p].end(),pass16);std::copy(observed[o].begin(),observed[o].end(),pass16+8);
     int t=std::min(32,int(history.size())),count=int(selected.size());
     std::vector<float>ranks(13*16),global(32),hx(t*64),ax(count*128);
     v10::encode(h,unseen,n,last,pass16,actors.data(),history.data(),int(history.size()),p,selected.data(),count,ranks.data(),hx.data(),global.data(),ax.data());
     int32_t sizes[2]={t,count};put(out.ranks,ranks.data(),ranks.size());put(out.global,global.data(),global.size());put(out.hist,hx.data(),hx.size());put(out.actions,ax.data(),ax.size());put(out.q,q.data(),q.size());put(out.sizes,sizes,2);
     if(groups<24)audit(out.audit,groups,h,unseen,n,p,last,pass16,actors,history,selected,q);
     groups++;rows+=count;events+=t;candidates+=moves.size();longest=std::max(longest,int(history.size()));
    }
    chosen=moves[actual];hs[p]-=chosen.cards;played+=chosen.cards;last=chosen;
   }else{passes++;observe(observed[p],last);last=Free;}
   history.push_back(chosen);actors.push_back(p);
  }
  if(game%100==0){clearCache();teacher::clearCache();}
 }
 std::ofstream meta(dir/"meta.json");
 meta<<"{\n\"groups\":"<<groups<<",\"rows\":"<<rows<<",\"events\":"<<events<<",\n\"seed\":"<<seed<<",\"deals\":"<<deals<<",\"max_actions\":"<<cap<<",\n\"exploration\":"<<explore<<",\"root_fraction\":"<<fraction<<",\n\"root_seats\":"<<root_seats<<",\"teacher_seats\":"<<teacher_seats<<",\"root_decisions\":"<<root_decisions<<",\"explored_decisions\":"<<explored<<",\n\"forced_passes\":"<<passes<<",\"full_legal_candidates\":"<<candidates<<",\"longest_history\":"<<longest<<",\n\"endianness\":\"little\",\"float_dtype\":\"float32\",\"sizes_dtype\":\"int32\",\"q_order\":[\"kuapao\",\"v9_root\"]\n}\n";
 if(!meta)throw std::runtime_error("Metadata write failed");
 printf("seed %llu deals %d groups %llu rows %llu events %llu\n",(unsigned long long)seed,deals,(unsigned long long)groups,(unsigned long long)rows,(unsigned long long)events);
 return 0;
}catch(const std::exception&e){fprintf(stderr,"generate error: %s\n",e.what());return 1;}}
