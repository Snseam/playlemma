// Exact information-set best response under a legality-conditioned physical
// prior and a fixed opponent policy. No actual opponent hand is accepted.
#include "../challenge/rules.hpp"
#include <map>
#include <string>
#include <stdexcept>
using Weight=uint64_t;
struct World {H h;Weight w;};
using Belief=std::vector<World>;
struct Constraint {H later;int ours;Move target;};
struct SingleConstraint {H later;int rank;};
struct Budget {};
struct Solver {
 int budget,nodes=0;double bonus;
 std::unordered_map<std::string,double>memo;
 explicit Solver(int b,double x):budget(b),bonus(x){}
 std::string key(H own,const Belief& b,Move target){
  std::string k;
  auto put=[&](uint64_t x){k.append(reinterpret_cast<const char*>(&x),8);};
  put(own);put(uint64_t(target.kind)|(uint64_t(target.rank)<<4)|(uint64_t(target.n)<<9));
  for(auto w:b){put(w.h);put(w.w);}return k;
 }
 Weight mass(const Belief& b){Weight s=0;for(auto w:b)s+=w.w;return s;}
 double best(H own,const Belief& b,Move target){
  if(++nodes>budget)throw Budget{};
  std::string k=key(own,b,target);auto found=memo.find(k);if(found!=memo.end())return found->second;
  int n=sizeH(b.front().h);double value=-1e100;bool any=false;
  for(auto a:gen(own,target.kind))if(allow(a,n,own,target)){any=true;value=std::max(value,action(own,b,target,a));}
  if(!any)value=action(own,b,target,Free);
  memo.emplace(std::move(k),value);return value;
 }
 double action(H own,const Belief& b,Move target,Move a){
  Weight w=mass(b);
  if(!a.cards)return -(target.kind==BOMB?10.:0.)*w+opponent(own,b,Free);
  H after=own-a.cards;
  if(!after)return (sizeH(b.front().h)+(a.kind==BOMB?10:0)+bonus)*w;
  return opponent(after,b,a);
 }
 double opponent(H own,const Belief& b,Move target){
  if(++nodes>budget)throw Budget{};
  struct Group {Move m;Belief next;Weight mass=0;};
  std::vector<Group> groups;groups.reserve(4);
  for(auto w:b){
   // Only this hypothetical opponent's private cards and our count enter.
   Move a=v2next(w.h,sizeH(own),target,1);
   Group* dest=nullptr;
   for(auto&g:groups)if(g.m.cards==a.cards&&g.m.kind==a.kind&&g.m.rank==a.rank){dest=&g;break;}
   if(!dest){groups.push_back({a,{}});dest=&groups.back();dest->next.reserve(b.size());}
   // All roots are unique. For a shared observable action, subtracting the
   // same cards is injective, so no duplicate hidden hands need coalescing.
   dest->next.push_back({w.h-a.cards,w.w});dest->mass+=w.w;
  }
  double value=0;
  for(auto&g:groups){
   if(!g.m.cards)value+=(target.kind==BOMB?10.:0.)*g.mass+best(own,g.next,Free);
   else if(!g.next.front().h)value-=(sizeH(own)+(g.m.kind==BOMB?10:0)+bonus)*g.mass;
   else value+=best(own,g.next,g.m);
  }
  return value;
 }
};

struct One {
 int weights[13],prefix[13];double bonus;int nodes=0;
 std::unordered_map<H,double>memo;
 One(const Belief& b,double x):bonus(x){
  std::fill(weights,weights+13,0);for(auto w:b)weights[high(w.h)]+=int(w.w);
  for(int i=0,s=0;i<13;i++){s+=weights[i];prefix[i]=s;}
 }
 int mass(int rank){return rank<0?0:prefix[rank];}
 double best(H h,int cap){
  if(cap<0||!mass(cap))return 0;
  H k=h|(H(cap+1)<<40);auto it=memo.find(k);if(it!=memo.end())return it->second;
  nodes++;double result=-1e100;
  for(auto a:gen(h,NONE))if(allow(a,1,h,Free))result=std::max(result,action(h,cap,Free,a));
  memo[k]=result;return result;
 }
 double action(H h,int cap,Move target,Move a){
  int n=mass(cap);
  if(!a.cards)return -(sizeH(h)+bonus+(target.kind==BOMB?10:0))*n;
  H rest=h-a.cards;int bomb=a.kind==BOMB?10:0;
  if(!rest)return (1+bonus+bomb)*n;
  int stay=a.kind==SINGLE?std::min(cap,a.rank):cap;
  return bomb*n-(sizeH(rest)+bonus)*(n-mass(stay))+best(rest,stay);
 }
};

bool compatible(H h,const std::vector<Constraint>&passes,const std::vector<SingleConstraint>&singles){
 for(auto c:singles)if(high(h+c.later)>c.rank)return false;
 for(auto c:passes){H before=h+c.later;for(auto a:gen(before,c.target.kind))if(allow(a,c.ours,before,c.target))return false;}
 return true;
}
int combination(int n,int k){if(k<0||k>n)return 0;int v=1;for(int i=1;i<=k;i++)v=v*(n-i+1)/i;return v;}
void enumerate(int r,int n,H h,Weight weight,const int*stock,const int*cap,
 const std::vector<Constraint>&passes,const std::vector<SingleConstraint>&singles,
 int limit,Belief&out,bool&overflow){
 if(overflow)return;
 if(!n){if(compatible(h,passes,singles)){out.push_back({h,weight});if(int(out.size())>limit)overflow=true;}return;}
 if(r>=13)return;
 for(int k=0;k<=std::min(n,cap[r]);k++)enumerate(r+1,n-k,h+k*unit(r),weight*combination(stock[r],k),stock,cap,passes,singles,limit,out,overflow);
}

extern "C" int ending(H hand,H unseen,int enemy,Move*target,const int*actors,const Move*history,
 int len,int seat,const Move*actions,int count,double bonus,int max_worlds,int budget,double*values,int*stats){
 stats[0]=stats[1]=stats[2]=0;
 if(enemy<1||enemy>3||sizeH(hand)>(enemy==1?8:5)||count<1||max_worlds<1||budget<1)return -1;
 clearCache();
 int stock[13],cap[13];for(int r=0;r<13;r++)stock[r]=cap[r]=cnt(unseen,r);
 std::vector<Constraint>passes;std::vector<SingleConstraint>singles;
 H later=0;int ours=sizeH(hand);
 for(int i=len-1;i>=0;i--){
  Move m=history[i];
  if(actors[i]==seat){ours+=m.n;continue;}
  if(!m.cards){
   if(!i||!history[i-1].cards)return -2;
   Move prev=history[i-1];
   for(int r=0;r<13;r++){
    if(prev.kind==BOMB&&r<=prev.rank)continue;
    int bound=3;if(r>prev.rank&&(prev.kind==SINGLE||prev.kind==PAIR))bound=prev.n-1;
    cap[r]=std::min(cap[r],bound-cnt(later,r));
   }
   // Singleton and pair/bomb caps already encode the full response test.
   if(prev.kind!=SINGLE&&prev.kind!=PAIR&&prev.kind!=BOMB)passes.push_back({later,ours,prev});
  }else{
   if(ours==1&&m.kind==SINGLE){singles.push_back({later,m.rank});for(int r=m.rank+1;r<13;r++)cap[r]=0;}
   later+=m.cards;
  }
 }
 for(int r=0;r<13;r++)if(cap[r]<0)return -2;
 Belief belief;bool overflow=false;
 enumerate(0,enemy,0,1,stock,cap,passes,singles,max_worlds,belief,overflow);
 if(overflow){stats[2]=1;return -3;}
 if(belief.empty())return -2;
 std::sort(belief.begin(),belief.end(),[](World a,World b){return a.h<b.h;});stats[0]=int(belief.size());
 Weight mass=0;for(auto w:belief)mass+=w.w;
 int chosen=0;double top=-1e100;
 if(enemy==1){
  One solver(belief,bonus);
  for(int i=0;i<count;i++){values[i]=solver.action(hand,12,*target,actions[i])/mass;if(values[i]>top){top=values[i];chosen=i;}}
  stats[1]=solver.nodes;
 }else{
  Solver solver(budget,bonus);
  try{
   for(int i=0;i<count;i++){values[i]=solver.action(hand,belief,*target,actions[i])/mass;if(values[i]>top){top=values[i];chosen=i;}}
  }catch(Budget&){stats[1]=solver.nodes;stats[2]=2;return -4;}
  stats[1]=solver.nodes;
 }
 return chosen;
}
