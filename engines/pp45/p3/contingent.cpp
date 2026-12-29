// Public PP45 response tree. The opponent's legal play depends on its
// hypothetical hand. Our choice can depend on the observed response only.
#include "../../../projects/pp45/v12/accelerator.cpp"

namespace grouped {
using namespace f11;
struct World { H hand; double mass; };
using Range=std::vector<World>;
struct Payoff {
    double net=0, sign=0;
    Payoff &operator+=(Payoff other) {
        net+=other.net; sign+=other.sign; return *this;
    }
    double value() const { return net+1.65*sign; }
};

struct Response {
    Move visible;
    Range after;
    double weight=0;
};

constexpr int score_left(int cards) { return cards==15 ? 30 : cards; }
bool same(Move a, Move b) {
    return a.cards==b.cards && a.kind==b.kind && a.rank==b.rank && a.k==b.k;
}

struct Tree {
    int nodes=0,conditional=0;
    Payoff branch(H us,H played,Move last,Pass ours,Pass theirs,const Range &worlds,
                  int enemy,Move first,int depth) {
        ++nodes;
        Payoff result;
        if (depth==0) {
            for (auto w:worlds) {
                auto v=rollout(us,w.hand,played,last,first,ours,theirs);
                result+={w.mass*v.points,w.mass*v.sign};
            }
            return result;
        }
        int base=0;
        if (!first.cards) {
            if (last.kind==BOMB) base-=10;
            observe(ours,last);
        } else {
            us-=first.cards;
            played+=first.cards;
        }
        if (!us) {
            for (auto w:worlds)
                result+={w.mass*(score_left(enemy)+10*(first.kind==BOMB)),w.mass};
            return result;
        }

        std::vector<Response> children;
        int left=sizeH(us);
        for (auto w:worlds) {
            Move m=next(w.hand,DECK-played-w.hand,left,first,ours);
            result.net+=w.mass*base;
            if (m.cards==w.hand) {
                result+={-w.mass*(score_left(left)+10*(m.kind==BOMB)),-w.mass};
                continue;
            }
            auto it=std::find_if(children.begin(),children.end(),
                                [&](const Response &r){return same(r.visible,m);});
            if (it==children.end()) {
                children.push_back({m,{},0.});
                it=children.end()-1;
            }
            it->after.push_back({w.hand-m.cards,w.mass});
            it->weight+=w.mass;
        }
        for (const auto &group:children) {
            Move m=group.visible;
            Pass observed=theirs;
            if (!m.cards) {
                if (first.kind==BOMB) result.net+=10*group.weight;
                observe(observed,first);
            }
            int other=enemy-m.n;
            H used=played+m.cards;
            // Copy the actions before the next cache lookup. The original
            // move-generation cache is direct mapped.
            std::vector<std::pair<float,Move>> options;
            Context ctx(us,DECK-used-us,other,m,observed);
            for (auto a:fast_gen(us,m.kind)) if (allow(a,other,us,m)) {
                if (a.cards==us) { options={{1,a}}; break; }
                options.emplace_back(optimized_value(ctx,a),a);
            }
            if (options.empty()) options.emplace_back(0.f,Free);
            if (options.size()>1) ++conditional;
            std::stable_sort(options.begin(),options.end(),[](const auto &a,const auto &b) {
                return a.first>b.first;
            });
            Payoff best;
            for (size_t i=0;i<options.size() && i<4;++i) {
                auto value=branch(us,used,m,ours,observed,group.after,other,options[i].second,depth-1);
                if (!i || value.value()>best.value()) best=value;
            }
            result+=best;
        }
        return result;
    }
};
} // namespace grouped

EXPORT int conditional_pp(f11::H hand,f11::H pool,int enemy,const f11::Move *last,
                          const int *info,const f11::Move *actions,int count,
                          const f11::H *hands,int n,const double *weights,int depth,
                          double *out,int *stats) {
    using namespace grouped;
    if (!ready || count<1 || n<1 || depth<0 || depth>2 || enemy<=0 || !hand) return -1;
    Pass ours,theirs;
    std::copy_n(info,8,ours.begin()); std::copy_n(info+8,8,theirs.begin());
    Range worlds;
    double mass=0;
    for (int i=0;i<n;++i) {
        if (sizeH(hands[i])!=enemy || !(weights[i]>=0)) return -2;
        if (weights[i]>0) worlds.push_back({hands[i],weights[i]});
        mass+=weights[i];
    }
    if (std::abs(mass-1)>1e-6 || !std::isfinite(mass)) return -3;
    Tree t;
    for (int i=0;i<count;++i) {
        auto r=t.branch(hand,DECK-hand-pool,*last,ours,theirs,worlds,enemy,actions[i],depth);
        out[2*i]=r.net;
        out[2*i+1]=r.sign;
        if (std::abs(r.net)>61 || std::abs(r.sign)>1.00001) return -4;
    }
    stats[0]=t.nodes;stats[1]=t.conditional;
    return count;
}
