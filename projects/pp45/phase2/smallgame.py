"""PP small-deck CFR, external-sampling MCCFR, neural advantage regression.

The unchanged phase-one referee supplies actions and transitions. This module
contains an independent exact information-set best-response calculation.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
from math import tanh
from pathlib import Path
from random import Random
import time
from pp45.engine import State, parse, show


@dataclass
class Node:
    player: int
    info: int
    children: tuple
    utility: float
    depth: int


def matched(regrets):
    out = [max(0.0,x) for x in regrets]
    z = sum(out)
    return [x/z for x in out] if z else [1/len(out)]*len(out)


def normalize(sums):
    return [[x/sum(row) for x in row] if sum(row) else [1/len(row)]*len(row) for row in sums]


class GameTree:
    def __init__(self, deck="33344567", hand=3):
        self.deck,self.hand=parse(deck),hand
        self.nodes,self.keys,self.actions,self.owners=[],[],[],[]
        self.groups,index=[],{}
        worlds=Counter()
        for left in combinations(range(len(self.deck)),hand):
            remaining=[i for i in range(len(self.deck)) if i not in left]
            for right in combinations(remaining,hand):
                h=(tuple(self.deck[i] for i in left),tuple(self.deck[i] for i in right))
                for first in (0,1):worlds[h,first]+=1
        def build(state):
            n=len(self.nodes)
            if state.winner is not None:
                self.nodes.append(Node(-1,-1,(),state.scores[0],len(state.history)))
                return n
            p=state.turn
            # Full public history preserves recall. Current hand plus own past
            # plays also identifies the player's original hand.
            key=(p,state.hands[p],len(state.hands[1-p]),state.history)
            moves=state.actions()
            if key not in index:
                index[key]=len(self.keys)
                self.keys.append(key);self.actions.append(moves);self.owners.append(p);self.groups.append([])
            info=index[key]
            assert self.actions[info]==moves
            self.groups[info].append(n)
            self.nodes.append(Node(p,info,(),0,len(state.history)))
            self.nodes[n].children=tuple(build(state.play(m)) for m in moves)
            return n
        denom=sum(worlds.values())
        self.roots=[(build(State(h,first)),count/denom) for (h,first),count in sorted(worlds.items())]
        self.root_weights=[p for _,p in self.roots]
        self.info_order=sorted(range(len(self.keys)),key=lambda i:-self.nodes[self.groups[i][0]].depth)
        self.width=max(map(len,self.actions))

    def uniform(self):
        return [[1/len(a)]*len(a) for a in self.actions]

    def values(self,policy):
        values=[0.0]*len(self.nodes)
        for i in range(len(self.nodes)-1,-1,-1):
            n=self.nodes[i]
            values[i]=sum(p*values[c] for p,c in zip(policy[n.info],n.children)) if n.children else n.utility
        return values

    def response(self,policy,player):
        """One common best action per information set, weighted by CF reach."""
        reach=[0.0]*len(self.nodes)
        for root,p in self.roots:reach[root]=p
        for i,n in enumerate(self.nodes):
            if n.children:
                weights=[1]*len(n.children) if n.player==player else policy[n.info]
                for w,child in zip(weights,n.children):reach[child]=reach[i]*w
        values=[n.utility for n in self.nodes]
        response=[list(p) for p in policy]
        for info in self.info_order:
            group=self.groups[info]
            if self.owners[info]==player:
                action_scores=[sum(reach[i]*values[self.nodes[i].children[a]] for i in group)
                               for a in range(len(self.actions[info]))]
                chosen=max(range(len(action_scores)),key=lambda a:(1 if player==0 else -1)*action_scores[a])
                response[info]=[float(a==chosen) for a in range(len(action_scores))]
            for i in group:values[i]=sum(p*values[c] for p,c in zip(response[info],self.nodes[i].children))
        return sum(p*values[root] for root,p in self.roots),response

    def evaluate(self,policy):
        vals=self.values(policy)
        value=sum(p*vals[r] for r,p in self.roots)
        upper,_=self.response(policy,0);lower,_=self.response(policy,1)
        assert upper+1e-9>=value>=lower-1e-9
        return dict(value=value,upper=upper,lower=lower,nash_conv=upper-lower,exploitability=(upper-lower)/2)


def cfr(tree,checkpoints=(1,10,100,1000)):
    regrets=[[0.0]*len(a) for a in tree.actions]
    average=[[0.0]*len(a) for a in tree.actions]
    curve=[]
    for iteration in range(1,max(checkpoints)+1):
        policy=[matched(r) for r in regrets]
        values=tree.values(policy)
        reach=[[0.0,0.0,0.0] for _ in tree.nodes]
        for root,chance in tree.roots:reach[root]=[1,1,chance]
        avg_seen=set()
        for i,n in enumerate(tree.nodes):
            if not n.children:continue
            r=reach[i];p=n.player
            if n.info not in avg_seen:
                avg_seen.add(n.info)
                for a,prob in enumerate(policy[n.info]):average[n.info][a]+=r[p]*prob
            for a,child in enumerate(n.children):
                regrets[n.info][a]+=r[2]*r[1-p]*(1 if p==0 else -1)*(values[child]-values[i])
                child_reach=r.copy();child_reach[p]*=policy[n.info][a];reach[child]=child_reach
        if iteration in checkpoints:
            snapshot=normalize(average)
            curve.append(dict(iteration=iteration,policy=snapshot,**tree.evaluate(snapshot)))
    return normalize(average),curve


def external(tree,checkpoints=(100,1000,10000),seed=64009):
    rng=Random(seed)
    regrets=[[0.0]*len(a) for a in tree.actions]
    average=[[0.0]*len(a) for a in tree.actions]
    curve=[];root_ids=[r for r,_ in tree.roots]
    for iteration in range(1,max(checkpoints)+1):
        for traverser in (0,1):
            def visit(index):
                n=tree.nodes[index]
                if not n.children:return n.utility*(1 if traverser==0 else -1)
                probabilities=matched(regrets[n.info])
                if n.player!=traverser:
                    # External sampling reaches I according to its actor reach.
                    # Chance is sampled and the traverser actions enumerated.
                    for a,prob in enumerate(probabilities):average[n.info][a]+=prob
                    return visit(rng.choices(n.children,weights=probabilities,k=1)[0])
                action_values=[visit(c) for c in n.children]
                v=sum(p*x for p,x in zip(probabilities,action_values))
                for a,x in enumerate(action_values):regrets[n.info][a]+=x-v
                return v
            visit(rng.choices(root_ids,weights=tree.root_weights,k=1)[0])
        if iteration in checkpoints:
            snapshot=normalize(average)
            curve.append(dict(iteration=iteration,policy=snapshot,**tree.evaluate(snapshot)))
    return normalize(average),curve


class MLP:
    """One-hot information-set input, 24 tanh hidden units, shared outputs.

    The first layer is implemented as an embedding lookup. Information-set ID
    contains observations only. NumPy is needed for training, not inference.
    """
    def __init__(self,sizes,width,hidden=24,seed=1):
        rng=Random(seed)
        self.sizes,self.width,self.hidden=sizes,width,hidden
        self.input=[[rng.gauss(0,.1) for _ in range(hidden)] for _ in sizes]
        self.output=[[rng.gauss(0,.1) for _ in range(width)] for _ in range(hidden)]
        self.bias=[0.0]*width
        self.present=set()
        self.classification=False

    def predict(self,info):
        if info not in self.present:return [0.0]*self.sizes[info]
        h=[tanh(v) for v in self.input[info]]
        y=[self.bias[a]+sum(self.output[k][a]*h[k] for k in range(self.hidden))
           for a in range(self.sizes[info])]
        if self.classification:
            from math import exp
            y=[exp(x-max(y)) for x in y]
            y=[x/sum(y) for x in y]
        return y

    def fit(self,examples,epochs=500,rate=.025,classification=False):
        import numpy as np
        by_info={}
        for info,target,weight in examples:
            if len(target)==1:continue
            if info not in by_info:by_info[info]=[[0.0]*len(target),0.0]
            sums,total=by_info[info]
            for a,y in enumerate(target):sums[a]+=y*weight
            by_info[info][1]+=weight
        self.present=set(by_info);self.classification=classification
        if not by_info:return 0
        ids=sorted(by_info)
        ys=np.zeros((len(ids),self.width));mask=np.zeros_like(ys)
        weights=np.zeros((len(ids),1))
        for j,i in enumerate(ids):
            sums,total=by_info[i]
            ys[j,:len(sums)]=np.array(sums)/total
            mask[j,:len(sums)]=1
            weights[j]=total
        weights/=weights.mean()
        e=np.array([self.input[i] for i in ids]);w=np.array(self.output);b=np.array(self.bias)
        params=[e,w,b];moment=[np.zeros_like(x) for x in params];variance=[np.zeros_like(x) for x in params]
        for step in range(1,epochs+1):
            h=np.tanh(e);pred=h@w+b
            if classification:
                pred=np.where(mask,pred,-1e30)
                pred=np.exp(pred-pred.max(axis=1,keepdims=True))*mask
                pred/=pred.sum(axis=1,keepdims=True)
            dy=(pred-ys)*weights*mask/len(ids)
            grads=[(dy@w.T)*(1-h*h),h.T@dy,dy.sum(axis=0)]
            for p,m,v,g in zip(params,moment,variance,grads):
                m*=.9;m+=.1*g;v*=.999;v+=.001*g*g
                p-=rate*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
        for j,i in enumerate(ids):self.input[i]=e[j].tolist()
        self.output,self.bias=w.tolist(),b.tolist()
        return len(ids)

    def dump(self):
        return dict(input=self.input,output=self.output,bias=self.bias,hidden=self.hidden,
                    sizes=self.sizes,width=self.width,present=sorted(self.present),classification=self.classification)

    @classmethod
    def restore(cls,obj):
        m=cls(obj['sizes'],obj['width'],obj['hidden'])
        m.input,m.output,m.bias=obj['input'],obj['output'],obj['bias']
        m.present=set(obj['present']);m.classification=obj['classification']
        return m


def neural_cfr(tree,checkpoints=(1,5,15,30),traversals=400,seed=4901):
    """External-sampling advantage and average-strategy network training.

    This small Deep-CFR-style experiment retains all samples, so it does not
    need a reservoir. Per-information-set weighted means exactly preserve the
    MSE objective used by the advantage network. Full policy records remain
    available through their accumulated strategy table for an independent check.
    """
    rng=Random(seed);sizes=list(map(len,tree.actions))
    advantage=[None,None];buffers=[[],[]];strategy=[];curve=[]
    root_ids=[r for r,_ in tree.roots]
    for iteration in range(1,max(checkpoints)+1):
        policies={};snapshot=advantage.copy()
        def probabilities(info):
            if info not in policies:
                model=snapshot[tree.owners[info]]
                policies[info]=matched(model.predict(info)) if model else [1/sizes[info]]*sizes[info]
            return policies[info]
        for traverser in (0,1):
            def visit(index):
                n=tree.nodes[index]
                if not n.children:return n.utility*(1 if traverser==0 else -1)
                if len(n.children)==1:return visit(n.children[0])
                probs=probabilities(n.info)
                if n.player!=traverser:
                    strategy.append((n.info,probs,iteration))
                    return visit(rng.choices(n.children,weights=probs,k=1)[0])
                vals=[visit(c) for c in n.children]
                value=sum(p*v for p,v in zip(probs,vals))
                buffers[traverser].append((n.info,[v-value for v in vals],iteration))
                return value
            for _ in range(traversals):visit(rng.choices(root_ids,weights=tree.root_weights,k=1)[0])
            model=MLP(sizes,tree.width,seed=seed+iteration*2+traverser)
            model.fit(buffers[traverser],epochs=500)
            advantage[traverser]=model
        if iteration in checkpoints:
            avg=MLP(sizes,tree.width,seed=seed+iteration*13)
            avg.fit(strategy,epochs=900,classification=True)
            learned=[matched(avg.predict(i)) for i in range(len(sizes))]
            sums=[[0.0]*n for n in sizes]
            for info,probs,weight in strategy:
                for a,p in enumerate(probs):sums[info][a]+=p*weight
            empirical=normalize(sums)
            curve.append(dict(iteration=iteration,policy=learned,**tree.evaluate(learned),
                              empirical_policy=empirical,empirical_strategy=tree.evaluate(empirical),
                              advantage_records=sum(map(len,buffers)),strategy_records=len(strategy)))
            print('neural', {k:v for k,v in curve[-1].items() if 'policy' not in k},flush=True)
    return learned,curve,dict(average=avg.dump(),advantage=[m.dump() for m in advantage])


def run(path,seed=4901,neural_only=False):
    start=time.monotonic();tree=GameTree()
    output=dict(config=dict(deck=show(tree.deck),hand=tree.hand,out_of_play=len(tree.deck)-2*tree.hand,
                            chance_worlds=len(tree.roots),nodes=len(tree.nodes),infosets=len(tree.keys),
                            nontrivial_infosets=sum(len(a)>1 for a in tree.actions),neural_seed=seed,
                            neural_traversals_per_seat_iteration=400,neural_hidden=24,
                            advantage_fit_steps=500,average_fit_steps=900),
                uniform=tree.evaluate(tree.uniform()),methods={})
    print(output,flush=True)
    for name,trainer,checkpoints in [('cfr',cfr,(1,10,100,1000,3000)),
                                     ('mccfr',external,(100,1000,10000,50000))]:
        if neural_only:continue
        policy,curve=trainer(tree,checkpoints)
        output['methods'][name]=dict(policy=policy,curve=curve)
        print(name,{k:v for k,v in curve[-1].items() if k!='policy'},flush=True)
    policy,curve,models=neural_cfr(tree,checkpoints=(1,5,15,30),seed=seed)
    output['methods']['deep_cfr']=dict(policy=policy,curve=curve,models=models)
    output['seconds']=round(time.monotonic()-start,3)
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    print('deep_cfr',{k:v for k,v in curve[-1].items() if 'policy' not in k},output['seconds'],flush=True)
    return output


def verify(path):
    data=json.loads(path.read_text());tree=GameTree(data['config']['deck'],data['config']['hand'])
    results={}
    for name,method in data['methods'].items():
        policy=method['policy']
        assert len(policy)==len(tree.actions)
        assert all(len(p)==len(a) and min(p)>=0 and abs(sum(p)-1)<1e-9 for p,a in zip(policy,tree.actions))
        score=tree.evaluate(policy)
        for stage in method['curve']:
            actual=tree.evaluate(stage['policy'])
            assert all(abs(actual[k]-stage[k])<1e-10 for k in actual)
            if 'empirical_policy' in stage:
                exact=tree.evaluate(stage['empirical_policy'])
                assert all(abs(exact[k]-stage['empirical_strategy'][k])<1e-10 for k in exact)
        assert all(abs(score[k]-method['curve'][-1][k])<1e-10 for k in score)
        if name=='deep_cfr':
            model=MLP.restore(method['models']['average'])
            predicted=[matched(model.predict(i)) for i in range(len(tree.keys))]
            assert all(all(abs(x-y)<1e-12 for x,y in zip(p,q)) for p,q in zip(policy,predicted))
        results[name]=score
    return results


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('file',type=Path,nargs='?',default=Path('phase2_data/smallgame.json'))
    ap.add_argument('--run',action='store_true')
    ap.add_argument('--seed',type=int,default=4901,help='Neural training seed')
    ap.add_argument('--neural-only',action='store_true',help='Train only neural CFR')
    args=ap.parse_args()
    if args.run:run(args.file,args.seed,args.neural_only)
    print(json.dumps(verify(args.file),indent=2))


if __name__=='__main__':main()
