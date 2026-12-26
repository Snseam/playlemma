"""Exact public PP endings with both hands hidden and a legality-conditioned prior."""
from __future__ import annotations
import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations
import json
from math import comb, prod
from pathlib import Path
import time
from pp45.engine import DECK, PASS, Move, State, deal, legal, remove
from pp45.player import View
from .smallgame import GameTree, Node, cfr


def serialized(state):
    return dict(counts=list(map(len,state.hands)),turn=state.turn,bombs=list(state.bombs),
                history=[[p,m.kind,list(m.cards),m.rank] for p,m in state.history])


def from_public(data,hands):
    history=tuple((p,Move(kind,tuple(cards),rank)) for p,kind,cards,rank in data['history'])
    target=history[-1][1] if history and history[-1][1]!=PASS else None
    return State(tuple(hands),data['turn'],target,tuple(data['bombs']),history)


@lru_cache(maxsize=10000)
def candidate_compatible(hand,player,counts,history):
    """Own legality depends on own cards and publicly fixed opposing counts."""
    cards=tuple(sorted(hand+tuple(c for p,m in history if p==player for c in m.cards)))
    if len(cards)!=15:return False
    sizes=[15,15];target=None;turn=history[0][0] if history else 0
    for actor,move in history:
        if actor!=turn:return False
        if actor==player:
            if move not in legal(cards,sizes[1-actor],target):return False
            cards=remove(cards,move.cards)
        sizes[actor]-=len(move.cards)
        if min(sizes)<=0:return False
        target=None if move==PASS else move
        turn=1-turn
    return cards==hand and sizes==list(counts)


def joint_worlds(public,max_worlds=2000):
    counts=tuple(public['counts'])
    history=tuple((p,Move(kind,tuple(cards),rank)) for p,kind,cards,rank in public['history'])
    if not history or any(n not in (2,3) for n in counts):raise ValueError('Need a complete two/three-card ending')
    if public['turn']!=1-history[-1][0]:raise ValueError('Turn does not follow public history')
    bombs=[0,0];target=None
    for actor,move in history:
        if move==PASS and target and target.kind=='bomb':bombs[1-actor]+=1
        target=None if move==PASS else move
    if bombs!=public['bombs']:raise ValueError('Bomb ledger does not follow public history')
    stock=remove(DECK,tuple(c for _,m in history for c in m.cards))
    if len(stock)!=15+sum(counts):raise ValueError('Not a 15-card starting game')
    subsets=[Counter(combinations(stock,n)) for n in counts]
    choices=[[h for h in subsets[p] if candidate_compatible(h,p,counts,history)] for p in (0,1)]
    stock_count=Counter(stock);out=[]
    for a in choices[0]:
        left=stock_count-Counter(a)
        for b in choices[1]:
            bc=Counter(b)
            if not bc<=left:continue
            weight=subsets[0][a]*prod(comb(left[r],n) for r,n in bc.items())
            out.append(((a,b),weight))
            if len(out)>max_worlds:return None,dict(candidates=list(map(len,choices)),over_budget=True)
    return out,dict(candidates=list(map(len,choices)),over_budget=False,physical_weight=sum(w for _,w in out))


class PublicTree(GameTree):
    def __init__(self,public,max_worlds=16000,max_nodes=400000):
        worlds,self.enumeration=joint_worlds(public,max_worlds)
        if worlds is None or not worlds:raise ValueError('No worlds or world budget exceeded')
        self.public=public
        self.nodes,self.keys,self.actions,self.owners,self.states=[],[],[],[],[]
        self.groups,index=[],{}
        def build(state):
            if len(self.nodes)>=max_nodes:raise ValueError('Node budget exceeded')
            n=len(self.nodes);self.states.append(state)
            if state.winner is not None:
                self.nodes.append(Node(-1,-1,(),state.scores[0],len(state.history)));return n
            p=state.turn;key=(p,state.hands[p],len(state.hands[1-p]),state.history)
            moves=state.actions()
            if key not in index:
                index[key]=len(self.keys);self.keys.append(key);self.actions.append(moves)
                self.owners.append(p);self.groups.append([])
            info=index[key]
            assert self.actions[info]==moves
            self.groups[info].append(n);self.nodes.append(Node(p,info,(),0,len(state.history)))
            self.nodes[n].children=tuple(build(state.play(m)) for m in moves)
            return n
        denom=sum(w for _,w in worlds)
        self.roots=[(build(from_public(public,hands)),weight/denom) for hands,weight in worlds]
        self.root_weights=[p for _,p in self.roots]
        self.info_order=sorted(range(len(self.keys)),key=lambda i:-self.nodes[self.groups[i][0]].depth)
        self.width=max(map(len,self.actions))

    def policy(self,name='v2max',chooser=None):
        if chooser is None:
            from .strategy import choose
            chooser=lambda view:choose(view,name)[0]
        policy=[]
        for group in self.groups:
            state=self.states[group[0]]
            choice=0 if len(state.actions())==1 else chooser(View.from_state(state))
            if type(choice)!=int or not 0<=choice<len(state.actions()):raise ValueError('Illegal policy response')
            policy.append([float(i==choice) for i in range(len(state.actions()))])
        return policy


def source_positions():
    """Complete phase-one games only, one position per original shuffled deal."""
    seen=set()
    for name in ('holdout','transfer','rollout','improvement','tiers','league','replication'):
        path=Path('experiments')/name/'games.json'
        for leg,g in enumerate(json.loads(path.read_text())):
            if g['seed'] in seen:continue
            state=deal(g['seed'])
            for ply,step in enumerate(g['moves']):
                counts=tuple(map(len,state.hands))
                if counts in ((2,2),(2,3),(3,2),(3,3)) and len(state.actions())>1:
                    seen.add(g['seed'])
                    yield dict(experiment=name,seed=g['seed'],leg=leg%2+1,ply=ply+1),serialized(state)
                    break
                state=state.play(state.actions()[step['choice']])


def run(path,count=6,policies=('v2max',),iterations=600,only_threes=False):
    start=time.monotonic();cases=[];scan=[]
    max_roots,max_nodes=(12000,400000) if only_threes else (3000,50000)
    for source,public in source_positions():
        if only_threes and public['counts']!=[3,3]:continue
        worlds,details=joint_worlds(public,max_worlds=max_roots)
        row=dict(source=source,counts=public['counts'],enumeration=details)
        scan.append(row)
        if worlds is None or len(worlds)<4:
            row['excluded']=f'root count outside [4,{max_roots}]';continue
        try:tree=PublicTree(public,max_worlds=max_roots,max_nodes=max_nodes)
        except ValueError:
            row['excluded']='node budget exceeded';continue
        # Selection is complete before evaluating any strategy.
        row['selected']=True
        result=dict(source=source,public=public,worlds=len(tree.roots),nodes=len(tree.nodes),
                    infosets=len(tree.keys),enumeration=tree.enumeration,policies={})
        for name in policies:
            initial=tree.policy(name);upper=rational_response(tree,initial,0);lower=rational_response(tree,initial,1)
            result['policies'][name]=dict(policy=initial,**tree.evaluate(initial),
                 rational=dict(upper=str(upper),lower=str(lower),nash_conv=str(upper-lower),exploitability=str((upper-lower)/2)))
        policy,curve=cfr(tree,tuple(sorted({i for i in (1,10,100,iterations) if i<=iterations})))
        result['cfr']=dict(policy=policy,curve=curve);cases.append(result)
        print(source,'worlds',len(tree.roots),'nodes',len(tree.nodes),
              {name:v['nash_conv'] for name,v in result['policies'].items()},
              'trained',{k:v for k,v in curve[-1].items() if k!='policy'},flush=True)
        if len(cases)>=count:break
    data=dict(definition='public-legality-conditioned physical-card prior; no voluntary-action likelihood',
              selection=dict(target=count,minimum_worlds=4,maximum_worlds=max_roots,maximum_nodes=max_nodes,only_threes=only_threes,
                             policy_result_filter=False,scan=scan),cases=cases,seconds=time.monotonic()-start)
    path.parent.mkdir(exist_ok=True,parents=True);path.write_text(json.dumps(data,indent=2)+'\n')
    return data


def add_policy(path,name,output=None,chooser=None):
    data=json.loads(path.read_text())
    for case in data['cases']:
        tree=PublicTree(case['public']);p=tree.policy(name,chooser)
        upper=rational_response(tree,p,0);lower=rational_response(tree,p,1)
        case['policies'][name]=dict(policy=p,**tree.evaluate(p),
             rational=dict(upper=str(upper),lower=str(lower),nash_conv=str(upper-lower),exploitability=str((upper-lower)/2)))
    target=output or path;target.write_text(json.dumps(data,indent=2)+'\n')


def verify(path):
    data=json.loads(path.read_text());out=[]
    for case in data['cases']:
        tree=PublicTree(case['public'])
        assert (len(tree.roots),len(tree.nodes),len(tree.keys))==(case['worlds'],case['nodes'],case['infosets'])
        stats={}
        for name,row in case['policies'].items():
            actual=tree.evaluate(row['policy'])
            assert all(abs(actual[k]-row[k])<1e-10 for k in actual)
            if 'rational' in row:
                upper=rational_response(tree,row['policy'],0);lower=rational_response(tree,row['policy'],1)
                assert row['rational']==dict(upper=str(upper),lower=str(lower),nash_conv=str(upper-lower),exploitability=str((upper-lower)/2))
            stats[name]=actual
        for row in case['cfr']['curve']:
            actual=tree.evaluate(row['policy'])
            assert all(abs(actual[k]-row[k])<1e-10 for k in actual)
        assert case['cfr']['policy']==case['cfr']['curve'][-1]['policy']
        out.append(dict(source=case['source'],policies=stats,cfr=tree.evaluate(case['cfr']['policy'])))
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('file',type=Path,nargs='?',default=Path('phase2_data/public_endings.json'))
    ap.add_argument('--run',action='store_true');ap.add_argument('--cases',type=int,default=6)
    ap.add_argument('--threes',action='store_true');ap.add_argument('--iterations',type=int,default=600);ap.add_argument('--policies',nargs='+',default=['v2max'])
    ap.add_argument('--add-policy');ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    if args.run:run(args.file,args.cases,args.policies,args.iterations,args.threes)
    if args.add_policy:add_policy(args.file,args.add_policy,args.output)
    print(json.dumps(verify(args.output or args.file),indent=2))




def rational_response(tree,policy,player):
    """Integer-weight exact best response against a deterministic policy."""
    from fractions import Fraction
    if any(sum(row)!=1 or set(row)-{0,1} for row in policy):
        raise ValueError('Rational response expects a deterministic pure policy')
    worlds,_=joint_worlds(tree.public,max_worlds=len(tree.roots))
    total=sum(w for _,w in worlds);reach=[0]*len(tree.nodes)
    for (root,_),(_,weight) in zip(tree.roots,worlds,strict=True):reach[root]=weight
    for i,n in enumerate(tree.nodes):
        if n.children:
            for a,c in enumerate(n.children):
                reach[c]=reach[i] if n.player==player or policy[n.info][a] else 0
    value=[int(n.utility) for n in tree.nodes]
    for info in tree.info_order:
        group=tree.groups[info]
        if tree.owners[info]==player:
            scores=[sum(reach[i]*value[tree.nodes[i].children[a]] for i in group)
                    for a in range(len(tree.actions[info]))]
            a=(max if player==0 else min)(range(len(scores)),key=scores.__getitem__)
        else:a=policy[info].index(1)
        for i in group:value[i]=value[tree.nodes[i].children[a]]
    return Fraction(sum(weight*value[root] for (root,_),(_,weight) in zip(tree.roots,worlds,strict=True)),total)


if __name__=='__main__':main()
