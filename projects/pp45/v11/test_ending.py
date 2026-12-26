"""Independent small PP45 ending checks and optional single-core timing report."""
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import fmean,median
from time import perf_counter_ns,process_time_ns
import argparse,json,unittest
from pp45.engine import PASS,State,deal,legal,parse,remove
from pp45.player import View,label
from pp45.belief import sample_hands
from pp45.oracle import one_card_values
from pp45.forecast import _continue
from phase2.late import enumerate_worlds,solve
from .ending import analyze,choose,build,_history,_library,CACHE


def corpus(per=16):
    counts=Counter();items=[]
    for seed in range(653000001,653010001):
        s=deal(seed);rng=Random(seed+300019)
        while s.winner is None:
            v=View.from_state(s)
            if v.opp_n in (1,2,3) and 2<=len(v.hand)<=(8 if v.opp_n==1 else 5) and len(v.actions)>1 and counts[v.opp_n]<per:
                counts[v.opp_n]+=1;items.append((seed,v));break
            s=s.play(rng.choice(v.actions))
        if all(counts[n]>=per for n in (1,2,3)):return items
    raise AssertionError('Not enough independently seeded endings')


def reference(v,bonus):
    worlds=enumerate_worlds(v)
    @lru_cache(maxsize=None)
    def best(own,belief,target):
        return max(act(own,belief,target,a) for a in legal(own,len(belief[0][0]),target))
    def act(own,belief,target,a):
        mass=sum(w for h,w in belief)
        if a==PASS:return (-10*mass if target.kind=='bomb' else 0)+other(own,belief,None)
        rest=remove(own,a.cards)
        if not rest:return (len(belief[0][0])+10*(a.kind=='bomb')+bonus)*mass
        return other(rest,belief,a)
    @lru_cache(maxsize=None)
    def other(own,belief,target):
        groups=defaultdict(Counter)
        for h,w in belief:
            a=_continue(h,len(own),target,1)
            groups[a][h if a==PASS else remove(h,a.cards)]+=w
        total=0.
        for a,group in groups.items():
            mass=sum(group.values());new=tuple(sorted(group.items()))
            if a==PASS:total+=10*(target.kind=='bomb')*mass+best(own,new,None)
            elif not new[0][0]:total-=(len(own)+10*(a.kind=='bomb')+bonus)*mass
            else:total+=best(own,new,a)
        return total
    mass=sum(w for _,w in worlds)
    return [act(v.hand,worlds,v.target,a)/mass for a in v.actions]


class EndingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):build();cls.items=corpus(12)
    def test_one_card_exact_oracle_including_bombs(self):
        for seed,v in self.items:
            if v.opp_n!=1:continue
            samples=sample_hands(v.hand,1,v.history,v.seat,48)
            expected=one_card_values(v.hand,samples,v.target)
            r=analyze(v,bonus=0)
            self.assertEqual(r['reason'],'exact-singleton',(seed,r))
            for m,x in zip(v.actions,r['scores']):self.assertAlmostEqual(x,expected[m],places=10)
        # Q is unbeatable in PP45 because K has only three cards.
        v=View(parse('66QQQQ'),1,0,None,(0,0),(),legal(parse('66QQQQ'),1))
        r=analyze(v,bonus=3)
        self.assertIn(v.actions[r['choice']].kind,('pair','bomb'))
        self.assertAlmostEqual(max(r['scores']),14.)
    def test_two_three_card_values_equal_existing_solver(self):
        checked=0
        for seed,v in self.items:
            if v.opp_n==1:continue
            r=analyze(v,bonus=0,max_worlds=1024,node_budget=50000)
            expected=solve(v,max_nodes=50000)
            self.assertIsNotNone(r['scores'],(seed,r))
            self.assertTrue(expected)
            for m,x in zip(v.actions,r['scores']):self.assertAlmostEqual(x,expected[m],places=9,msg=str((seed,m)))
            checked+=1
        self.assertEqual(checked,24)
    def test_bonus_objective_matches_independent_information_set_tree(self):
        for seed,v in self.items[:15]:
            r=analyze(v,bonus=3,max_worlds=1024,node_budget=50000)
            expected=reference(v,3)
            for x,y in zip(r['scores'],expected):self.assertAlmostEqual(x,y,places=9,msg=str(seed))
    def test_budget_failures_never_return_partial_choices(self):
        v=next(v for _,v in self.items if v.opp_n>1)
        r=analyze(v,max_worlds=1)
        self.assertIsNone(r['choice']);self.assertEqual(r['reason'],'world-budget')
        r=analyze(v,max_worlds=1024,node_budget=1)
        self.assertIsNone(r['choice']);self.assertEqual(r['reason'],'node-budget')
        self.assertIsNone(choose(View.from_state(deal(653999999))))
    def test_hidden_world_does_not_change_choice(self):
        for seed,v in self.items:
            hands=sample_hands(v.hand,v.opp_n,v.history,v.seat,3)
            want=choose(v)
            for h in hands:
                hs=(v.hand,h) if v.seat==0 else (h,v.hand)
                s=State(hs,v.seat,v.target,(0,0),v.history)
                self.assertEqual(choose(View.from_state(s)),want)


def benchmark(per=64):
    build();items=corpus(per);rows=[]
    begin=perf_counter_ns();_library();load_ms=(perf_counter_ns()-begin)/1e6
    for seed,v in items:
        # Clear only the Python transcript preparation cache. Each View is new.
        _history.cache_clear()
        start=perf_counter_ns();cpu=process_time_ns();idx=choose(v);cpu_elapsed=(process_time_ns()-cpu)/1e6;elapsed=(perf_counter_ns()-start)/1e6
        worlds,nodes=(128,2048) if v.opp_n==1 else (64,512) if v.opp_n==2 else (32,512)
        info=analyze(v,max_worlds=worlds,node_budget=nodes)
        rows.append(dict(seed=seed,opponent=v.opp_n,hand=''.join(map(str,v.hand)),history=len(v.history),
                         elapsed_ms=elapsed,cpu_ms=cpu_elapsed,choice=idx,reason=info['reason'],worlds=info['worlds'],nodes=info['nodes']))
    summary={}
    for n in (1,2,3):
        r=[x for x in rows if x['opponent']==n];ts=sorted(x['elapsed_ms'] for x in r)
        summary[str(n)]=dict(n=len(r),returned=sum(x['choice'] is not None for x in r),
                            mean_ms=fmean(ts),mean_cpu_ms=fmean(x['cpu_ms'] for x in r),p50_ms=median(ts),p95_ms=ts[int(.95*len(ts))],max_ms=max(ts),
                            reasons=dict(Counter(x['reason'] for x in r)))
        for name,part in [('returned',[x['elapsed_ms'] for x in r if x['choice'] is not None]),('declined',[x['elapsed_ms'] for x in r if x['choice'] is None])]:
            summary[str(n)][name+'_timing']=dict(mean_ms=fmean(part),p50_ms=median(part),max_ms=max(part)) if part else None
    report=dict(seed_range=[653000001,max(seed for seed,_ in items)],objective='incremental net + 3 * finish-first sign',
                library_load_ms=load_ms,default_budgets=dict(one=[128,2048],two=[64,512],three=[32,512]),summary=summary,rows=rows)
    p=CACHE/'ending-benchmark.json';p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary,indent=2));return report

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--benchmark',action='store_true');ap.add_argument('--per',type=int,default=64);args=ap.parse_args()
    if args.benchmark:benchmark(args.per)
    else:unittest.main(argv=['test_ending'])
