"""Low variance sampler tests and a small frozen-continuation development study."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from random import Random
from statistics import fmean,variance
from time import perf_counter
import unittest
from pp45.engine import DECK,PASS,State,deal,remove
from pp45.player import View
from gpu.sample_fast import sample_hands as exact
from compact.nine import fast
from .belief import sample,METHODS,ROOT

START=651000001


def corpus(n=40):
    out=[]
    for seed in range(START,START+2000):
        s=deal(seed);rng=Random(seed+500)
        while s.winner is None:
            v=View.from_state(s)
            if len(v.actions)>1:out.append((seed,s,v))
            if len(out)>=n:return out
            moves=s.actions();s=s.play(rng.choice(moves))
    raise RuntimeError('Could not fill public corpus')


class BeliefTests(unittest.TestCase):
    def test_valid_deterministic_and_balanced(self):
        v=View.from_state(deal(START))
        unseen=Counter(remove(DECK,v.hand))
        for method in METHODS:
            hh=sample(v,8,method=method)
            self.assertEqual(hh,sample(v,8,method=method))
            for h in hh:
                self.assertEqual(len(h),15);self.assertEqual(h,tuple(sorted(h)))
                self.assertLessEqual(Counter(h),unseen)
            if method in ('complement','balanced'):
                self.assertEqual(Counter(c for h in hh for c in h),Counter({r:n*4 for r,n in unseen.items()}))

    def test_exact_fallback_is_unchanged(self):
        count=0
        for _,s,v in corpus(120):
            if v.opp_n!=1 and len(v.hand)!=1 and not any(p!=v.seat and a==PASS for p,a in v.history):continue
            want=exact(v.hand,v.opp_n,v.history,v.seat,8)
            for method in METHODS:self.assertEqual(sample(v,8,method=method),want)
            count+=1
        self.assertGreater(count,10)

    def test_marginal_rank_frequencies(self):
        v=View.from_state(deal(START+1));stock=Counter(remove(DECK,v.hand));expected={r:n*.5 for r,n in stock.items()}
        for method in METHODS:
            totals=Counter()
            for repeat in range(1200):totals.update(sample(v,8,method=method,replicate=repeat)[3])
            for r,mu in expected.items():self.assertLess(abs(totals[r]/1200-mu),.13)

    def test_uneven_balanced_totals(self):
        checked=0
        for _,_,v in corpus(180):
            if len(v.hand)==1 or v.opp_n==1 or any(p!=v.seat and m==PASS for p,m in v.history):continue
            unseen=Counter(remove(DECK,v.hand+tuple(c for _,m in v.history for c in m.cards)))
            N=sum(unseen.values());n=7
            hh=sample(v,n,method='balanced')
            totals=Counter(c for h in hh for c in h)
            low=n*v.opp_n//N;high=(n*v.opp_n+N-1)//N
            for r,k in unseen.items():self.assertTrue(low*k<=totals[r]<=high*k)
            checked+=1
        self.assertGreater(checked,10)

    def test_hypergeometric_strata(self):
        from math import comb
        for method,threshold in [('stratified',12),('royal',13)]:
            for seed in range(START,START+12):
                v=View.from_state(deal(seed));stock=remove(DECK,v.hand)
                H=sum(r>=threshold for r in stock);N=len(stock);K=v.opp_n
                hh=sample(v,8,method=method)
                observed=Counter(sum(r>=threshold for r in h) for h in hh)
                def choose(n,k):return comb(n,k) if 0<=k<=n else 0
                for k in range(H+1):
                    expected=8*choose(H,k)*choose(N-H,K-k)/choose(N,K)
                    self.assertLessEqual(abs(observed[k]-expected),1.00001)

    def test_only_public_observation(self):
        s=deal(START+2);v=View.from_state(s);worlds=exact(v.hand,v.opp_n,v.history,v.seat,4)
        expected=sample(v,8)
        for cards in worlds:
            hands=(v.hand,cards) if v.seat==0 else (cards,v.hand)
            u=View.from_state(State(hands,s.turn,s.target,s.bombs,s.history))
            self.assertEqual(u,v);self.assertEqual(sample(u,8),expected)
        with self.assertRaises(ValueError):sample(s,8)
        with self.assertRaises(ValueError):sample(v,8,method='missing')
        self.assertEqual(sample(v,0),())


def study(views=24,repeats=48,worlds=8,reference=2048,start=START):
    model=fast();cases=[]
    for seed in range(start,start+2000):
        v=View.from_state(deal(seed))
        q=model.infer(v)[0]
        order=sorted(range(len(q)),key=lambda i:-q[i])[:3]
        if len(order)<3 or any(v.actions[i].cards==v.hand for i in order):continue
        cases.append((seed,v,tuple(order)))
        if len(cases)>=views:break
    if len(cases)!=views:raise ValueError('Insufficient development cases')
    timings=Counter();data=[];began=perf_counter()
    for number,(seed,v,ids) in enumerate(cases):
        u=replace(v,actions=tuple(v.actions[i] for i in ids))
        t=perf_counter();truth_hands=sample(v,reference,method='independent',replicate=65000)
        _,truth,_=model.infer(u,truth_hands,3)
        values=[fmean(truth[i][0])+fmean(truth[i][1]) for i in range(3)]
        timings['reference']+=perf_counter()-t
        arms={}
        for method in METHODS:
            estimates=[];chosen=[];errors=[]
            t=perf_counter()
            for rep in range(repeats):
                hh=sample(v,worlds,method=method,replicate=rep+10000)
                _,rows,_=model.infer(u,hh,3)
                est=[fmean(rows[i][0])+fmean(rows[i][1]) for i in range(3)]
                estimates.append(est[0]-est[1]);chosen.append(max(range(3),key=lambda i:est[i]))
                errors.append((est[0]-est[1]-(values[0]-values[1]))**2)
            timings[method]+=perf_counter()-t
            best=max(range(3),key=lambda i:values[i])
            arms[method]=dict(difference_variance=variance(estimates),difference_mse=fmean(errors),
                difference_mean=fmean(estimates),reference_difference=values[0]-values[1],
                wrong_rank=sum(i!=best for i in chosen)/repeats,
                reference_regret=fmean(values[best]-values[i] for i in chosen))
        data.append(dict(seed=seed,own=list(v.hand),actions=list(ids),reference_values=values,arms=arms))
        if (number+1)%8==0:print('views',number+1,views,'seconds',round(perf_counter()-began,2),flush=True)
    summary={}
    base=fmean(r['arms']['independent']['difference_variance'] for r in data)
    for method in METHODS:
        summary[method]={key:fmean(r['arms'][method][key] for r in data) for key in data[0]['arms'][method] if key not in ('difference_mean','reference_difference')}
        summary[method]['variance_ratio_to_independent']=summary[method]['difference_variance']/base
        summary[method]['seconds']=timings[method]
    rng=Random(651990001)
    for method in METHODS:
        ratios=[]
        for _ in range(4000):
            boot=[data[rng.randrange(len(data))] for _ in data]
            den=sum(r['arms']['independent']['difference_variance'] for r in boot)
            ratios.append(sum(r['arms'][method]['difference_variance'] for r in boot)/den)
        ratios.sort();summary[method]['variance_ratio_bootstrap95']=[ratios[99],ratios[3899]]
    return dict(start=start,views=views,repeats=repeats,worlds=worlds,reference=reference,
        definition='Opening development views only. Each trial compares the same three small-5 candidate continuations using identical sampled hands within the trial. Net plus one win-sign. Variation concerns fixed-policy evaluation, not optimal strategy.',
        summary=summary,cases=data,elapsed=perf_counter()-began,reference_seconds=timings['reference'],
        source_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in (ROOT/'belief.py',ROOT/'belief.cpp',Path(__file__))})


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--study',action='store_true');ap.add_argument('--views',type=int,default=24)
    ap.add_argument('--repeats',type=int,default=48);ap.add_argument('--worlds',type=int,default=8)
    ap.add_argument('--reference',type=int,default=2048)
    ap.add_argument('--start',type=int,default=START)
    ap.add_argument('--report',type=Path,default=ROOT/'cache'/'belief-study.json')
    a=ap.parse_args()
    if not a.study:unittest.main(argv=['test_belief'])
    else:
        result=study(a.views,a.repeats,a.worlds,a.reference,a.start)
        path=a.report;path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result['summary'],indent=2));print(path)


if __name__=='__main__':main()
