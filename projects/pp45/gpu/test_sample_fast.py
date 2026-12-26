"""Exact output and MT state checks, plus cold public-view sampling timing."""
from argparse import ArgumentParser
from collections import Counter
import ctypes as C
import json
from pathlib import Path
from random import Random
from statistics import median
import sys
from time import perf_counter
import unittest

from pp45 import belief,engine
from pp45.engine import PASS,State,deal,parse,plays
from pp45.player import View
from . import sample_fast as native


def corpus(deals=160):
    out=[]
    for seed in range(219710001,219710001+deals):
        s=deal(seed);rng=Random(seed+991)
        while s.winner is None:
            v=View.from_state(s)
            out.append(v)
            s=s.play(rng.choice(v.actions))
    return out


def query(fn,v,n):return fn(v.hand,v.opp_n,v.history,v.seat,n)


class SampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (native.ROOT/'cache/sample_fast.so').exists():native.build()

    def test_random_bits_step_and_rejection(self):
        r=Random(771662)
        bounds=[1,2,3,7,8,9,15,16,17,2**31-1,2**31,2**31+1,2**32-1,2**32,2**32+1,2**39+8,2**52-1,2**62]
        bounds*=200
        state=r.getstate()[1]
        want=[r.randrange(n) for n in bounds]
        out=(C.c_uint64*len(bounds))()
        code=native._library().random_below((C.c_uint32*625)(*state),(C.c_uint64*len(bounds))(*bounds),len(bounds),out)
        self.assertEqual(code,0)
        self.assertEqual(list(out),want)

    def test_real_random_trajectories(self):
        counts=Counter()
        for v in corpus(160):
            n=34
            a=query(belief.sample_hands,v,n)
            b=query(native.sample_hands,v,n)
            self.assertEqual(b,a,(v.hand,v.opp_n,v.history))
            counts['views']+=1;counts['samples']+=len(a)
            counts['one_card']+=v.opp_n==1
            counts['pass_history']+=any(actor!=v.seat and m==PASS for actor,m in v.history)
            for j,(actor,m) in enumerate(v.history):
                if actor!=v.seat and m==PASS and j:
                    counts['pass_'+v.history[j-1][1].kind]+=1
        self.assertGreater(counts['views'],1500)
        self.assertGreater(counts['one_card'],40)
        self.assertGreater(counts['pass_history'],200)
        for kind in ['single','pair','triple','straight','pairs','bomb','four','plane']:
            self.assertGreater(counts['pass_'+kind],0)
        print('trajectory_exact',dict(counts),flush=True)

    def test_original_boundary_examples(self):
        def move(text,kind='single'):
            h=parse(text)
            return next(m for m in plays(h) if m.kind==kind and m.cards==h)
        scenarios=[
            (parse('6AK'),8,((1,move('88','pair')),(0,PASS),(1,move('5')),(0,move('9'))),1),
            (parse('KKKA2'),15,((0,move('8888','bomb')),(1,PASS)),0),
            (parse('4K'),8,((0,move('34567','straight')),(1,PASS),(0,move('3')),(1,move('8'))),0),
            (parse('3'),1,((1,move('7')),),0),
            (parse('77'),5,((0,move('3')),(1,PASS)),0),
            (parse('334455667789TJQ'),15,(),0)
        ]
        for args in scenarios:
            for n in [0,1,2,8,34,72,300]:
                self.assertEqual(native.sample_hands(*args,n),belief.sample_hands(*args,n),(args,n))
        a=native.sample_hands(*scenarios[-1],2400)
        self.assertEqual(a,belief.sample_hands(*scenarios[-1],2400))

    def test_invalid_n_and_pass_history(self):
        from pp45.engine import Move
        v=View.from_state(deal(1200))
        for n in [0,16,-1]:self.assertEqual(native.sample_hands(v.hand,n,(),0),())
        bad=((1,PASS),)
        self.assertEqual(native.sample_hands(v.hand,15,bad,0),())
        self.assertEqual(native.sample_hands(v.hand,15,bad,1),belief.sample_hands(v.hand,15,bad,1))

    def test_batch_and_cache_contract(self):
        views=[View.from_state(deal(i)) for i in range(520,530)]
        expected=[query(belief.sample_hands,v,8) for v in views]
        native.sample_hands.cache_clear()
        self.assertEqual(native.batch_sample(views,8),expected)
        first=native.sample_hands.cache_info()
        self.assertEqual(native.batch_sample(views,8),expected)
        second=native.sample_hands.cache_info()
        self.assertEqual(second.hits-first.hits,len(views))
        self.assertEqual(second.maxsize,512)


def benchmark(args):
    if args.build:native.build()
    views=corpus(args.deals)
    # Benchmark no more than one preselected view per turn, retaining all phases.
    if args.views and len(views)>args.views:
        rng=Random(817112);views=rng.sample(views,args.views)
    values={}
    for fn in [belief.sample_hands,native.sample_hands]:
        times=[]
        for repeat in range(args.repeats):
            fn.cache_clear();engine._generate.cache_clear()
            start=perf_counter()
            result=[query(fn,v,args.worlds) for v in views]
            times.append(perf_counter()-start)
            if fn is belief.sample_hands:expected=result
            elif result!=expected:raise AssertionError('Native sample output differs')
        values[fn.__module__]=dict(seconds=times,median_seconds=median(times),views_per_second=len(views)/median(times))
    total=sum(map(len,expected))
    old=values['pp45.belief']['median_seconds'];fast=values['gpu.sample_fast']['median_seconds']
    report=dict(views=len(views),samples=total,requested_worlds=args.worlds,repeats=args.repeats,
                exact=True,speedup=old/fast,timing=values,
                source_sha256=native.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                strata=dict(Counter(('early' if len(v.hand)>=9 else 'middle' if len(v.hand)>=4 else 'late')+
                                    ('/lead' if v.target is None else '/reply') for v in views)),
                note='Same Python-seeded MT state, native bit rejection sequence, count-weighted rank sampling and historical legal filters. Sample and action-generation caches cleared before each full pass. Compiler load and corpus generation excluded.')
    print(json.dumps(report,indent=2))
    if args.report:
        args.report.parent.mkdir(exist_ok=True,parents=True)
        args.report.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    if '--benchmark' in sys.argv:
        ap=ArgumentParser(description=__doc__)
        ap.add_argument('--benchmark',action='store_true')
        ap.add_argument('--build',action='store_true')
        ap.add_argument('--deals',type=int,default=160)
        ap.add_argument('--views',type=int,default=1500)
        ap.add_argument('--worlds',type=int,default=34)
        ap.add_argument('--repeats',type=int,default=3)
        ap.add_argument('--report',type=Path)
        args=ap.parse_args()
        if min(args.deals,args.views,args.worlds,args.repeats)<1:ap.error('Positive counts required')
        benchmark(args)
    else:unittest.main()
