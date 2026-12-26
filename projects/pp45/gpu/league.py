"""Batched PP45 games with public-view CUDA continuations and CPU opponents.

python -m gpu.league --deals 128 --batch-deals 128 --workers 4 --opponent K8
The fast path also batches root scores, uses native sampling and can score
RunFast on the GPU. The canonical Python referee and K8 stay on CPU. These are throughput trials, not equal-
compute confirmation matches.
"""
from __future__ import annotations
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

from pp45.engine import deal
from pp45.player import View
from pp45.belief import sample_hands
from compact.nine import finish, Continuation
from compact.policy import Player
from challenge.stats import stats, verify

BASE = Path(__file__).resolve().parents[1]
DEFAULT = dict(worlds=34, top=3, prior=6., bonus=1., early=0, stage=0, cut=.21, extra=True)


def save(path, data):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


class NativeRollouts:
    """Reference runner using the exact compact.quick continuation library."""
    def __init__(self, weights=None):
        self.model = Continuation(str(Path(weights or BASE/'compact_data/small-5.bin').resolve()), 'quick.so')

    def evaluate(self, batches):
        result=[]
        for view, indices, hands in batches:
            indices=tuple(indices)
            u=replace(view, actions=tuple(view.actions[i] for i in indices))
            raw=self.model.infer(u, hands, len(indices))[1]
            result.append({i:(list(raw[j][0]), list(raw[j][1])) for j,i in enumerate(indices)})
        return result


class BatchPlayer:
    def __init__(self, *, root_weights=None, rollout_weights=None, cfg=None, runner=None, root=None, sampler=sample_hands, root_batch=None):
        self.sampler=sampler
        self.root_batch=root_batch
        self.cfg = dict(DEFAULT, **(cfg or {}))
        if self.cfg['worlds']<0 or self.cfg['top']<1 or self.cfg['early']<0 or self.cfg['stage']<0 or self.cfg['cut']<0:
            raise ValueError('Invalid search sizes')
        self.root = root or Player(Path(root_weights or BASE/'compact_data/v8-6.bin'))
        if runner is None:
            from .rollouts import Rollouts
            runner = Rollouts(weights=rollout_weights)
        self.runner=runner
        self.timing=dict(root_seconds=0., sample_seconds=0., rollout_seconds=0.,
                         batches=0, searched_positions=0, hypothetical_rollouts=0, forced=0, finish=0, root_only=0)

    def _score(self, jobs):
        start=perf_counter()
        rows=self.runner.evaluate([(p['v'], p['keep'], p['chunk']) for p in jobs])
        self.timing['rollout_seconds']+=perf_counter()-start
        if len(rows)!=len(jobs):raise ValueError('Rollout batch length differs')
        self.timing['batches']+=1
        for item, result in zip(jobs, rows, strict=True):
            keep, hands=item['keep'], item['chunk']
            if set(result)!=set(keep):raise ValueError('Rollout candidate set differs')
            for i in keep:
                points, signs=result[i]
                if len(points)!=len(hands) or len(signs)!=len(hands):raise ValueError('Rollout sample count differs')
                if any(type(p) is not int or not -100<=p<=100 for p in points) or any(w not in (-1,1) for w in signs):
                    raise ValueError('Invalid rollout outcomes')
                item['sums'][i]+=sum(points)+self.cfg['bonus']*sum(signs)
                self.timing['hypothetical_rollouts']+=len(hands)

    def choose(self, views):
        cfg=self.cfg
        result=[None]*len(views)
        pending=[]
        active=[]
        for index,v in enumerate(views):
            if len(v.actions)==1:
                result[index]=0;self.timing['forced']+=1;continue
            if cfg['worlds']:
                terminal=finish(v,cfg['extra'])
                if terminal is not None:
                    result[index]=terminal;self.timing['finish']+=1;continue
            active.append((index,v))
        start=perf_counter()
        if self.root_batch and len(active)>=8:
            predictions=self.root_batch([v for _,v in active])
        else:
            predictions=[self.root.infer(v)[0] for _,v in active]
        self.timing['root_seconds']+=perf_counter()-start
        for (index,v),q in zip(active,predictions,strict=True):
            ids=sorted(range(len(q)), key=lambda i:-q[i])[:cfg['top']]
            if not cfg['worlds']:
                result[index]=ids[0];self.timing['root_only']+=1;continue
            if cfg['cut']:
                ids=[i for i in ids if q[i]>=q[ids[0]]-cfg['cut']]
                if len(ids)==1:
                    result[index]=ids[0];self.timing['root_only']+=1;continue
            n=cfg['early'] if cfg['early'] and len(v.hand)>=9 and v.target is None else cfg['worlds']
            start=perf_counter()
            hands=self.sampler(v.hand,v.opp_n,v.history,v.seat,n)
            self.timing['sample_seconds']+=perf_counter()-start
            if not hands:
                result[index]=ids[0];self.timing['root_only']+=1;continue
            self.timing['searched_positions']+=1
            staged=bool(cfg['stage'] and len(ids)>2 and len(hands)>cfg['stage'] and v.opp_n!=1)
            pending.append(dict(index=index,v=v,q=q,keep=ids,hands=hands,sums={i:0. for i in ids},
                                staged=staged,chunk=hands[:cfg['stage']] if staged else hands))
        if pending:
            self._score(pending)
            second=[]
            for item in pending:
                if item['staged']:
                    q, sums=item['q'],item['sums']
                    item['keep']=sorted(item['keep'],key=lambda i:(sums[i]/cfg['stage']+cfg['prior']*q[i],q[i]),reverse=True)[:2]
                    item['chunk']=item['hands'][cfg['stage']:]
                    second.append(item)
            if second:self._score(second)
            for item in pending:
                q,sums,n=item['q'],item['sums'],len(item['hands'])
                result[item['index']]=max(item['keep'],key=lambda i:(sums[i]/n+cfg['prior']*q[i],q[i]))
        if any(type(i) is not int or not 0<=i<len(v.actions) for i,v in zip(result,views,strict=True)):
            raise ArithmeticError('Illegal player answer')
        return result


def opponent(job):
    view,name=job
    if name=='RF':
        from runfast.agent import choose
        return choose(view)
    from challenge.match import pick
    return pick(view,name)[0]


@dataclass
class Game:
    seed:int
    seat:int
    state:object=field(init=False)
    first:int=field(init=False)
    steps:list=field(default_factory=list)

    def __post_init__(self):
        self.state=deal(self.seed)
        self.first=self.state.turn

    def play(self,index):
        acts=self.state.actions()
        if type(index) is not int or not 0<=index<len(acts):raise ValueError('Opponent returned an illegal index')
        self.steps.append(index)
        self.state=self.state.play(acts[index])

    def record(self):
        s=self.state
        if s.winner is None:raise ValueError('Unfinished game')
        return dict(seed=self.seed,seat=self.seat,first=self.first,winner=s.winner,score=s.scores[self.seat],
                    left=list(map(len,s.hands)),bombs=list(s.bombs),steps=self.steps)


def play_batch(seeds, actor, enemy, pool=None, reference=None, rf=None):
    games=[Game(seed,seat) for seed in seeds for seat in (0,1)]
    times=dict(waves=0, opponent_choices=0, player_choices=0, cpu_wait_seconds=0., rf_cuda_choices=0, parity_choices=0)
    while True:
        local=[];remote=[]
        for g in games:
            while g.state.winner is None and len(g.state.actions())==1:g.play(0)
            if g.state.winner is None:
                target=local if enemy=='V9' or g.state.turn==g.seat else remote
                target.append((g,View.from_state(g.state)))
        if not local and not remote:break
        batched=rf is not None and enemy=='RF' and len(remote)>=16
        futures=[pool.submit(opponent,(v,enemy)) for _,v in remote] if pool is not None and not batched else None
        predictions=rf.choose_many([v for _,v in remote]) if batched else []
        if batched:times['rf_cuda_choices']+=len(remote)
        if local:
            views=[v for _,v in local]
            indices=actor.choose(views)
            if reference is not None:
                expected=reference.choose(views)
                if indices!=expected:
                    bad=next(j for j,(a,b) in enumerate(zip(indices,expected)) if a!=b)
                    raise AssertionError(('CPU decision differs',local[bad][0].seed,len(local[bad][0].steps),indices[bad],expected[bad]))
                times['parity_choices']+=len(views)
            for (g,_),i in zip(local,indices,strict=True):g.play(i)
            times['player_choices']+=len(local)
        start=perf_counter()
        for index,(g,v) in enumerate(remote):
            if batched:i=predictions[index]
            else:i=futures[index].result() if futures is not None else opponent((v,enemy))
            g.play(i)
        times['cpu_wait_seconds']+=perf_counter()-start
        times['opponent_choices']+=len(remote)
        times['waves']+=1
    rows=[g.record() for g in games]
    return [rows[i:i+2] for i in range(0,len(rows),2)],times


def execute(args):
    sampler=sample_hands
    root_batch=rf=None
    if args.fast:
        from .bulk import Bulk
        from .sample_fast import sample_hands as sampler
        runner=Bulk(weights=args.rollout_weights,root=args.root_weights,chunk_size=args.chunk_size)
        root_batch=runner.roots
        if args.opponent=='RF':
            from .runfast_batch import BatchedRunFast
            rf=BatchedRunFast()
    elif args.cpu_test:
        runner=NativeRollouts(args.rollout_weights)
    else:
        from .rollouts import Rollouts
        runner=Rollouts(weights=args.rollout_weights,chunk_size=args.chunk_size)
    cfg={k:getattr(args,k) for k in DEFAULT}
    actor=BatchPlayer(root_weights=args.root_weights,rollout_weights=args.rollout_weights,cfg=cfg,runner=runner,sampler=sampler,root_batch=root_batch)
    reference=BatchPlayer(root=actor.root,cfg=cfg,runner=NativeRollouts(args.rollout_weights)) if args.check_cpu else None
    args.out.mkdir(parents=True,exist_ok=False)
    files=[Path(__file__),BASE/'gpu/rollouts.py',BASE/'gpu/rollouts.cu',BASE/'pp45/engine.py',
           BASE/'pp45/belief.py',BASE/'compact/quick.py',Path(args.root_weights),Path(args.rollout_weights)]
    if args.fast:files += [BASE/'gpu/sample_fast.py',BASE/'gpu/bulk.py',BASE/'gpu/bulk.cu']
    if args.opponent=='RF':files += [BASE/'gpu/runfast_batch.py',BASE/'runfast/agent.py',BASE/'runfast_data/checkpoint.json']
    elif args.opponent!='V9':files += [BASE/'challenge/match.py',BASE/'challenge/sim.cpp']
    plan=dict(seed=args.seed,deals=args.deals,opponent=args.opponent,workers=args.workers,
              batch_deals=args.batch_deals,search=cfg,cpu_test=args.cpu_test,check_cpu=args.check_cpu,
              fast=args.fast,process_start='spawn',source_sha256={str(f):sha256(f.read_bytes()).hexdigest() for f in files},
              definition='Whole deals swapped between seats. The CUDA fast path includes root scoring, native sampling and RF batches. K8 stays on CPU. Throughput experiment without equal-time strength claim.')
    save(args.out/'plan.json',plan)
    pairs=[];runtime=dict(waves=0,opponent_choices=0,player_choices=0,cpu_wait_seconds=0.,rf_cuda_choices=0,parity_choices=0)
    begin=perf_counter()
    context=mp.get_context('spawn')
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=context) as pool,(args.out/'games.jsonl').open('w') as log:
        for first in range(0,args.deals,args.batch_deals):
            count=min(args.batch_deals,args.deals-first)
            batch,times=play_batch(range(args.seed+first,args.seed+first+count),actor,args.opponent,pool,reference,rf)
            for row in batch:
                log.write(json.dumps(row,separators=(',',':'))+'\n')
            log.flush();pairs.extend(batch)
            for k,v in times.items():runtime[k]+=v
            elapsed=perf_counter()-begin
            save(args.out/'progress.json',dict(completed_deals=len(pairs),seconds=elapsed,games_per_second=2*len(pairs)/elapsed,runtime=runtime,player=actor.timing))
            print(json.dumps(dict(completed_deals=len(pairs),seconds=round(elapsed,3),games_per_second=round(2*len(pairs)/elapsed,3))),flush=True)
    elapsed=perf_counter()-begin
    summary=stats(pairs)
    summary['replay']=verify(pairs)
    summary['performance']=dict(seconds=elapsed,games_per_second=2*len(pairs)/elapsed,runtime=runtime,player=actor.timing,
        scope='Includes process startup, Python referee, root inference, sampling, GPU marshalling and continuation, opponent decisions. Final statistical bootstrap excluded.')
    summary['plan_sha256']=sha256((args.out/'plan.json').read_bytes()).hexdigest()
    save(args.out/'summary.json',summary)
    print(json.dumps(dict(win=summary['win_rate'],net=summary['net'],performance=summary['performance'])),flush=True)
    return summary


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=BASE/'gpu_data/league')
    ap.add_argument('--seed',type=int,default=210010001)
    ap.add_argument('--deals',type=int,default=128)
    ap.add_argument('--batch-deals',type=int,default=128)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--opponent',choices=['K8','V2','RF','V9'],default='K8')
    ap.add_argument('--root-weights',type=Path,default=BASE/'compact_data/v8-6.bin')
    ap.add_argument('--rollout-weights',type=Path,default=BASE/'compact_data/small-5.bin')
    ap.add_argument('--chunk-size',type=int,default=4096)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--cpu-test',action='store_true')
    mode.add_argument('--fast',action='store_true',help='T4 roots and continuations, native sampling, batched RF')
    ap.add_argument('--check-cpu',action='store_true',help='Compare every GPU-selected move with original CPU continuations')
    for k,v in DEFAULT.items():
        if type(v) is bool:ap.add_argument('--no-'+k,dest=k,action='store_false',default=v)
        else:ap.add_argument('--'+k,type=type(v),default=v)
    args=ap.parse_args()
    if min(args.deals,args.batch_deals,args.workers,args.chunk_size)<1:ap.error('Positive counts required')
    execute(args)


if __name__=='__main__':main()
