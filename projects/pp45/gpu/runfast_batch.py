"""FP32 batched runfast inference, exact PP45 decoding, parity and throughput CLI.

Local cached exported weights only. No download, pickle loading, or remote calls.
CPU decoding deliberately reuses runfast.agent.Agent.decide. GPU forward timings
and complete encode/transfer/decode timings are reported separately.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import ctypes as C
import json
from pathlib import Path
from random import Random
import shutil
import statistics
import subprocess
import tempfile
from time import perf_counter

from pp45.engine import deal
from pp45.player import View, label
from runfast.agent import Agent, CACHE, ROOT, encode
from runfast.checkpoint import SHA

SHAPES=((256,80),(256,),(256,256),(256,),(294,256),(294,),(1,256),(1,),(13,256),(13,))
NAMES=('shared.0.weight','shared.0.bias','shared.2.weight','shared.2.bias',
       'actor_head.weight','actor_head.bias','critic_head.weight','critic_head.bias',
       'kicker_head.weight','kicker_head.bias')


def frozen_blob():
    meta=json.loads((ROOT.parent/'runfast_data/checkpoint.json').read_text())
    raw=(CACHE/'weights.bin').read_bytes()
    if meta['checkpoint_sha256']!=SHA or sha256(raw).hexdigest()!=meta['weights_sha256']:
        raise ValueError('Frozen checkpoint/export checksum mismatch')
    if tuple(tuple(meta['tensor_shapes'][k]) for k in NAMES)!=SHAPES:
        raise ValueError('Unexpected tensor layout')
    if len(raw)!=165684*4:
        raise ValueError('Unexpected checkpoint length')
    return raw,meta


class OutputDecoder(Agent):
    """Feed precomputed heads into the unchanged, already-tested PP45 decoder."""
    def __init__(self,outputs):
        self.outputs=outputs
    def forward(self,observation):
        return self.outputs


def decode(view,outputs,heuristics=True):
    return OutputDecoder(outputs).decide(view,heuristics)


class NativeReference(Agent):
    """Use the original C++ forward. Compile in a temp directory if needed."""
    def __init__(self):
        raw,_=frozen_blob()
        self.weights=(C.c_float*(len(raw)//4)).from_buffer_copy(raw)
        self.temporary=None
        try:
            self.lib=C.CDLL(str(CACHE/'infer.so'))
        except OSError:
            compiler=shutil.which('clang++') or shutil.which('g++')
            if not compiler:
                raise RuntimeError('Native CPU reference requires a C++17 compiler') from None
            self.temporary=tempfile.TemporaryDirectory(prefix='pp45-runfast-cpu-')
            out=Path(self.temporary.name)/'infer.so'
            subprocess.run([compiler,'-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',
                            str(ROOT/'infer.cpp'),'-o',str(out)],check=True,capture_output=True)
            self.lib=C.CDLL(str(out))
        self.lib.forward.argtypes=[C.POINTER(C.c_float)]*5
        self.lib.forward.restype=None


class BatchedRunFast:
    """CUDA or CPU PyTorch FP32 forward with the frozen 80→256→256 network."""
    def __init__(self,device='cuda'):
        try:
            import torch
        except ImportError:
            raise RuntimeError('PyTorch must already be present in the execution environment') from None
        self.torch=torch
        self.device=torch.device(device)
        if self.device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but no CUDA device is available')
        if self.device.type not in ('cpu','cuda'):
            raise ValueError('Use cpu or cuda for this FP32 parity benchmark')
        # New and old TF32 settings must not be mixed. Use feature detection
        # to support both the remote runtime and newer PyTorch releases.
        mm=torch.backends.cuda.matmul
        if hasattr(mm,'fp32_precision'):
            mm.fp32_precision='ieee'
            self.precision_control='cuda.matmul.fp32_precision=ieee'
        else:
            torch.set_float32_matmul_precision('highest')
            mm.allow_tf32=False
            self.precision_control='highest; cuda.matmul.allow_tf32=False'
        raw,self.metadata=frozen_blob()
        blob=torch.frombuffer(bytearray(raw),dtype=torch.float32)
        self.weights={}
        start=0
        for name,shape in zip(NAMES,SHAPES):
            n=1
            for dim in shape:n*=dim
            self.weights[name]=blob[start:start+n].reshape(shape).clone().to(self.device)
            start+=n
        if start!=blob.numel():
            raise ValueError('Unused exported parameters')

    def synchronize(self):
        if self.device.type=='cuda':self.torch.cuda.synchronize(self.device)

    def score_tensor(self,x):
        """Return device tensors (main logits, kicker logits, value)."""
        t=self.torch
        if x.ndim!=2 or x.shape[1]!=80 or x.dtype!=t.float32 or x.device!=self.device:
            # CUDA device(index=None) and cuda:0 are semantically identical.
            if not (x.ndim==2 and x.shape[1]==80 and x.dtype==t.float32
                    and x.device.type==self.device.type
                    and (self.device.index is None or x.device.index==self.device.index)):
                raise ValueError('Expected B×80 FP32 observations on the model device')
        w=self.weights
        with t.inference_mode(),t.autocast(device_type=self.device.type,enabled=False):
            h=t.relu(t.nn.functional.linear(x,w['shared.0.weight'],w['shared.0.bias']))
            h=t.relu(t.nn.functional.linear(h,w['shared.2.weight'],w['shared.2.bias']))
            return (t.nn.functional.linear(h,w['actor_head.weight'],w['actor_head.bias']),
                    t.nn.functional.linear(h,w['kicker_head.weight'],w['kicker_head.bias']),
                    t.nn.functional.linear(h,w['critic_head.weight'],w['critic_head.bias']))

    def score_observations(self,rows):
        if not rows:return []
        x=self.torch.tensor(rows,dtype=self.torch.float32,device=self.device)
        a,k,v=(p.cpu().tolist() for p in self.score_tensor(x))
        return [(aa,kk,vv[0]) for aa,kk,vv in zip(a,k,v)]

    def decide_many(self,views,heuristics=True):
        if not views:return []
        active=[i for i,v in enumerate(views) if len(v.actions)>1]
        outputs=self.score_observations([encode(views[i]) for i in active])
        by_index=dict(zip(active,outputs))
        return [decode(v,by_index.get(i),heuristics) for i,v in enumerate(views)]

    def choose_many(self,views,heuristics=True):
        return [i for i,_ in self.decide_many(views,heuristics)]


def generate_views(count,seed):
    """Generate nonforced public views using seeded random legal trajectories."""
    if count<1:raise ValueError('count must be positive')
    views=[];current=seed
    while len(views)<count:
        s=deal(current);rng=Random(current+710003)
        while s.winner is None and len(views)<count:
            v=View.from_state(s)
            if len(v.actions)>1:views.append(v)
            s=s.play(rng.choice(v.actions))
        current+=1
    return views,dict(first_seed=seed,last_seed=current-1,views=count,
                      view_sha256=sha256('\n'.join(map(repr,views)).encode()).hexdigest(),
                      generation='random legal full PP45 trajectories; nonforced decisions only')


def parity(model,native,views,batch_size,atol=.0005,rtol=.0003):
    errors=[0.,0.,0.];bad_values=0;bad_actions=[];counts=Counter()
    for begin in range(0,len(views),batch_size):
        chunk=views[begin:begin+batch_size]
        observations=[encode(v) for v in chunk]
        gpu=model.score_observations(observations)
        for j,(v,x,out) in enumerate(zip(chunk,observations,gpu)):
            ref=native.forward(x)
            for head in range(3):
                a=out[head] if head<2 else [out[head]]
                b=ref[head] if head<2 else [ref[head]]
                errors[head]=max(errors[head],max(abs(u-w) for u,w in zip(a,b)))
                bad_values+=sum(abs(u-w)>atol+rtol*abs(w) for u,w in zip(a,b))
            actual,info=decode(v,out)
            expected,ref_info=native.decide(v)
            counts.update(fallback=int(info['fallback']),projection=int(info['kicker_projection']),
                          last_card_override=int(info['override']))
            if actual!=expected:
                bad_actions.append(dict(row=begin+j,hand=list(v.hand),target=label(v.target) if v.target else None,
                                        native=label(v.actions[expected]),batch=label(v.actions[actual])))
    return dict(passed=not bad_values and not bad_actions,views=len(views),
                exact_actions=len(views)-len(bad_actions),action_mismatches=len(bad_actions),
                value_tolerance=dict(atol=atol,rtol=rtol),values_outside_tolerance=bad_values,
                maximum_absolute_error=dict(zip(('main','kicker','value'),errors)),
                first_mismatches=bad_actions[:12],coverage=dict(counts))


def timing(fn,n,warmup=3,repeats=3,synchronize=lambda:None):
    for _ in range(warmup):fn()
    synchronize()
    spans=[]
    for _ in range(repeats):
        synchronize();beg=perf_counter();fn();synchronize();spans.append(perf_counter()-beg)
    spans.sort()
    return dict(states=n,repeats=repeats,wall_seconds_median=statistics.median(spans),
                states_per_second=n/statistics.median(spans),
                microseconds_per_state=statistics.median(spans)*1e6/n,
                wall_seconds_min=spans[0],wall_seconds_max=spans[-1])


def benchmark(model,native,views,batches,warmup,repeats):
    encoded=[encode(v) for v in views]
    cpu={
        'forward_only':timing(lambda:[native.forward(x) for x in encoded],len(views),warmup,repeats),
        'complete_decision':timing(lambda:[native.decide(v) for v in views],len(views),warmup,repeats)}
    results=[]
    for batch in batches:
        chunks=[views[i:i+batch] for i in range(0,len(views),batch)]
        inputs=[encoded[i:i+batch] for i in range(0,len(views),batch)]
        resident=[model.torch.tensor(x,dtype=model.torch.float32,device=model.device) for x in inputs]
        def resident_forward():
            for x in resident:model.score_tensor(x)
        def transferred_forward():
            for x in inputs:model.score_observations(x)
        def decide():
            for x in chunks:model.decide_many(x)
        row=dict(batch_size=batch,
                 device_resident_forward=timing(resident_forward,len(views),warmup,repeats,model.synchronize),
                 forward_with_host_transfers=timing(transferred_forward,len(views),warmup,repeats,model.synchronize),
                 complete_decision=timing(decide,len(views),warmup,repeats,model.synchronize))
        row['complete_speedup_vs_native']=cpu['complete_decision']['wall_seconds_median']/row['complete_decision']['wall_seconds_median']
        results.append(row)
    return dict(native_cpu=cpu,batches=results,
                timing_scope='wall clock with CUDA synchronization before and after each full corpus; no TF32/autocast; resident forward excludes transfer and decoding; complete includes encoding, host transfers, unchanged CPU semantic selection')


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--device',default='cuda');ap.add_argument('--views',type=int,default=2048)
    ap.add_argument('--seed',type=int,default=125000001)
    ap.add_argument('--batches',type=int,nargs='+',default=[1,32,256,1024])
    ap.add_argument('--warmup',type=int,default=3);ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--threads',type=int,default=1)
    ap.add_argument('--output',type=Path,default=Path('gpu_data/runfast_batch.json'))
    a=ap.parse_args()
    if a.views<1 or min(a.batches)<1 or a.warmup<0 or a.repeats<1 or a.threads<1:ap.error('invalid positive count')
    model=BatchedRunFast(a.device)
    model.torch.set_num_threads(a.threads)
    native=NativeReference();views,corpus=generate_views(a.views,a.seed)
    check=parity(model,native,views,max(a.batches))
    print('parity',check,flush=True)
    report=dict(model='frozen run_fast_2p_16 PP45 cross-rule adapter',corpus=corpus,
                device=str(model.device),torch_version=model.torch.__version__,
                cuda_version=model.torch.version.cuda,torch_threads=model.torch.get_num_threads(),
                gpu_name=model.torch.cuda.get_device_name(model.device) if model.device.type=='cuda' else None,
                precision='FP32',precision_control=model.precision_control,
                checkpoint_sha256=SHA,weights_sha256=model.metadata['weights_sha256'],
                code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),parity=check,
                performance=benchmark(model,native,views,a.batches,a.warmup,a.repeats))
    a.output.parent.mkdir(exist_ok=True,parents=True)
    tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');tmp.replace(a.output)
    print(a.output,flush=True)
    if not check['passed']:raise SystemExit('FP32 parity failed; detailed report saved')

if __name__=='__main__':main()
