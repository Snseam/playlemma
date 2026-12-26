"""Public information only. Distinct native images from both frozen baselines."""
from pathlib import Path
from hashlib import sha256
import shutil,subprocess,ctypes as C
from compact.nine import finish
from compact.standalone import WEIGHTS,check_weights
from challenge.student import H,M,I,F,pack,convert,information
from pp45.engine import DECK
from gpu.sample_fast import sample_hands
from .fast11 import Fast
from . import belief
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'v11/cache'

def build():
    CACHE.mkdir(exist_ok=True,parents=True)
    p=CACHE/'root11.so'
    src=ROOT/'challenge/student.cpp'
    if not p.exists() or any(f.stat().st_mtime>p.stat().st_mtime for f in [src,*src.parent.glob('*.hpp')]):
        subprocess.run([shutil.which('clang++') or 'g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(src),'-o',str(p)],check=True)
    return p

class Root:
    """Load the self-trained root into V11's own library."""
    current=None
    def __init__(self,file,digest):
        check_weights()
        self.lib=C.CDLL(str(build()))
        self.lib.set_student.argtypes=[C.POINTER(C.c_float),I]
        self.lib.set_student.restype=I
        self.lib.score_samples.argtypes=[H,H,I,C.POINTER(M),C.POINTER(I),C.POINTER(M),I,
            C.POINTER(H),I,I,C.POINTER(F),C.POINTER(I),C.POINTER(I),C.POINTER(C.c_float)]
        self.lib.score_samples.restype=None
        buf=file.read_bytes()
        if len(buf)!=59649*4 or sha256(buf).hexdigest()!=digest:raise ValueError('root checksum')
        self.params=(C.c_float*59649).from_buffer_copy(buf)
    def __call__(self,v):
        if Root.current is not self:
            if not self.lib.set_student(self.params,len(self.params)):raise ValueError('root')
            Root.current=self
        n=len(v.actions);moves=(M*n)(*map(convert,v.actions));out=(F*n)()
        h=pack(v.hand);pool=pack(DECK)-h-sum(pack(m.cards) for _,m in v.history)
        self.lib.score_samples(h,pool,v.opp_n,convert(v.target),(I*16)(*information(v)),moves,n,None,0,0,out,None,None,None)
        return list(out)

def shortlist(v,q,top,cut,div):
    ids=sorted(range(len(q)),key=lambda i:-q[i])
    if cut:ids=[i for i in ids if q[i]>=q[ids[0]]-cut]
    if not div or len(ids)<=top:return ids[:top]
    used=set();keep=[]
    def family(i):
        a=v.actions[i]
        return (a.kind,a.rank,len(a.cards))
    for j in range(top):
        i=max(ids,key=lambda k:q[k]-div*(family(k) in used))
        keep.append(i);used.add(family(i));ids.remove(i)
    return keep

def make(cfg):
    if cfg['model']!='V11':
        from v10.policy import make as old
        return old(cfg)
    c=dict(cfg)
    strict=c.get('mode')=='strict';pure=c.get('mode')=='pure'
    if strict:c.update(renew={},follow={},end={},worlds=8,reply=8,top=5,cut=0,stage=0,method='exact',opening={},div=0,late=False,power=0)
    if c.get('root'):root=Root(ROOT/c['root'],c['root_sha'])
    else:root=Root(ROOT/'compact_data/v8-6.bin',WEIGHTS['v8-6.bin'])
    roller=Fast();posterior=None;ending=None
    if c.get('power'):
        from .filter import Posterior
        posterior=Posterior(ROOT/c['filter'],c['filter_sha'])
    if c.get('late'):
        from . import ending
        ending.build()
    def choose(v):
        if len(v.actions)==1:return 0
        if not pure:
            f=finish(v,not strict)
            if f is not None:return f
            if c.get('late') and v.opp_n<=c['late']:
                f=ending.choose(v,c.get('late_bonus',3.))
                if f is not None:return f
        q=root(v)
        if pure:return max(range(len(q)),key=q.__getitem__)
        key='opening' if not v.history else 'renew' if v.target is None else 'follow'
        p={**c,**c[key]} if key in c else c
        if 'end' in c and v.opp_n<=c.get('end_threshold',4):p={**p,**c['end']}
        ids=shortlist(v,q,p.get('top',3),p.get('cut',.21),p.get('div',0))
        if len(ids)==1:return ids[0]
        n=p.get('worlds',34)
        if v.target is not None:n=p.get('reply',n)
        method=p.get('method','exact')
        hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,n) if method=='exact' else belief.sample(v,n,method=method)
        if not hh:return ids[0]
        power=p.get('power',0.)
        w=None
        if power and v.history and 1<v.opp_n<15:
            w=posterior.weights(v,hh,power,p.get('mix',.12))
        prior=p.get('prior',6.);bonus=p.get('bonus',1.)
        stage=p.get('stage',0)
        def values(keep,hands,wt):
            rows=roller.evaluate(v,keep,hands)
            if wt is None:return {i:sum(a)+bonus*sum(b) for i,(a,b) in zip(keep,rows)}
            return {i:sum(z*(x+bonus*y) for x,y,z in zip(a,b,wt)) for i,(a,b) in zip(keep,rows)}
        if stage and len(ids)>2 and len(hh)>stage and v.opp_n>1:
            total=values(ids,hh[:stage],None if w is None else w[:stage])
            mass=stage if w is None else sum(w[:stage])
            ids=sorted(ids,key=lambda i:(total[i]+prior*q[i]*mass,q[i]),reverse=True)[:p.get('keep',2)]
            tail=values(ids,hh[stage:],None if w is None else w[stage:])
            total={i:total[i]+tail[i] for i in ids}
        else:total=values(ids,hh,w)
        return max(ids,key=lambda i:(total[i]/len(hh)+prior*q[i],q[i]))
    def clear():
        belief._sample.cache_clear()
        if ending is not None:ending._history.cache_clear()
        if c.get('power'):
            from . import posterior as mod
            for name in ('_history','_pack','_convert'):
                fn=getattr(mod,name,None)
                if hasattr(fn,'cache_clear'):fn.cache_clear()
    choose.clear_caches=clear
    return choose
