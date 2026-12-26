"""One transfer per batch of roots and expansion of public-compatible worlds."""
import ctypes as C
from collections import Counter
from pathlib import Path
import math,subprocess,shutil
from pp45.engine import remove,DECK
from challenge.student import convert,pack,information
from .rollouts import Task,Rollouts,ROOT

I=C.c_int
H=C.c_uint64
F=C.c_float

class Combo(C.Structure):
    _fields_=[('first',Task),('offset',I),('count',I)]


def build(cpu=False):
    path=ROOT/'cache'/('bulk-cpu.so' if cpu else 'bulk.so')
    path.parent.mkdir(exist_ok=True)
    if cpu:
        cmd=[shutil.which('clang++') or 'g++','-x','c++','-DPP45_CPU_TEST','-ffp-contract=off','-shared','-fPIC']
    else:
        cmd=['nvcc','--fmad=false','-arch=sm_75','--shared','-Xcompiler=-fPIC']
    subprocess.run([*cmd,'-O3','-std=c++17',str(ROOT/'bulk.cu'),'-o',str(path)],check=True)
    return path


class Bulk(Rollouts):
    _root_active={}
    def __init__(self,weights=None,root=None,chunk_size=4096,cpu=False):
        super().__init__(weights,ROOT/'cache'/('bulk-cpu.so' if cpu else 'bulk.so'),chunk_size)
        self.lib.expand_evaluate.argtypes=[C.POINTER(Combo),I,C.POINTER(H),I,I,I,*([C.POINTER(I)]*3)]
        self.lib.expand_evaluate.restype=I
        if cpu:return
        path=Path(root or ROOT.parent/'compact_data/v8-6.bin')
        data=path.read_bytes()
        if len(data)!=59649*4:raise ValueError('root model size')
        self.root_params=(F*59649).from_buffer_copy(data)
        self.lib.set_root.argtypes=[C.POINTER(F),I]
        self.lib.set_root.restype=I
        self.lib.root_values.argtypes=[C.POINTER(Task),I,C.POINTER(F)]
        self.lib.root_values.restype=I

    def roots(self,views):
        inputs=[];bounds=[]
        for v in views:
            h=pack(v.hand)
            played=sum(pack(m.cards) for _,m in v.history)
            info=(I*16)(*information(v));target=convert(v.target)
            bounds.append((len(inputs),len(inputs)+len(v.actions)))
            inputs.extend(Task(h,v.opp_n,played,target,convert(m),info) for m in v.actions)
        values=[]
        if not inputs:return [[] for _ in bounds]
        with self._lock:
            if self._root_active.get(self.library) is not self:
                self._check(self.lib.set_root(self.root_params,59649))
                self._root_active[self.library]=self
            for first in range(0,len(inputs),65536):
                chunk=inputs[first:first+65536]
                n=len(chunk);out=(F*n)()
                self._check(self.lib.root_values((Task*n)(*chunk),n,out))
                values.extend(out)
        if not all(map(math.isfinite,values)):raise ValueError('non-finite root score')
        return [values[i:j] for i,j in bounds]

    def evaluate(self,batches):
        jobs=[];hands=[];out=[];refs=[];n=0
        for v,indices,worlds in batches:
            ids=tuple(indices);worlds=tuple(worlds)
            if len(set(ids))!=len(ids) or any(type(i)!=int or not 0<=i<len(v.actions) for i in ids):
                raise ValueError('bad candidate')
            played=tuple(c for _,m in v.history for c in m.cards)
            stock=Counter(remove(DECK,v.hand+played));base=len(hands)
            for cards in worlds:
                if len(cards)!=v.opp_n or tuple(sorted(cards))!=tuple(cards) or not Counter(cards)<=stock:
                    raise ValueError('bad hypothetical hand')
                hands.append(pack(cards))
            rows={};out.append(rows)
            h=pack(v.hand);played=pack(played)
            info=(I*16)(*information(v));target=convert(v.target)
            for i in ids:
                jobs.append(Combo(Task(h,0,played,target,convert(v.actions[i]),info),base,len(worlds)))
                refs.append((rows,i,n,n+len(worlds)))
                n+=len(worlds)
        if n:
            p=(I*n)();w=(I*n)();s=(I*n)()
            with self._lock:
                if self._current.get(self.library) is not self:
                    self._check(self.lib.gpu_set_weights(self.params,len(self.params)))
                    self._current[self.library]=self
                self._check(self.lib.expand_evaluate((Combo*len(jobs))(*jobs),len(jobs),(H*len(hands))(*hands),
                                                    len(hands),n,self.chunk_size,p,w,s))
            if any(s) or any(k not in (-1,1) for k in w) or any(abs(k)>100 for k in p):
                raise ArithmeticError('incomplete batched rollouts')
        for dst,i,a,b in refs:dst[i]=(p[a:b],w[a:b]) if a<b else ([],[])
        return out

if __name__=='__main__':print(build())
