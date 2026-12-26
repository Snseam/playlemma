"""Batch public-view hypothetical continuations on CUDA without external packages."""
from __future__ import annotations
import ctypes as C
from pathlib import Path
import shutil
import subprocess
from threading import RLock
from pp45.engine import DECK, remove
from challenge.student import M,pack,convert,information

ROOT=Path(__file__).resolve().parent
PARAMS=27265

class Task(C.Structure):
    _fields_=[('us',C.c_uint64),('them',C.c_uint64),('played',C.c_uint64),
              ('target',M),('first',M),('info',C.c_int*16)]


def build(*, cpu=False):
    out=ROOT/'cache'/('rollouts-cpu.so' if cpu else 'rollouts.so')
    out.parent.mkdir(parents=True,exist_ok=True)
    compiler=shutil.which('clang++' if cpu else 'nvcc') or (shutil.which('g++') if cpu else None)
    if not compiler:raise RuntimeError('C++ compiler required' if cpu else 'CUDA nvcc compiler required')
    cmd=[compiler,'-std=c++17','-O3']
    if cpu:cmd+=['-x','c++','-DPP45_CPU_TEST','-ffp-contract=off','-shared','-fPIC']
    else:cmd+=['--fmad=false','-arch=sm_75','--shared','-Xcompiler=-fPIC']
    subprocess.run(cmd+[str(ROOT/'rollouts.cu'),'-o',str(out)],check=True)
    return out


class Rollouts:
    """Inputs are (View, action indices, sampled compatible hands).

    Output is one dict per input, mapping original index to (points, signs).
    No true opponent hand or seed is accepted. Each hypothesis is simulated
    independently, while each simulated actor sees its own private observation.
    """
    _lock=RLock()
    _current={}

    def __init__(self,weights=None,library=None,chunk_size=4096):
        self.weights=Path(weights or ROOT.parent/'compact_data'/'small-5.bin')
        self.library=Path(library or ROOT/'cache'/'rollouts.so').resolve()
        if not 1<=chunk_size<=8192:raise ValueError('chunk_size must be 1..8192')
        self.chunk_size=chunk_size
        blob=self.weights.read_bytes()
        if len(blob)!=PARAMS*4:raise ValueError('Expected 384→64→32→16→1 float32 parameters')
        self.params=(C.c_float*PARAMS).from_buffer_copy(blob)
        self.lib=C.CDLL(str(self.library))
        self.lib.gpu_set_weights.argtypes=[C.POINTER(C.c_float),C.c_int]
        self.lib.gpu_set_weights.restype=C.c_int
        self.lib.gpu_evaluate.argtypes=[C.POINTER(Task),C.c_int,*([C.POINTER(C.c_int)]*3)]
        self.lib.gpu_evaluate.restype=C.c_int
        self.lib.gpu_error.argtypes=[]
        self.lib.gpu_error.restype=C.c_char_p

    def _check(self,code):
        if code:raise RuntimeError(f'CUDA rollout failed ({code}): {self.lib.gpu_error().decode()}')

    def evaluate(self,batches):
        batches=list(batches)
        result=[];tasks=[];dest=[]
        for group,(view,indices,hands) in enumerate(batches):
            indices=tuple(indices);hands=tuple(hands)
            if len(indices)!=len(set(indices)) or any(type(i)is not int or not 0<=i<len(view.actions) for i in indices):
                raise ValueError('Invalid or repeated action indices')
            unseen=remove(DECK,view.hand+tuple(c for _,m in view.history for c in m.cards))
            h=pack(view.hand);played=pack(DECK)-h-pack(unseen)
            from collections import Counter
            stock=Counter(unseen)
            for cards in hands:
                if len(cards)!=view.opp_n or tuple(cards)!=tuple(sorted(cards)) or not Counter(cards)<=stock:
                    raise ValueError('Hypothetical hand incompatible with unseen stock')
            rows={i:([0]*len(hands),[0]*len(hands)) for i in indices};result.append(rows)
            info=(C.c_int*16)(*information(view))
            for i in indices:
                for j,cards in enumerate(hands):
                    tasks.append(Task(h,pack(cards),played,convert(view.target),convert(view.actions[i]),info))
                    dest.append((group,i,j))
        with self._lock:
            if self._current.get(self.library)is not self:
                self._check(self.lib.gpu_set_weights(self.params,PARAMS));self._current[self.library]=self
            for start in range(0,len(tasks),self.chunk_size):
                chunk=tasks[start:start+self.chunk_size];n=len(chunk)
                points=(C.c_int*n)();signs=(C.c_int*n)();status=(C.c_int*n)()
                self._check(self.lib.gpu_evaluate((Task*n)(*chunk),n,points,signs,status))
                for off,(p,w,s) in enumerate(zip(points,signs,status)):
                    if s or w not in(-1,1) or not -100<=p<=100:
                        raise ArithmeticError(f'Invalid rollout at task {start+off}, status {s}, points {p}, sign {w}')
                    group,i,j=dest[start+off]
                    result[group][i][0][j]=p;result[group][i][1][j]=w
        return result
