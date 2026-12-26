"""Small-5 continuation with larger private caches, world-major evaluation and tracked card counts."""
import ctypes as C
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from challenge.student import H,I,M,pack,convert,information
from pp45.engine import DECK

ROOT=Path(__file__).resolve().parent
CACHE=ROOT/"cache"
WEIGHTS=ROOT.parent/"compact_data"/"small-5.bin"


def build():
    compiler=shutil.which("clang++") or shutil.which("g++")
    if not compiler:raise RuntimeError("C++17 compiler required")
    source=ROOT/"accelerator.cpp"
    files=[source,ROOT.parent/"compact/fast.cpp",ROOT.parent/"challenge/encode.hpp",ROOT.parent/"challenge/rules.hpp"]
    key=sha256(b"".join(p.read_bytes() for p in files)).hexdigest()[:16]
    CACHE.mkdir(exist_ok=True,parents=True)
    target=CACHE/("accel-"+key+".so")
    if not target.exists():
        fd,temporary=tempfile.mkstemp(prefix="accel-build-",suffix=".so",dir=CACHE)
        os.close(fd)
        try:
            result=subprocess.run([compiler,"-std=c++17","-O3","-ffp-contract=off","-fvisibility=hidden",
                                   "-shared","-fPIC",str(source),"-o",temporary],capture_output=True,text=True)
            if result.returncode:raise RuntimeError(result.stderr[-5000:])
            os.replace(temporary,target)
        finally:Path(temporary).unlink(missing_ok=True)
    return target


@lru_cache(maxsize=1)
def library():
    lib=C.CDLL(str(build()))
    lib.fast11_init.argtypes=[C.POINTER(C.c_float),I]
    lib.fast11_init.restype=I
    lib.fast11_evaluate.argtypes=[H,H,I,C.POINTER(M),C.POINTER(I),C.POINTER(M),I,C.POINTER(H),I,
                                 C.POINTER(I),C.POINTER(I)]
    lib.fast11_evaluate.restype=I
    lib.fast11_values.argtypes=[H,H,I,C.POINTER(M),C.POINTER(I),C.POINTER(M),I,C.POINTER(C.c_float)]
    lib.fast11_values.restype=I
    raw=WEIGHTS.read_bytes()
    params=(C.c_float*(len(raw)//4)).from_buffer_copy(raw)
    if len(raw)%4 or not lib.fast11_init(params,len(params)):raise ValueError("small-5 model dimensions")
    return lib


class Fast:
    _lock=threading.Lock()
    def __init__(self):
        self.lib=library()

    @staticmethod
    def _args(view,ids):
        ids=tuple(ids)
        if any(type(i) is not int or not 0<=i<len(view.actions) for i in ids):
            raise ValueError("Invalid legal-action index")
        actions=(M*len(ids))(*(convert(view.actions[i]) for i in ids))
        hand=pack(view.hand)
        pool=pack(DECK)-hand-sum(pack(m.cards) for _,m in view.history)
        info=(I*16)(*information(view))
        return ids,hand,pool,convert(view.target),info,actions

    def evaluate(self,view,ids,hands):
        ids,hand,pool,target,info,actions=self._args(view,ids)
        hands=tuple(hands)
        nw=len(hands)
        if not ids:return []
        if not nw:return [([],[]) for _ in ids]
        worlds=(H*nw)(*(pack(h) for h in hands))
        points=(I*(len(ids)*nw))()
        signs=(I*(len(ids)*nw))()
        with self._lock:
            ok=self.lib.fast11_evaluate(hand,pool,view.opp_n,target,info,actions,len(ids),worlds,nw,points,signs)
        if not ok:raise ArithmeticError("Continuation did not reach a valid terminal state")
        return [(points[i*nw:(i+1)*nw],signs[i*nw:(i+1)*nw]) for i in range(len(ids))]

    def values(self,view,ids=None):
        ids=range(len(view.actions)) if ids is None else ids
        ids,hand,pool,target,info,actions=self._args(view,ids)
        out=(C.c_float*len(ids))()
        with self._lock:
            ok=self.lib.fast11_values(hand,pool,view.opp_n,target,info,actions,len(ids),out)
        if not ok:raise ArithmeticError("Network not initialized")
        return list(out)


if __name__=="__main__":print(build())
