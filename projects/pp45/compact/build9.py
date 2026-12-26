"""Compile optimized and reference players. No external data needed."""
from .generate import CACHE,ROOT
from .accelerate import build
from .build import build as original

def fast():
    CACHE.mkdir(exist_ok=True)
    code=(ROOT/"light.cpp").read_text()
    src=CACHE/"combined.cpp"
    src.write_text('#include "../fast.cpp"\nconst float *params=nullptr;\n'
        'inline float student(H h,H p,int n,Move m,const Pass& s,Move a){ return fast_value(params,h,p,n,m,s,a); }\n'
        +code[code.index("struct Observation"):])
    build(src,"quick")

if __name__=="__main__":
    original()
    fast()
