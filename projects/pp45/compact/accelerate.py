"""Build evaluation-only numerics checks, and the small student.
A float FMA has one fp32 rounding just like a fp64 product+sum stored as fp32
for ordinary parameter ranges. Root features, output and game logic are fixed.
Always test decision agreement before comparing the optimized timing.
"""
from pathlib import Path
import subprocess
from .generate import ROOT,CACHE

def build(path,name):
    out=CACHE/(name+".so")
    subprocess.run(["clang++","-std=c++17","-O3","-ffp-contract=off","-shared","-fPIC",
                    str(path),"-o",str(out)],check=True)
    return out

def make():
    CACHE.mkdir(exist_ok=True)
    build(ROOT/"light.cpp","light")
    src=(ROOT.parent/"challenge"/"sim.cpp").read_text()
    src=src.replace("out[j]=float(double(out[j])+double(x[i])*w[N*i+j]);",
                    "out[j]=std::fma(x[i],w[N*i+j],out[j]);")
    src=src.replace("for(int j=0;j<256;j++)a[j]=float(double(a[j])+x*W[pos*256+j]);",
                    "if(x==1.){for(int j=0;j<256;j++)a[j]+=W[pos*256+j];}"
                    "else for(int j=0;j<256;j++)a[j]=float(double(a[j])+x*W[pos*256+j]);")
    file=CACHE/"sim-fma.cpp"
    file.write_text(src)
    build(file,"sim-fma")
if __name__=="__main__":make()
