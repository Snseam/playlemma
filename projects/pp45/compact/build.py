"""Build both FP32-parameter players with the same clang++ contraction policy."""
import subprocess
from .generate import ROOT,CACHE

def build():
    CACHE.mkdir(exist_ok=True)
    for name,source in (("player",ROOT.parent/"challenge"/"student.cpp"),("reference",ROOT.parent/"challenge"/"sim.cpp")):
        subprocess.run(["clang++","-std=c++17","-O3","-ffp-contract=off","-shared","-fPIC",
                        str(source),"-o",str(CACHE/(name+".so"))],check=True)

if __name__=="__main__":build()
