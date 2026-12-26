"""Build only the independent agent by default. Benchmark and data are optional."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import struct
import subprocess

ROOT=Path(__file__).resolve().parent
CACHE=ROOT/"cache"


def compile_one(name):
    compiler=shutil.which("clang++") or shutil.which("g++")
    if not compiler:raise RuntimeError("C++17 compiler required")
    fast=name in ("student","posterior")
    dst=CACHE/(name if name=="teach" else name+".so")
    args=[compiler,"-std=c++17","-O3","-ffp-contract="+("fast" if fast else "off")]
    if name!="teach":args+=["-shared","-fPIC"]
    subprocess.run(args+[str(ROOT/(name+".cpp")),"-o",str(dst)],check=True)
    print(dst)


def create(job):
    name,seed,n,top=job
    subprocess.run([str(CACHE/"teach"),str(CACHE/"teacher.bin"),str(CACHE/(name+".bin")),
                    str(seed),str(n),str(top)],check=True)


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark",action="store_true",help="Also compile opponents and fetch the pinned model if missing")
    ap.add_argument("--data",action="store_true",help="Also generate synthetic training data")
    args=ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    names=["student","posterior"]
    if args.benchmark or args.data:
        from .model import weights
        pars=weights(True)
        names.append("sim")
    if args.data:names+=["reader","teach"]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(compile_one,names))
        if args.data:
            (CACHE/"teacher.bin").write_bytes(struct.pack("<140417f",*pars))
            jobs=[("smoke",1201,1000,12)]+[("data"+str(i),23019+i,25000,14) for i in range(5)]
            list(pool.map(create,jobs))


if __name__=="__main__":
    main()
