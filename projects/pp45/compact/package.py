"""Curated local exports, excluding foreign checkpoints, native binaries and caches."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from .generate import ROOT
BASE=ROOT.parent
TARGET=BASE.parent/'outputs'
DIRECTORIES=('pp45','reports','experiments','tests',
    'phase2','phase2_data','phase2_reports','phase2_tests',
    'challenge','challenge_tests','challenge_data','runfast','runfast_tests','runfast_data',
    'compute','compute_tests','compute_data','compact','compact_tests','compact_data')
CODE_ONLY={
    'compact':['__init__.py','generate.py','quick.py','policy.py','nine.py','build.py','build9.py',
               'accelerate.py','standalone.py','fast.cpp','light.cpp'],
    'pp45':['__init__.py','engine.py','belief.py','player.py','oracle.py','arena.py'],
    'challenge':['__init__.py','student.py','student.cpp','rules.hpp','encode.hpp'],
    'compact_data':['v8-6.bin','small-5.bin']
}
def exported():
    items=[(BASE/'README.md','README.md'),(BASE/'PHASE2.md','PHASE2.md')]
    for sub in DIRECTORIES:
        for f in (BASE/sub).rglob('*'):
            path=f.relative_to(BASE)
            if f.is_symlink() or any(p.startswith('.') or p in ('cache','__pycache__') for p in path.parts):continue
            if not f.is_file() or f.suffix not in ('.md','.html','.csv','.txt','.py','.cpp','.hpp','.bin','.json','.jsonl'):continue
            if f.suffix=='.bin' and sub not in ['challenge_data','compact_data']:raise ValueError(path)
            items.append((f,str(path)))
    return items

def save(items,name,folder):
    file=TARGET/name
    checks=[]
    with ZipFile(file.with_suffix('.tmp'),'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for src,entry in sorted(items,key=lambda t:t[1]):
            blob=src.read_bytes()
            checks.append(f"{sha256(blob).hexdigest()}  {entry}")
            z.writestr(folder+'/'+entry,blob)
        z.writestr(folder+'/SHA256SUMS','\n'.join(checks)+'\n')
    file.with_suffix('.tmp').replace(file)
    with ZipFile(file) as z:
        if z.testzip() or len(z.namelist())!=len(set(z.namelist())):raise ValueError('Damaged archive')
        for item in z.namelist():
            if '/cache/' in item or item.endswith(('.pt','.js','.so','.pyc','.dylib')):raise ValueError(item)
    print(file.name,len(items),file.stat().st_size,sha256(file.read_bytes()).hexdigest())

def small():
    files=[(BASE/sub/n,sub+'/'+n) for sub,names in CODE_ONLY.items() for n in names]
    save([*files,(ROOT/'PLAYER.md','README.md')],"pp45-v9-player.zip","pp45-v9-player")

if __name__=="__main__":
    TARGET.mkdir(exist_ok=True)
    small()
    save(exported(),"pp45-phase2.zip","pp45-lab")
