"""Atomic native distillation shards with full public PP45 histories.

Example: python -m v10.generate --shards 6 --deals 10000 --workers 6 \
    --seed 310000001 --out v10/cache/train

Arrays are raw little-endian float32; sizes.bin stores int32 (T,A).
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json,math,os,shutil,struct,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
CACHE=ROOT/'cache'
DEFAULT_ROOT=BASE/'compact_data/v8-6.bin'
TEACHER_SHA256='434a8e3d8b2ac3cfd19774a656c5769bd15c693c832f142177b5957110d03407'

def digest(path):return sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n');os.replace(tmp,path)

def build():
    CACHE.mkdir(exist_ok=True,parents=True)
    compiler=shutil.which('clang++') or shutil.which('g++')
    if not compiler:raise RuntimeError('C++17 compiler required')
    source=[ROOT/'generate.cpp',ROOT/'features.hpp',*[BASE/'challenge'/n for n in ('sim.cpp','student.cpp','encode.hpp','rules.hpp')]]
    plan=dict(source_sha256={str(p.relative_to(BASE)):digest(p) for p in source},compiler=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0],command=[compiler,'-std=c++17','-O3','-ffp-contract=off'])
    exe=CACHE/'generate';signature=CACHE/'generate-build.json'
    if not exe.exists() or not signature.exists() or json.loads(signature.read_text())!=plan:
        temp=exe.with_suffix('.tmp');subprocess.run(plan['command']+[str(ROOT/'generate.cpp'),'-o',str(temp)],check=True)
        os.replace(temp,exe);save(signature,plan)
    return exe,plan

def teacher_file(path=None):
    if path is not None:file=Path(path).resolve()
    elif (BASE/'challenge/cache/teacher.bin').exists():file=BASE/'challenge/cache/teacher.bin'
    else:
        from challenge.model import weights
        raw=struct.pack('<140417f',*weights(False));CACHE.mkdir(exist_ok=True,parents=True);file=CACHE/'teacher.bin'
        if not file.exists():file.write_bytes(raw)
        if file.read_bytes()!=raw:raise ValueError('Cached teacher differs')
    if file.stat().st_size!=140417*4:raise ValueError('Teacher size')
    if digest(file)!=TEACHER_SHA256:raise ValueError('Unpinned teacher export')
    return file

def array_layout(meta):
    n,a,t=(meta[k] for k in ('groups','rows','events'))
    return {'ranks.bin':dict(shape=[n,13,16],dtype='<f4'),'global.bin':dict(shape=[n,32],dtype='<f4'),
            'hist.bin':dict(shape=[t,64],dtype='<f4'),'actions.bin':dict(shape=[a,128],dtype='<f4'),
            'q.bin':dict(shape=[a,2],dtype='<f4'),'sizes.bin':dict(shape=[n,2],dtype='<i4')}

def validate(folder,expected=None):
    folder=Path(folder);meta=json.loads((folder/'meta.json').read_text())
    for k in ('groups','rows','events'):
        if type(meta[k]) is not int or meta[k]<0:raise ValueError('Invalid counts')
    if meta['groups']<1 or meta['rows']<2*meta['groups']:raise ValueError('No action groups')
    layout=array_layout(meta)
    if 'arrays' in meta and meta['arrays']!=layout:raise ValueError('Array layout changed')
    for name,schema in layout.items():
        if (folder/name).stat().st_size!=math.prod(schema['shape'])*4:raise ValueError('Array size '+name)
    if expected is not None:
        if meta.get('provenance')!=expected:raise ValueError('Shard provenance changed')
        for k in ('seed','deals','max_actions','exploration','root_fraction'):
            if meta[k]!=expected[k]:raise ValueError('Shard options changed')
    sizes=list(struct.iter_unpack('<ii',(folder/'sizes.bin').read_bytes()))
    if any(not 0<=t<=32 or not 2<=a<=meta['max_actions'] for t,a in sizes):raise ValueError('Invalid group length')
    if sum(t for t,a in sizes)!=meta['events'] or sum(a for t,a in sizes)!=meta['rows']:raise ValueError('Array offset mismatch')
    return meta

def shard(job):
    exe,teacher,root,folder,cfg=job;folder=Path(folder)
    if folder.exists():return dict(path=folder.name,**validate(folder,cfg))
    folder.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(prefix='.'+folder.name+'-',dir=folder.parent) as temporary:
        work=Path(temporary)
        args=[str(exe),str(teacher),str(root),str(work),str(cfg['seed']),str(cfg['deals']),str(cfg['max_actions']),str(cfg['exploration']),str(cfg['root_fraction'])]
        done=subprocess.run(args,text=True,capture_output=True)
        if done.returncode:raise RuntimeError('Native worker failed '+done.stderr[-1500:])
        meta=validate(work);meta.update(arrays=array_layout(meta),provenance=cfg);save(work/'meta.json',meta);validate(work,cfg);os.replace(work,folder)
    print(done.stdout.strip(),flush=True)
    return dict(path=folder.name,**meta)

def generate(out,seed,shards=6,deals=10000,workers=6,max_actions=24,exploration=.14,root_fraction=.5,root=DEFAULT_ROOT,teacher=None):
    if min(shards,deals,workers)<1 or not 2<=max_actions<=512 or not 0<=exploration<=1 or not 0<=root_fraction<=1:raise ValueError('Invalid options')
    if not 0<=seed<=2**64-shards:raise ValueError('uint64 seed range')
    exe,compilation=build();teacher=teacher_file(teacher);root=Path(root).resolve();out=Path(out).resolve()
    if root.stat().st_size!=59649*4:raise ValueError('Expected V9 root architecture')
    common=dict(deals=deals,max_actions=max_actions,exploration=exploration,root_fraction=root_fraction,teacher_sha256=digest(teacher),root_sha256=digest(root),source_sha256=compilation['source_sha256'])
    names=[f'shard-{i:05d}' for i in range(shards)]
    plan=dict(seed=seed,shards=shards,workers=workers,options=common,paths=names,compiler=compilation['compiler'],layout='little-endian raw; q=Kuapao,V9; sizes=T,A')
    out.mkdir(exist_ok=True,parents=True);path=out/'plan.json'
    if path.exists():
        prior=json.loads(path.read_text());prior.pop('workers',None);copy=dict(plan);copy.pop('workers',None)
        if prior!=copy:raise ValueError('Different data plan exists')
    else:save(path,plan)
    jobs=[(exe,teacher,root,out/name,dict(seed=seed+i,**common)) for i,name in enumerate(names)]
    with ThreadPoolExecutor(max_workers=min(workers,shards)) as pool:meta=list(pool.map(shard,jobs))
    report=dict(plan=plan,groups=sum(m['groups'] for m in meta),rows=sum(m['rows'] for m in meta),events=sum(m['events'] for m in meta),shards=meta)
    save(out/'manifest.json',report)
    print('complete',out,'groups',report['groups'],'rows',report['rows'],'events',report['events'],flush=True)
    return report

def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--shards',type=int,default=6);ap.add_argument('--deals',type=int,default=10000);ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--max-actions',type=int,default=24);ap.add_argument('--exploration',type=float,default=.14);ap.add_argument('--root-fraction',type=float,default=.5)
    ap.add_argument('--root',type=Path,default=DEFAULT_ROOT);ap.add_argument('--teacher',type=Path)
    generate(**vars(ap.parse_args()))
if __name__=='__main__':main()
