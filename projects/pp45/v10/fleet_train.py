"""Train round 3 with the independent 13k-deal archive, exactly once per epoch."""
from hashlib import sha256
from pathlib import Path
import ctypes as C,ctypes.util,io,tarfile,json
ARCHIVE='759496bdb14862267227351b194025edd69c31c724e640837280e5a4ca8a532e'
def unpack(file,folder):
    buf=Path(file).read_bytes()
    if sha256(buf).hexdigest()!=ARCHIVE:raise ValueError('unrecognized training archive')
    from gpu.zstd_runtime import library
    z=C.CDLL(library())
    z.ZSTD_decompress.restype=C.c_size_t
    z.ZSTD_decompress.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t]
    tmp=C.create_string_buffer(320*1024**2)
    n=z.ZSTD_decompress(tmp,len(tmp),buf,len(buf))
    if n>len(tmp):raise ValueError('invalid compressed content')
    expected={'fleet-manifest.json'}|{f'{s}/{k}' for s in ('train','validation') for k in
              ['ranks.bin','sizes.bin','actions.bin','hist.bin','q.bin','results.bin','global.bin','meta.json']}
    with tarfile.open(fileobj=io.BytesIO(tmp[:n]),mode='r:') as tar:
        for o in tar:
            if o.isdir() and o.name in ('train','validation'):continue
            if not o.isfile() or o.name not in expected:raise ValueError(o.name)
            expected.remove(o.name)
            p=folder/o.name;p.parent.mkdir(exist_ok=True,parents=True)
            raw=tar.extractfile(o).read()
            if p.exists() and p.read_bytes()!=raw:raise ValueError('existing file changed')
            p.write_bytes(raw)
    if expected:raise ValueError(expected)
    seen=set()
    for s,count in [('train',27233),('validation',3001)]:
        obj=json.loads((folder/s/'meta.json').read_text())
        if obj['groups']!=count:raise ValueError(s)
        for key,digest in obj['sha256'].items():
            if sha256((folder/s/key).read_bytes()).hexdigest()!=digest:raise ValueError(key)
        for a,b in obj['seed_ranges']:
            assert 674000001<=a<=b<=674999999 and seen.isdisjoint(range(a,b+1))
            seen.update(range(a,b+1))
    if len(seen)!=13000:raise ValueError('invalid deal split')
    print('verified fleet13k',len(seen),ARCHIVE,flush=True)

def main():
    from .train import argparse,OUT,CACHE,random,np,torch,load,stage,init,atomic_json
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--archive',default='fleet13k.tar.zst')
    a=parser.parse_args();a.out=OUT/'round3';a.out.mkdir(exist_ok=True)
    a.seed=1173103;torch.set_num_threads(2);torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    unpack(a.archive,CACHE/'fleet13k')
    paths=[CACHE/n for n in ('search','search2','search3','fleet13k')]
    train,source=load([p/'train' for p in paths]);valid,vsource=load([p/'validation' for p in paths])
    atomic_json(a.out/'search.json',dict(train=source,validation=vsource,archive=ARCHIVE,
        initialization=['round3/T-deep','round2/M-deep','round2/L-deep'],teacher='round3/T-pool'))
    teacher=stage(init('T',a.out/'T-deep/weights.npz'),'T',train,valid,a,'pool',10,1024,.000092)
    for name in 'ML':
        model=init(name,OUT/'round2'/(name+'-deep')/'weights.npz')
        stage(model,name,train,valid,a,'pool',10,1024,.00017,teacher)
    print('ROUND3_OK',flush=True)

if __name__=='__main__':main()
