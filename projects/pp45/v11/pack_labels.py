"""Store lossless simulation labels in four compressed artifacts, with read-back validation."""
from pathlib import Path
from hashlib import sha256
import ctypes as C
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]/'v11_data'
def groups():
    for i in range(3):
        source=ROOT/f'block{i}'
        info=json.loads((source/'generate.json').read_text())
        yield f'block{i}',[(source/'search.bin',info['sha256']),(source/'groups.jsonl',info['groups_sha256'])]
    info=json.loads((ROOT/'open/done.json').read_text())
    yield 'open',[(ROOT/'open'/f'{i:03d}.npz',sig) for i,sig in enumerate(info['hashes'])]

def check(data,signature):
    if sha256(data).hexdigest()!=signature:raise ValueError('Label checksum mismatch')

def pack():
    z=C.CDLL('libzstd.so.1')
    z.ZSTD_compress.restype=C.c_size_t
    z.ZSTD_compress.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.c_int]
    folder=ROOT/'replay'
    folder.mkdir(exist_ok=True)
    manifest={}
    for name,files in groups():
        sizes=[];parts=[]
        for file,sig in files:
            data=file.read_bytes()
            check(data,sig)
            sizes.append(len(data));parts.append(data)
        raw=b''.join(parts)
        out=C.create_string_buffer(len(raw)+1024*1024)
        n=z.ZSTD_compress(out,len(out),raw,len(raw),6)
        if not 0<n<min(len(out),50000000):raise ValueError(n)
        blob=out.raw[:n]
        (folder/(name+'.zst')).write_bytes(blob)
        manifest[name]=dict(lengths=sizes,size=n,sha256=sha256(blob).hexdigest())
        print(name,n,flush=True)
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2))

def verify(extract=False):
    folder=ROOT/'replay'
    manifest=json.loads((folder/'manifest.json').read_text())
    for name,files in groups():
        path=folder/(name+'.zst')
        meta=manifest[name]
        check(path.read_bytes(),meta['sha256'])
        if not 0<sum(meta['lengths'])<=110000000:raise ValueError(name)
        with subprocess.Popen(['zstd','-dc',str(path)],stdout=subprocess.PIPE) as p:
            for (file,sig),size in zip(files,meta['lengths'],strict=True):
                data=p.stdout.read(size)
                check(data,sig)
                if extract:
                    if file.exists():check(file.read_bytes(),sig)
                    else:
                        with file.open('xb') as f:f.write(data)
            if p.stdout.read(1) or p.wait()!=0:raise ValueError(name)
        print(name,len(files),sum(meta['lengths']),'verified')

if __name__=='__main__':
    if sys.argv[1:]==['pack']:pack()
    elif sys.argv[1:] in (['verify'],['extract']):verify(sys.argv[1]=='extract')
    else:raise SystemExit('pack | verify | extract')
