"""Bundle the frozen local prior and the trained student in a plain float file."""
import argparse
import json
import struct
from .build import CACHE, PARENT, BENCH, digest
from .policy import Student

def bundle(name,config,epoch=None):
    folder=CACHE/name
    chosen=json.loads((folder/'selected.json').read_text())
    train=json.loads((folder/'plan.json').read_text())
    parameters=train['configurations'][config]
    epoch=epoch or chosen['epoch']
    logs=[json.loads(row) for row in (folder/'log.jsonl').read_text().splitlines()]
    net=folder/f'net-{epoch}.bin'
    if digest(net)!=logs[epoch-1]['weights']:
        raise ValueError('invalid trained weights')
    actor=PARENT/'actor-2000.bin'
    q=PARENT/'return.bin'
    for k in (actor,q):
        if not all(item['weights'][k.name]==digest(k) for item in train['train'].values()):
            raise ValueError('invalid parent checkpoint')
    return actor.read_bytes()+q.read_bytes()+net.read_bytes()+struct.pack('<5f',*parameters)

def export(name,config):
    from .ensemble import SECOND
    folder=CACHE/name
    packed=bundle(name,config)
    Student(packed)
    selected=json.loads((folder/'selected.json').read_text())
    BENCH.mkdir(parents=True,exist_ok=True)
    output=BENCH/'policy.bin'
    with output.open('xb') as f:
        f.write(packed)
    with (BENCH/'model.json').open('x') as f:
        json.dump(dict(run=name,epoch=selected['epoch'],config=config,
                       secondary=str(SECOND.relative_to(BENCH)),secondary_sha256=digest(SECOND),
                       aggregate='mean of two independently initialized scores, shared prior',
                       total_bytes=len(packed)+SECOND.stat().st_size,
                       coefficients=struct.unpack('<5f',packed[-20:]),
                       weights=digest(output),bytes=len(packed)),f,indent=2)
        f.write('\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('config',type=int)
    a=p.parse_args()
    export(a.name,a.config)
