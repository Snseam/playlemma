"""Prepare development trajectories. Every row of a deal stays in one split."""
from pathlib import Path
from hashlib import sha256
import gzip,json
ROOT=Path('v11/cache')
def prepare():
    matches=['compact_data/'+k for k in ('d9t','d9s36','d820')]
    matches+=['v10_data/dev-time/M-deep-time-V9']
    meta=[];total=0;seen=set()
    with gzip.open(ROOT/'training.jsonl.gz','wt',compresslevel=6) as out:
        for path in matches:
            file=Path(path)/'games.jsonl'
            rows=file.read_bytes()
            n=0
            for line in rows.splitlines():
                a,b=json.loads(line);s=a['seed']
                assert s==b['seed'] and s not in seen
                seen.add(s)
                unique=[a['steps']]
                if a['steps']!=b['steps']:unique.append(b['steps'])
                out.write(json.dumps([s,unique],separators=(',',':'))+'\n')
                total+=len(unique);n+=1
            meta.append(dict(path=path,deals=n,sha256=sha256(rows).hexdigest()))
    report=dict(sources=meta,split='seed % 10 == 0 reserved for validation',deals=len(seen),games=total,sha256=sha256((ROOT/'training.jsonl.gz').read_bytes()).hexdigest())
    Path('v11_data/sources.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
if __name__=='__main__':prepare()
