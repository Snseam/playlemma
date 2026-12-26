"""Only earlier development games, one row per seed, no formal files."""
from pathlib import Path
from hashlib import sha256
import gzip,json
SOURCES=['late-strong-V9','confirmdev-V9','late-V9','soft-V9','four-parity-V9','cuda-parity-V9']
if __name__=='__main__':
    out=Path('v12_data/olddev.gz');seen=set();sources=[]
    with gzip.open(out,'wt',compresslevel=5) as f:
        for name in SOURCES:
            p=Path('v11_data/dev')/name/'games.jsonl';n=0
            for line in p.open():
                a,b=json.loads(line)
                assert a['seed']==b['seed'] and a['seed'] not in seen and a['seat']==0 and b['seat']==1
                seen.add(a['seed']);n+=1
                f.write(json.dumps([a['seed'],*[ [x['steps'],x['winner'],x['score']] for x in (a,b)]],separators=(',',':'))+'\n')
            sources.append([str(p),sha256(p.read_bytes()).hexdigest(),n])
    meta=dict(sources=sources,deals=len(seen),sha256=sha256(out.read_bytes()).hexdigest())
    out.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta)
