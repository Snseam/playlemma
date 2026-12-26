"""Repeat official V9 journals with explicitly separated native images."""
from compact.quick import fast
from . import arena
from .measure import assert_private_caches
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
def start(a,b):
    anchor=fast()
    arena._init(a,b)
    assert_private_caches(dict(zip(("L","V9"),arena._PLAYERS)),anchor)
if __name__=='__main__':
    root=Path("v10_data/confirmation")
    for label in ("V9-A","V9-B"):
        folder=root/label
        plan=json.loads((folder/"plan.json").read_text())
        assert arena._sources()==plan['source_sha256']
        with ProcessPoolExecutor(8,initializer=start,initargs=(plan['first'],plan['second'])) as ex:
            pairs=ex.map(arena._pair,range(plan['seed'],plan['seed']+plan['deals']),chunksize=8)
            total=0
            with (folder/"games.jsonl").open() as f:
                for p,line in zip(pairs,f,strict=True):
                    if p!=json.loads(line):raise AssertionError((label,p[0]['seed']))
                    total+=1
        assert total==plan['deals']
        print(label,'identical',total,flush=True)
        arena.save(root/'recheck'/(label+'.json'),dict(identical_deals=total,identical_games=2*total,
            check='preload V9, require distinct handles in each worker, compare entire games including action indices'))
