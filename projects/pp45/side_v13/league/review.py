"""Recheck all downloaded results with the local judge and frozen manifests."""
from .matches import score
from .history import OUT,read,digest
from v13.evidence import ROOT,write
import json,sys
def verify(names):
    for path,expected in read(OUT/'plan.json')['hashes'].items():assert digest(ROOT/path)==expected
    groups={};all_rows=[]
    for name in names:
        if name=='mac':
            paths=[OUT/'games.jsonl'];ref=read(OUT/'scores.json')
        else:
            d=OUT/name;dest=d/'results'
            report=read(dest/'verified.json');assert report['verified'] and report['archive']==digest(d/'result.tar.zst')
            assert read(dest/'cleanup.json')['removed']
            for path,h in read(dest/'digests.json').items():assert digest(dest/path)==h
            paths=sorted((dest/'out').glob('*.jsonl'));ref=report['scores']
        rows=[json.loads(s) for p in paths for s in p.open()]
        assert score(rows)==ref
        groups[name]=dict(deals=len(rows),games=8*len(rows),files={str(p.relative_to(OUT)):digest(p) for p in paths})
        all_rows.extend(rows)
    assert len(set(row['league-deep'][0]['seed'] for row in all_rows))==len(all_rows)
    combined=score(all_rows)
    write(OUT/'review.json',dict(groups=groups,scores=combined))
    for k,v in combined.items():print(k,v['win']['mean'],v['win']['ci95'],v['net']['mean'],v['net']['ci95'])
if __name__=='__main__':verify(sys.argv[1:])
