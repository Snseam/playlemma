"""Replay the extra budget strategy from the shipped files, without network access."""
from pathlib import Path
from hashlib import sha256
import json,zipfile,tempfile,sys,subprocess
from .audit import ROOT,D,read,require,save,digest
def main():
    p=ROOT.parent/'outputs/pp45-v12-all-modes.zip'
    roots={}
    with tempfile.TemporaryDirectory(dir=ROOT/'v12/cache') as t,zipfile.ZipFile(p) as z:
        rows=json.loads(z.read('SHA256SUMS.json'))
        for name,h in rows.items():
            require(sha256(z.read(name)).hexdigest()==h==digest(ROOT/name),name)
        z.extractall(t)
        import random
        for mode in ['pure','strict','time','deep']:
            data= D/('formal-'+mode if mode!='deep' else 'paired-k48')/'K48-A/games.jsonl'
            active=data.read_bytes().splitlines(keepends=True)
            lines=[json.loads(row) for row in active[:256] if row.endswith(b'\n')]
            require(len(lines)==256,'insufficient games')
            roots[mode]=random.Random(44104).sample(lines,8)
        code="""import json,sys
from v12.player import choose,build
from v12.deep import choose as deep
from pp45.engine import deal
from pp45.player import View
build()
results={}
for mode,pairs in json.load(sys.stdin).items():
    checked=0
    for pair in pairs:
        for game in pair['games']:
            s=deal(game['seed'])
            for i in game['steps']:
                v=View.from_state(s)
                if len(v.actions)>1 and v.seat==game['seat']:
                    j=deep(v) if mode=='deep' else choose(v,mode)
                    if i!=j:raise ValueError((mode,game['seed'],i,j))
                    checked+=1
                s=s.play(v.actions[i])
            if s.scores[game['seat']]!=game['score']:raise ValueError('score')
    results[mode]=checked
print(json.dumps(results))"""
        result=subprocess.run([sys.executable,'-B','-c',code],input=json.dumps(roots),cwd=t,capture_output=True,text=True)
        if result.returncode:raise ValueError(result.stderr[-2000:])
        r=dict(path=p.name,sha256=digest(p),files=len(rows),replayed_games=64,decisions=json.loads(result.stdout.splitlines()[-1]),verified=True)
        save(D/'portable.json',r);print(r)
if __name__=='__main__':main()
