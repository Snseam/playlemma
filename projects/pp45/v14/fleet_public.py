"""Generate public-view games of the two frozen opponents. Seeds only reach the referee."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,time
from pp45.engine import deal
from pp45.player import View
from v12.deep import choose
from v13.compact import Specialist
actor=None
def init():
    global actor
    actor=Specialist()
def block(seed):
    rows=[]
    for key in range(seed,seed+16):
        s=deal(key);seat=key%2;first=s.turn;steps=[]
        while s.winner is None:
            v=View.from_state(s)
            j=0 if len(v.actions)==1 else (actor(v) if s.turn==seat else choose(v))
            if type(j)!=int or not 0<=j<len(v.actions):raise ValueError('action')
            steps.append(j);s=s.play(v.actions[j])
        rows.append(dict(seed=key,seat=seat,first=first,winner=s.winner,score=s.scores[seat],steps=steps,left=list(map(len,s.hands)),bombs=list(s.bombs)))
    path=Path('out')/(str(seed)+'.jsonl')
    path.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
    return seed,len(rows)
def main():
    c=json.load(open('jobs.json'));assert c['deals']%16==0
    Path('out').mkdir()
    t=time.monotonic()
    with ProcessPoolExecutor(c['cpus'],initializer=init) as pool:
        for i,record in enumerate(pool.map(block,range(c['start'],c['start']+c['deals'],16))):
            print(i+1,record,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':main()
