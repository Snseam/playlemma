from .arena import *
from . import player as p
import gzip

def main():
    from collections import defaultdict
    traces=[json.loads(r) for r in gzip.open(D/'traces.gz')][:100]
    totals=defaultdict(int);calls=Counter()
    f=p.Response()
    def wrap(fn,k):
        def measure(*args,**kw):
            t=time.thread_time_ns();out=fn(*args,**kw)
            totals[k]+=time.thread_time_ns()-t;calls[k]+=1
            return out
        return measure
    f.root.infer=wrap(f.root.infer,'root')
    f.roller.evaluate=wrap(f.roller.evaluate,'rollouts')
    f.enemy=wrap(f.enemy,'nested_deep')
    p.sample_hands=wrap(p.sample_hands,'sampling')
    p.evidence=wrap(p.evidence,'posterior')
    p.solve=wrap(p.solve,'ending_inclusive')
    fn=wrap(f,'total')
    for pair in traces:
        for g in pair:
            s=deal(g['seed'])
            for i in g['steps']:
                v=View.from_state(s)
                if v.seat!=g['seat'] and len(v.actions)>1:fn(v)
                s=s.play(v.actions[i])
    y={k:dict(calls=calls[k],mean_ms=t/1e6/calls[k],fraction=t/totals['total']) for k,t in totals.items()}
    print(y);write(D/'profile.json',y)
if __name__=='__main__':main()
