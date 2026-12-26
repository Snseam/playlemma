from .recheck import *
from .followup import freeze
from .adaptive import Adaptive
def main():
    assert digest(D/'followup.json')=='ef972dac73df34bdbb7080268d00ba16ffbd9d2d46df098c0bbc07288edc8126'
    assert freeze()==read(D/'followup.json')
    results=read(D/'next-results.json');fn=Adaptive();paths=[];count=0
    games={int(p.stem) for p in (D/'pack').glob('*.npz')}
    for s in ['cal','test']:games.update(read(D/(s+'.json')))
    for k,start,n in plan()['pairs']:games.update(range(start,start+n))
    seeds=read(D/'followup.json')['prefixes'];games.update(seeds)
    assert len(games)==2288
    changes={}
    for k,start,n in freeze()['pairs']:
        path=D/'next'/(k+'.jsonl');rows=load(path,start);paths.append(path)
        assert len(rows)==n and results[k]==evaluate([path]);games.update(range(start,start+n))
        for op,opp in [('deep',choose),('specialist',Specialist())]:
            diff=[r for r in rows if r['games'][op][0]['steps']!=r['games'][op][1]['steps']]
            changes[k+op]=len(diff)
            for r in rows[:2]+diff[:3]:
                for g in r['games'][op]:
                    s=deal(g['seed'])
                    for i in g['steps']:
                        v=View.from_state(s)
                        if len(v.actions)>1:
                            actual=(opp if s.turn!=g['seat'] else fn)(v)
                            assert actual==i,(r['seed'],i,actual)
                            count+=1
                        s=s.play(v.actions[i])
    assert len(games)==len({tuple(sorted(deal(k).hands)) for k in games})==4336
    assert results['combined']==evaluate(paths)
    obj=dict(choices=count,changed_deals=changes,hashes={p.name:digest(p) for p in paths},distinct_deals=len(games))
    write(D/'next-verified.json',obj);print(obj)
if __name__=='__main__':main()
