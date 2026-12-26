"""Independent checks for the K48-only time budget and 28-endpoint sensitivity."""
from .verify import *
from .deep import spec,HASH
from .diagnose import summarize
from v10 import measure
def check(live):
    folder=D/'paired-k48';p=spec()
    for path,h in p['files'].items():
        if live or '/cache/' not in path:require(digest(ROOT/path)==h,path)
    full=read(folder/'summary.json')
    require(full['protocol_sha256']==HASH,'secondary protocol')
    timing=read(folder/'timing.json');b=read(folder/'budget.json')
    require(digest(folder/'timing.json')==b['timing'] and b['passed'],'budget')
    require(timing['config']==dict(V12=p['matches'][0]['first'],K48=p['matches'][0]['second']),'timed config')
    src=measure.corpus(p['timing']['seed'],p['timing']['n'],0)['positions']
    for a,z in zip(src,timing['rows'],strict=True):
        require((a['seed'],a['ply'])==(z['seed'],z['ply']) and sorted(z['order'])==['K48','V12'],'corpus')
    stats={k:measure._summary(timing['rows'],k,20.) for k in timing['config']}
    require(stats==timing['summary'] and all(stats['V12'][k]['mean_ms']<=stats['K48'][k]['mean_ms'] for k in ('thread_cpu_ms','wall_ms')),'cost')
    for m in p['matches']:
        name=m['name'];d=folder/name
        require(match.summarize(d,m)==full['matches'][name]==read(d/'summary.json'),'results')
        if live:
            match._init(m['first'],m['second'])
            for row in random.Random(90382).sample(match.read_records(d/'games.jsonl',m),12):
                require(same_play(row,match._pair(row['games'][0]['seed'])),'decision mismatch')
        print(name,full['matches'][name]['passed'],flush=True)
    require(full['passed']==all(x['passed'] for x in full['matches'].values()),'decision')
    if live:save(folder/'audit.json',dict(verified=True,rescored=48,passed=full['passed'],timing=stats,
        attribution=summarize([folder/m['name'] for m in p['matches']])))
def sensitivity():
    def ci(vals):
        v,c=np.unique(vals,return_counts=True)
        sim=np.random.default_rng(818553).multinomial(len(vals),c/len(vals),size=100000)
        p=.025/28
        return np.quantile(sim@v/len(vals),[p,1-p]).tolist()
    output={}
    for folder in [D/('formal-'+m) for m in HASHES]+[D/'paired-k48']:
        for name,x in read(folder/'summary.json')['matches'].items():
            path=folder/name/'games.jsonl';require(digest(path)==x['games_sha256'],'journal')
            pairs=[json.loads(row)['games'] for row in path.open()]
            win=ci([sum(a['winner']==a['seat'] for a in pair)/2 for pair in pairs])
            net=ci([sum(a['score'] for a in pair)/2 for pair in pairs])
            output[folder.name+'-'+name]=dict(win=win,net=net,passed=bool(win[0]>.5 and net[0]>0))
    return output
if __name__=='__main__':
    live='--live' in sys.argv;check(live)
    y=sensitivity()
    if live:save(D/'sensitivity28.json',y)
    else:require(read(D/'sensitivity28.json')==y,'sensitivity')
