"""Cross-check the seed partitions, paired results and remote cleanup receipts."""
import json,gzip
from collections import Counter
from .audit import D,ROOT,read,require,save,digest,deal
from .player import HASHES,load_spec
from .deep import spec
def collect():
    fleet=ROOT/'fleet_v12_data'
    train=set()
    with gzip.open(D/'olddev.gz') as f:
        for row in f:train.add(json.loads(row)[0])
    require(len(train)==read(D/'olddev.json')['deals'],'old dev')
    for p in sorted(D.glob('league/r*/records.jsonl')):
        train.update(json.loads(r)[0] for r in p.open())
    for meta in read(D/'fit2/report.json')['data']:
        train.update(range(meta['start'],meta['start']+meta['deals']))
    dev=set()
    paths=list(D.glob('dev/*/games.jsonl'))
    for p in paths:
        dev.update(json.loads(r)['games'][0]['seed'] for r in p.open())
    local_count=len(dev)
    for path in fleet.glob('results/*/jobs.json'):
        job=read(path)
        if job['mode']!='labels':
            dev.update(range(job['start'],job['start']+job['deals']))
    remote=read(fleet/'closeout.json')
    require(remote['remote_job_roots_and_containers_absent'],'CI cleanup')
    rep=read(fleet/'replication.json')
    require(rep['verified'] and rep['plan_sha256']==digest(fleet/'replication-plan.json'),'fleet plan')
    require(read(fleet/'replication-plan.json')['spec']['policy']==spec()['matches'][0]['first'],'different candidate')
    formal=set();timing=set();replayed=Counter();modes={}
    for folder,proto in [(D/('formal-'+m),load_spec(m)) for m in HASHES]+[(D/'paired-k48',spec())]:
        if (folder/'timing.json').is_file():
            timing.update(r['seed'] for r in read(folder/'timing.json')['rows'])
        res=read(folder/'summary.json')
        audit=read(folder/'audit.json')
        require(audit['verified'] and audit['passed']==res['passed'],folder.name)
        bybatch={}
        for m in proto['matches']:
            batch=m['batch']
            seeds=set(range(m['seed'],m['seed']+m['deals']))
            if batch in bybatch:require(seeds==bybatch[batch],'same batch')
            else:
                require(not formal.intersection(seeds),'reused formal seeds')
                formal.update(seeds);bybatch[batch]=seeds
            x=res['matches'][m['name']]
            require(x['replay']['verified'] and digest(folder/m['name']/'games.jsonl')==x['games_sha256'],m['name'])
            for k in ['games','actions','model_or_policy_choices','forced']:replayed[k]+=x['replay'][k]
        modes[folder.name]=res['passed']
    require(not formal.intersection(train|dev|timing),'formal seeds in training/dev/timing')
    require(not any(715000000 < s < 717000000 for s in formal),'fleet range')
    def key(s):
        state=deal(s)
        return tuple(sorted(state.hands))
    formal_hands={key(s) for s in formal}
    require(len(formal_hands)==len(formal),'formal hands repeated')
    require(not any(key(s) in formal_hands for s in train|dev|timing),'hand collision')
    receipts=sorted(fleet.glob('results/*/verified.json'))
    require(len(receipts)==21,'missing receipt')
    for p in receipts:
        v=read(p);c=read(p.with_name('cleanup.json'))
        require(remote['receipts'][p.parent.name]['archive_sha256']==v['archive'],'archive')
        require(c['job']==p.parent.name==v['job'] and v['verified'] and c['removed'] and c['container_absent'],p.parent.name)
    t4=read(D/'remote-closeout.json')
    require(t4['absent'] and t4['active_jobs']==0 and t4['verified_return_files']==read(D/'training-audit.json')['files'],'T4')
    return dict(formal_unique_deals=len(formal),training_including_validation=len(train),local_dev_unique=local_count,all_dev_unique=len(dev),
                dev_files=len(paths),timing_seeds=len(timing),overlaps=0,fleet_receipts=len(receipts),
                t4_absent=True,replay=dict(replayed),passed_by_mode=modes)
if __name__=='__main__':
    result=collect();save(D/'trace.json',result);print(result)
