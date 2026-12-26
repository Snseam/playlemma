"""Second pass. Retain the original validation set and compare to frozen round 1."""
from .train import (argparse,torch,random,np,CACHE,OUT,init,stage,load,shards,
                    atomic_json,predict,time)

@torch.no_grad()
def soft_labels(buckets):
    t0=time.monotonic()
    teacher=init('T',OUT/'round1/T-base/weights.npz').eval()
    for arr in buckets:
        for i in range(0,len(arr[0]),512):
            sub=[x[i:i+512] for x in arr]
            q=predict(teacher,sub)[:,:,:1]
            sub[-1].lerp_(q.expand_as(sub[-1]),.20)
    torch.cuda.synchronize()
    return time.monotonic()-t0

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    args.seed=1172002
    args.out=OUT/'round2'
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    sources=shards(CACHE/'canonical')
    assert len(sources)==6
    train,source=load(sources)
    valid,vsource=load(shards(CACHE/'valid'))
    torch.cuda.empty_cache()
    seconds=soft_labels(train)
    print('resident soft labels',seconds,flush=True)
    atomic_json(args.out/'data.json',dict(train=source,validation=vsource,soft_seconds=seconds,
                 soft_mix=.20,bootstrap='round1/{}-base',teacher='round1/T-base'))
    for name in 'ML':
        model=init(name,OUT/'round1'/(name+'-base')/'weights.npz')
        stage(model,name,train,valid,args,'deep',8,2048,.00048)
        del model
    del train,valid
    torch.cuda.empty_cache()
    for _ in range(120):
        if (OUT/'search3-recovered.json').is_file():break
        time.sleep(1)
    paths=[CACHE/n/'train' for n in ('search','search2','search3')]
    train,source=load(paths)
    valid,vsource=load([p.parent/'validation' for p in paths])
    atomic_json(args.out/'search.json',dict(train=source,validation=vsource))
    teacher=init('T',OUT/'round1/T-base/weights.npz')
    teacher=stage(teacher,'T',train,valid,args,'wide',8,768,.00011)
    for name in 'ML':
        model=init(name,args.out/(name+'-deep')/'weights.npz')
        stage(model,name,train,valid,args,'wide',8,768,.00024,teacher)
    print('ROUND2_OK',flush=True)

if __name__=='__main__':main()
