"""Extend the teacher while waiting for independent public search shards."""
from .train import init,stage,load,shards,OUT,CACHE,random,np,torch,atomic_json,argparse

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    a=parser.parse_args()
    a.seed=1173003
    a.out=OUT/'round3'
    a.out.mkdir(exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    paths=shards(CACHE/'canonical')
    assert len(paths)==6
    train,source=load(paths)
    valid,vsource=load(shards(CACHE/'valid'))
    atomic_json(a.out/'data.json',dict(train=source,validation=vsource,bootstrap='round1/T-base'))
    torch.cuda.empty_cache()
    stage(init('T',OUT/'round1/T-base/weights.npz'),'T',train,valid,a,'deep',5,1024,.00023)
    print('T_DEEP_DONE',flush=True)

if __name__=='__main__':main()
