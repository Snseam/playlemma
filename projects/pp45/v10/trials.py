"""Development only. New final seeds are bound in a separate confirmation plan."""
import os
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from .arena import run
from .policy import config
import argparse,json
D=Path('v10_data')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--names',nargs='+',required=True)
    ap.add_argument('--modes',nargs='+',default=['pure','strict'])
    ap.add_argument('--opp',nargs='+',default=['V9','K8'])
    ap.add_argument('--seed',type=int,default=623000001)
    ap.add_argument('--deals',type=int,default=768)
    ap.add_argument('--workers',type=int,default=7)
    ap.add_argument('--tag',default='round1')
    ap.add_argument('--folder',default='dev')
    ap.add_argument('--configs',type=Path)
    args=ap.parse_args()
    plans=json.loads(args.configs.read_text()) if args.configs else {}
    for mode in args.modes:
        for n in args.names:
            for opp in args.opp:
                out=D/args.folder/(n+'-'+mode+'-'+opp)
                if (out/'summary.json').exists():continue
                a=plans.get(n) or config(n,mode,tag=args.tag)
                b=config(opp,mode)
                print('start',out,flush=True)
                r=run(out,a,b,args.seed,args.deals,args.workers)
                print(out.name,r['win_rate'],r['net'],flush=True)
if __name__=='__main__':main()
