"""Fresh paired latency audit, excluding initialization and any match prefix sharing."""
from time import thread_time_ns,perf_counter_ns
from random import Random
from v10.measure import corpus
from compute.timing import decode
from .compact import Specialist
from .evidence import np,D,write
from v12.deep import choose

def main():
    seed=742000001
    rows=corpus(seed,50,0)['positions']
    rng=Random(seed)
    rng.shuffle(rows)
    actors=[('deep',choose),('specialist',Specialist())]
    for row in corpus(seed+50000,2,0)["positions"]:
        for _,actor in actors:actor(decode(row['view']))
    samples=[]
    for row in rows:
        v=decode(row['view'])
        rec=dict(seed=row['seed'],ply=row['ply'],opp=v.opp_n,stratum=row['stratum'])
        rng.shuffle(actors)
        for k,actor in actors:
            wall=perf_counter_ns();cpu=thread_time_ns()
            a=actor(v)
            rec[k]=[(thread_time_ns()-cpu)/1e6,(perf_counter_ns()-wall)/1e6,int(a)]
        samples.append(rec)
    def stats(values):
        return dict(mean=float(np.mean(values)),p50=float(np.median(values)),p95=float(np.quantile(values,.95)))
    summary={k:{metric:stats([r[k][j] for r in samples]) for j,metric in enumerate(['cpu_ms','wall_ms'])} for k,_ in actors}
    print(len(samples),summary)
    write(D/'timing.json',dict(seed=seed,summary=summary,samples=samples))
if __name__=='__main__':main()
