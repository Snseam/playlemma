"""Fresh paired latency audit, excluding initialization and any match prefix sharing."""
from time import thread_time_ns,perf_counter_ns
from random import Random
from v10.measure import corpus
from compute.timing import decode
from v13.compact import Specialist
from v13.evidence import write
from .inputs import np,D,sample_hands
from .select import Select as Agent,exact
import sys,json,ctypes as C
from v12.deep import choose

def main():
    cfg=json.loads(sys.argv[1]);seed=int(sys.argv[2])
    rows=corpus(seed,int(sys.argv[3]),0)['positions']
    rng=Random(seed)
    rng.shuffle(rows)
    player=Agent(**cfg)
    actors=[('v14',player),('deep',choose),('specialist',Specialist())]
    for row in corpus(seed+50000,2,0)["positions"]:
        for _,actor in actors:actor(decode(row['view']))
    samples=[]
    for row in rows:
        v=decode(row['view'])
        rec=dict(seed=row['seed'],ply=row['ply'],opp=v.opp_n,stratum=row['stratum'])
        rng.shuffle(actors)
        for k,actor in actors:
            sample_hands.cache_clear();exact.cache_clear()
            for buf in (np.zeros_like(player.buf),player.buf):
                assert player.roller.lib.fast11_init(buf.ctypes.data_as(C.POINTER(C.c_float)),len(buf))
            wall=perf_counter_ns();cpu=thread_time_ns()
            a=actor(v)
            rec[k]=[(thread_time_ns()-cpu)/1e6,(perf_counter_ns()-wall)/1e6,int(a)]
        samples.append(rec)
    def stats(values):
        return dict(mean=float(np.mean(values)),p50=float(np.median(values)),p95=float(np.quantile(values,.95)))
    summary={k:{metric:stats([r[k][j] for r in samples]) for j,metric in enumerate(['cpu_ms','wall_ms'])} for k,_ in actors}
    print(len(samples),summary)
    write(D/(sys.argv[4]+'.json'),dict(cfg=cfg,seed=seed,summary=summary,samples=samples))
if __name__=='__main__':main()
