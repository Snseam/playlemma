"""Descriptive leave-one-out sensitivity. Never change the preregistered decision."""
from truth9 import *


def main():
    end=end_at(20)
    data=locked()
    results={}
    for b,rows in data.items():
        f=HERE/b
        errors=read(f/"errors.json")
        truth=lines(f/"deep.jsonl")
        values=[]
        for r,o,t in zip(rows,errors,truth,strict=True):
            check(end)
            need(r["seed"]==t["seed"]==o["seed"],"join")
            values.append(o["primary"][1]-o["primary"][0])
        n=len(values)
        jack=[(sum(values)-z)/(n-1) for z in values]
        idx=jack.index(max(jack))
        worlds=[]
        for pair,ref in zip(rows[idx]["trace"],truth[idx]["labels"],strict=True):
            worlds.append([pair[1][j][0]-pair[0][j][0] for j in [0,1]]+[ref[1]["net"]-ref[0]["net"]])
        results[b]=dict(n=n,improved=sum(x<0 for x in values),worse=sum(x>0 for x in values),
            tied=sum(x==0 for x in values),leave_one_out=[min(jack),max(jack)],
            largest_gain=rows[idx]["seed"],world_gaps=worlds,
            total=sum(values),largest_gain_delta=values[idx])
    save(HERE/"influence.json",results)
    print(results)


if __name__=="__main__":
    main()
