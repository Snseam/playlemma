"""Full-deep reference on an independent, common stream after forecasts are frozen."""
from screen10 import *


def lines(f):
    return [json.loads(x) for x in f.read_text().splitlines()]


def locked():
    lock=read(HERE/"lock.json")
    need(lock["plan"]==digest(HERE/"plan.json") and lock["screen"]==digest(HERE/"screen.json"),"locked inputs")
    need(read(HERE/"pilot.json")["code"]==digest(HERE/"timing10.py"),"code drift")
    scan=read(HERE/"screen.json")
    need(scan["sha"]==digest(HERE/"screen.jsonl"),"scan digest")
    source=lines(HERE/"screen.jsonl")
    out={}
    for name,start in PLAN["batches"].items():
        f=HERE/name/"features.jsonl"
        need(lock["manifest"][name]["sha"]==digest(f),"feature drift")
        rows=lines(f)
        sample=[(s,i) for k,s,i,_ in source if k==name]
        need([s for s,_ in sample]==list(range(start,start+scan["scanned"][name])),"screen order")
        need([(r["seed"],r["ids"]) for r in rows]==[(s,i) for s,i in sample if i[0]!=i[1]],"selection")
        need(len(rows)==PLAN["target"] and all(len(r["trace"][m]["values"])==PLAN[m] for r in rows for m in ("base","mix")),"size")
        out[name]=rows
    return out


def truth():
    start=monotonic()
    end=end_at(390)
    data=locked()
    out={b:(HERE/b/"deep.jsonl").open("x") for b in data}
    try:
        for j in range(PLAN["target"]):
            for b,rows in data.items():
                check(end)
                t=monotonic()
                r=rows[j]
                v=View.from_state(deal(r["seed"]))
                labels=[]
                for h in draws(v,PLAN["reference"],"reference"):
                    s=world(v,h)
                    pair=[]
                    for i in r["ids"]:
                        g=continuation(s,i,end)
                        need(continuation(s,i,end,g["steps"])==g,"replay")
                        pair.append(g)
                    labels.append(pair)
                print(json.dumps(dict(seed=r["seed"],labels=labels,seconds=monotonic()-t),
                                 separators=(",",":")),file=out[b],flush=True)
            if not (j+1)%5:
                print(j+1,round(monotonic()-start,2),flush=True)
    finally:
        for f in out.values():
            f.close()
    report=dict(lock=digest(HERE/"lock.json"),hashes={b:digest(HERE/b/"deep.jsonl") for b in data},
                seconds=monotonic()-start)
    save(HERE/"truth.json",report)
    print(report,flush=True)


if __name__=="__main__":
    truth()
