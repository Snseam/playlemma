"""Independently sampled deep references, opened only after a complete forecast lock."""
from itertools import islice
from screen11 import *


def lines(path):
    return list(map(json.loads,path.read_text().splitlines()))


def locked(end):
    lock=read(HERE/"lock.json")
    for key,path in (("plan","plan.json"),("screen","screen.json"),("code","screen11.py"),("timer","timer11.py")):
        need(lock[key]==digest(HERE/path),"lock "+key)
    survey=read(HERE/"screen.json")
    need(survey["sha"]==digest(HERE/"screen.jsonl"),"screen digest")
    source=lines(HERE/"screen.jsonl")
    cohorts={}
    for k,start in PLAN["batches"].items():
        check(end)
        path=HERE/k/"features.jsonl"
        need(lock["manifest"][k]==digest(path),"prediction digest")
        rows=lines(path)
        candidates=[(s,ids) for name,s,ids,n in source if name==k]
        need([s for s,_ in candidates]==list(range(start,start+survey["scanned"][k])),"seed order")
        need([(r["seed"],r["ids"]) for r in rows]==[(s,i) for s,i in candidates if i[0]!=i[1]],"selection")
        need(len(rows)==PLAN["target"] and rows[-1]["seed"]==candidates[-1][0],"size")
        misses=0
        for j,r in enumerate(rows):
            arms=r["arms"]
            need(list(arms)==r["order"]==list(ORDERS[(j+3*int(k=="b"))%6]),"arm order")
            for m,a in arms.items():
                need(a["n"]==len(a["trace"])==a["blocks"]*BLOCK[m] and a["n"]>0 and not a["empty"],"empty")
                need(40000000<=a["ns"]<=80000000 and not a["timeout"],"timeout")
                need(a["overrun"]==(a["ns"]>44000000),"time check")
                need(a["gap"]==sum(b[0]-a[0] for a,b in a["trace"])/a["n"],"net gap")
            misses+=int(any(a["overrun"] for a in arms.values()) or not .9<=arms["mix"]["ns"]/arms["base"]["ns"]<=1.1)
        need(lock["counts"][k]==dict(misses=misses,empty=0,timeouts=0),"clock manifest")
        cohorts[k]=rows
    return cohorts


def references(v):
    return list(islice(stream(v,"independent-reference"),PLAN["reference"]))


def truth():
    t,c=monotonic(),process_time()
    end=end_at(505)
    data=locked(end)
    lock=digest(HERE/"lock.json")
    with ExitStack() as stack:
        files={k:stack.enter_context((HERE/k/"deep.jsonl").open("x")) for k in data}
        for j in range(PLAN["target"]):
            for k,rows in data.items():
                check(end)
                start=monotonic()
                r=rows[j]
                v=View.from_state(deal(r["seed"]))
                labels=[]
                for h in references(v):
                    s=world(v,h)
                    pair=[]
                    for i in r["ids"]:
                        result=continuation(s,i,end)
                        need(result==continuation(s,i,end,result["steps"]),"referee replay")
                        pair.append(result)
                    labels.append(pair)
                print(json.dumps(dict(seed=r["seed"],labels=labels,seconds=monotonic()-start),
                                 separators=(",",":")),file=files[k],flush=True)
            if (j+1)%3==0:
                print(j+1,round(monotonic()-t,2),flush=True)
    check(end)
    need(lock==digest(HERE/"lock.json"),"lock changed")
    summary=dict(lock=lock,code=digest(Path(__file__)),hashes={k:digest(HERE/k/"deep.jsonl") for k in data},
                 seconds=monotonic()-t,cpu=process_time()-c)
    save(HERE/"truth.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    truth()
