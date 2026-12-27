"""Single sealed run. No holdout generation before all choices are on disk."""
from public13 import *
import os
from datetime import datetime
from collections import Counter

PLAN="d80b6d71525f35e88b20c8f8e00083df269e1fc76385ed18f3871d1685a9c9c7"
P=read(HERE/"plan.json")
need(digest(HERE/"plan.json")==PLAN and P["code"]==digest(HERE/"public13.py"),"protocol")
need(P["start"]==FIRST and P["selection"]!=P["holdout"],"domains")
STATUS=Path(os.environ["PP45_LEAGUE_STOP"]).parent/"pp45/STATUS.md"


def note(message):
    with STATUS.open("a") as f:
        print("\n"+datetime.now().strftime("%H:%M:%S")+" "+message,file=f,flush=True)


def rows(name):
    return [json.loads(line) for line in (HERE/name).read_text().splitlines()]


def emit(file,item):
    print(json.dumps(item,separators=(",",":")),file=file,flush=True)


def gaps(paths):
    return [b["net"]-a["net"] for a,b in paths]


def decide(v,ids,end):
    validate(v)
    if ids[0]==ids[1]:
        return dict(paths=[],gap=None,se=None,switch=False,choice=ids[0])
    paths=evaluate(v,ids,P["selection"],P["draws"],end)
    points=gaps(paths)
    gap=mean(points)
    se=stdev(points)/sqrt(len(points))
    switch=sum(points)>0 and sum(points)**2>sum(x*x for x in points)
    need(switch==(gap-se>1e-10),"SE criterion")
    return dict(paths=paths,gap=gap,se=se,switch=switch,choice=ids[int(switch)])


def validate_lock():
    lock=read(HERE/"lock.json")
    need(lock["plan"]==PLAN==digest(HERE/"plan.json"),"locked protocol")
    for name,sha in lock["files"].items():
        need(digest(HERE/name)==sha,"lock "+name)
    data=rows("selection.jsonl")
    need([q["seed"] for q in data]==list(range(FIRST,FIRST+P["n"])),"full census")
    need([(q["seed"],q["ids"]) for q in data]==[(q["seed"],q["ids"]) for q in rows("scan.jsonl")],"candidates")
    for q in data:
        need(len(q["paths"])==(8 if q["ids"][0]!=q["ids"][1] else 0),"selection completeness")
        need(q["choice"]==q["ids"][int(q["switch"])],"choice")
        d=gaps(q["paths"])
        need(q["switch"]==(sum(d)>0 and sum(d)**2>sum(z*z for z in d)),"threshold")
    return data


def main():
    t,c=monotonic(),process_time()
    end=end_at(594)
    pilot=read(HERE/"pilot.json")
    need(pilot["code"]==P["code"] and digest(HERE/"fresh.json")==pilot["fresh"] and
         read(HERE/"fresh.json")["overlap"]==0 and digest(HERE/"pilot-paths.json")==pilot["paths"],"pilot")
    p=Paired()
    count=0
    work=0
    with (HERE/"scan.jsonl").open("x") as f:
        for seed in range(FIRST,FIRST+P["n"]):
            check(end)
            s=deal(seed)
            v=View.from_state(s)
            ids,n=leads(v,p)
            need(substitute(s)==v,"public")
            emit(f,dict(seed=seed,ids=ids,n=n))
            count+=int(ids[0]!=ids[1])
            work+=n
    scan=monotonic()-t
    print("scan",count,scan,flush=True)
    need(count>=P["minimum_disagreements"],"pilot only")
    start=monotonic()
    with (HERE/"selection.jsonl").open("x") as f:
        j=0
        for q in rows("scan.jsonl"):
            check(end)
            v=View.from_state(deal(q["seed"]))
            result=decide(v,q["ids"],end)
            emit(f,q|result)
            if result["paths"]:
                j+=1
                if j%10==0:
                    print("selection",j,round(monotonic()-start,1),flush=True)
    selection=monotonic()-start
    files=["scan.jsonl","selection.jsonl","pilot.json","fresh.json","public13.py","trial13.py","review13.py"]
    lock=dict(files={name:digest(HERE/name) for name in files},plan=PLAN,scan=scan,work=work,selection=selection,count=count)
    save(HERE/"lock.json",lock)
    frozen=validate_lock()
    lock_sha=digest(HERE/"lock.json")
    changes=sum(q["switch"] for q in frozen)
    note(f"第十三轮扫描 {len(frozen)} 副，分歧 {count} 副，改选 {changes} 副，开局每法 {work} 次推演。筛选 {scan:.2f} 秒、决策 {selection:.2f} 秒。选择已封存，锁 {lock_sha}，尚未生成留出数据。")
    check(end)
    start=monotonic()
    with (HERE/"holdout.jsonl").open("x") as f:
        j=0
        for q in frozen:
            check(end)
            if not q["paths"]:
                continue
            v=View.from_state(deal(q["seed"]))
            paths=evaluate(v,q["ids"],P["holdout"],P["draws"],end)
            emit(f,dict(seed=q["seed"],paths=paths))
            j+=1
            if j%10==0:
                print("holdout",j,round(monotonic()-start,1),flush=True)
    spend=monotonic()-start
    need(j==count and digest(HERE/"lock.json")==lock_sha,"holdout complete")
    save(HERE/"holdout.json",dict(lock=lock_sha,sha=digest(HERE/"holdout.jsonl"),seconds=spend,
                                  total=monotonic()-t,cpu=process_time()-c))
    from review13 import review
    review(end)


if __name__=="__main__":
    main()
