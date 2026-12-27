"""Descriptive timing diagnostics only. Never refit locked sample counts."""
from statistics import median
from truth10 import *


def summarize(rows):
    result={}
    for order,key in [(0,"base_first"),(1,"mix_first"),(None,"all")]:
        subset=[times for rev,times in rows if order is None or order==rev]
        ratio=[s["mix"]/s["base"] for s in subset]
        total=[sum(s[m] for s in subset) for m in ("base","mix")]
        loo=[(total[1]-s["mix"])/(total[0]-s["base"]) for s in subset]
        result[key]=dict(n=len(ratio),ms=[x/1e6 for x in total],ratio=total[1]/total[0],
                         median_ratio=median(ratio),within=sum(0.9<=r<=1.1 for r in ratio),
                         leave_one_out=[min(loo),max(loo)])
    return result


def audit():
    start=monotonic()
    end=end_at(10)
    pilot=read(HERE/"pilot.json")
    need(digest(HERE/"pilot-times.json")==pilot["sha"],"pilot digest")
    timings=[(rev,times) for stage,rep,index,n,rev,times in read(HERE/"pilot-times.json")
             if stage=="held_timing" and n==PLAN["base"]]
    output={"pilot":summarize(timings)}
    need(len(timings)==64 and output["pilot"]["all"]["ratio"]==pilot["held"]["ratio"],"pilot total")
    for k,rows in locked().items():
        check(end)
        output[k]={}
        for field in ["ns","cpu_ns"]:
            timing=[(r["reverse"],{m:r["trace"][m][field] for m in ("mix","base")}) for r in rows]
            output[k][field]=summarize(timing)
        need(all(output[k]["ns"][order]["n"]==len(rows)//2 for order in ("base_first","mix_first")),"counterbalance")
    output.update(seconds=monotonic()-start,lock=digest(HERE/"lock.json"))
    save(HERE/"clock_audit.json",output)
    print(json.dumps(output,indent=1))


if __name__=="__main__":
    audit()
