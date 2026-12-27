"""Select the full prespecified population, freeze both cohorts before labels."""
from timing10 import *
PLAN=read(HERE/"plan.json")
need(digest(HERE/"plan.json")=="3870cd889f3f7b496dbad11aab1cec7ae914ab15530ef22fb77ed1c50532d5be","plan")
from preflight import old_seeds, signature, WINDOWS
import os


def freshness(end):
    t=monotonic()
    seeds={s for first in PLAN["batches"].values() for s in range(first,first+PLAN["cap"])}
    hands={signature(s) for s in seeds}
    _,groups=old_seeds()
    prior=set.union(*groups.values())
    for first,n in [*WINDOWS.values(),(980000001,128),(981000001,2048),(982000001,2048),
                    (975600000,7694),(991600001,640),(991700001,640),(992710001,1200),(992720001,1200),(992810001,1200),(992820001,1200),(993910001,800),(993920001,800)]:
        prior.update(range(first,first+n))
    need(len(hands)==2*PLAN["cap"] and not seeds&prior,"seed overlap")
    for i,s in enumerate(prior):
        if not i%1024:
            check(end)
        need(signature(s) not in hands,"hand overlap")
    save(HERE/"fresh.json",dict(prior=len(prior),seeds=len(seeds),overlap=0,seconds=monotonic()-t))


def screen():
    t,c=monotonic(),process_time()
    end=end_at(330)
    pilot=read(HERE/"pilot.json")
    need(pilot["continuations_checked"]==512 and pilot["code"]==digest(HERE/"timing10.py")
         and pilot["sha"]==digest(HERE/"pilot-times.json"),"pilot")
    need(pilot["base"]==PLAN["base"] and pilot["mix"]==PLAN["mix"]==MIX,"pilot budget")
    freshness(end)
    p=Paired()
    chosen={k:[] for k in PLAN["batches"]}
    counts={k:0 for k in chosen}
    work={k:0 for k in chosen}
    with (HERE/"screen.jsonl").open("x") as out:
        for j in range(PLAN["cap"]):
            if all(len(a)==PLAN["target"] for a in chosen.values()):
                break
            if j%96==0:
                print(j,[len(v) for v in chosen.values()],round(monotonic()-t,2),flush=True)
            for name,first in PLAN["batches"].items():
                check(end)
                if len(chosen[name])==PLAN["target"]:
                    continue
                seed=first+j
                v=View.from_state(deal(seed))
                before=deep.load().counts["rollouts"]
                lead=deep.choose(v)
                count=deep.load().counts["rollouts"]-before
                alt=p.opening(v)
                need(lead in alt["ids"] and count==alt["rollouts"],"budget drift")
                ids=[lead,alt["action"]]
                print(json.dumps([name,seed,ids,count]),file=out,flush=True)
                counts[name]+=1
                work[name]+=count
                if lead!=alt["action"]:
                    chosen[name].append(dict(seed=seed,ids=ids))
    screen_time=monotonic()-t
    save(HERE/"screen.json",dict(scanned=counts,chosen={k:len(v) for k,v in chosen.items()},
         work_each=work,seconds=screen_time,sha=digest(HERE/"screen.jsonl")))
    need(all(len(a)==PLAN["target"] for a in chosen.values()),"insufficient")
    manifest={}
    for name,items in chosen.items():
        check(end)
        folder=HERE/name
        folder.mkdir()
        warm(p,end)
        start=monotonic()
        with (folder/"features.jsonl").open("x") as out:
            for idx,q in enumerate(items):
                order=(idx+int(name=="b"))%2
                trace=timed(View.from_state(deal(q["seed"])),q["ids"],PLAN["base"],p,"forecast",order,end)
                print(json.dumps(q|dict(trace=trace,reverse=order),separators=(",",":")),file=out,flush=True)
        manifest[name]=dict(sha=digest(folder/"features.jsonl"),seconds=monotonic()-start)
    summary=dict(manifest=manifest,plan=digest(HERE/"plan.json"),seconds=monotonic()-t,
                 cpu=process_time()-c,screen=digest(HERE/"screen.json"))
    save(HERE/"lock.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    screen()
