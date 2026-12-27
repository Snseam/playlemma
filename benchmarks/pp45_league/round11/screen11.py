"""Select the full prespecified population, freeze both cohorts before labels."""
from timer11 import *
PLAN=read(HERE/"plan.json")
need(digest(HERE/"plan.json")=="c3ad7e6f45a69bf7fb144cf6e73730d2752a30e30a698ae158adca588b70dad1","plan")
from preflight import old_seeds, signature, WINDOWS
from contextlib import ExitStack


def freshness(end):
    t=monotonic()
    seeds={s for first in PLAN["batches"].values() for s in range(first,first+PLAN["cap"])}
    hands={signature(s) for s in seeds}
    _,groups=old_seeds()
    prior=set.union(*groups.values())
    for first,n in [*WINDOWS.values(),(980000001,128),(981000001,2048),(982000001,2048),
                    (975600000,7694),(991600001,640),(991700001,640),(992710001,1200),(992720001,1200),(992810001,1200),(992820001,1200),(993910001,800),(993920001,800),
                    (994010001,800),(994020001,800)]:
        prior.update(range(first,first+n))
    need(len(hands)==2*PLAN["cap"] and not seeds&prior,"seed overlap")
    for i,s in enumerate(prior):
        if not i%1024:
            check(end)
        need(signature(s) not in hands,"hand overlap")
    save(HERE/"fresh.json",dict(prior=len(prior),seeds=len(seeds),overlap=0,seconds=monotonic()-t))


def screen():
    t,c=monotonic(),process_time()
    end=end_at(215)
    pilot=read(HERE/"pilot.json")
    need(pilot["verified"]==192 and pilot["code"]==digest(HERE/"timer11.py")
         and pilot["timings"]==digest(HERE/"pilot-times.json"),"pilot")
    need(pilot["ms"]==PLAN["ms"] and not any(a["misses"] for a in pilot["metrics"].values()),"pilot budget")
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
    warm(p,end)
    counts={k:dict(misses=0,empty=0,timeouts=0) for k in chosen}
    with ExitStack() as stack:
        out={}
        for k in chosen:
            (HERE/k).mkdir()
            out[k]=stack.enter_context((HERE/k/"features.jsonl").open("x"))
        for j in range(PLAN["target"]):
            for k,items in chosen.items():
                q=items[j]
                v=View.from_state(deal(q["seed"]))
                r=run_three(v,q["ids"],p,j+3*int(k=="b"),PLAN["ms"],end,"forecast")
                print(json.dumps(q|r,separators=(",",":")),file=out[k],flush=True)
                arms=r["arms"]
                counts[k]["misses"]+=int(any(a["overrun"] for a in arms.values()) or
                    not .90<=arms["mix"]["ns"]/arms["base"]["ns"]<=1.10)
                counts[k]["empty"]+=sum(a["empty"] for a in arms.values())
                counts[k]["timeouts"]+=sum(a["timeout"] for a in arms.values())
    manifest={k:digest(HERE/k/"features.jsonl") for k in chosen}
    summary=dict(manifest=manifest,plan=digest(HERE/"plan.json"),seconds=monotonic()-t,
                 cpu=process_time()-c,screen=digest(HERE/"screen.json"),counts=counts,
                 code=digest(Path(__file__)),timer=digest(HERE/"timer11.py"))
    save(HERE/"lock.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    screen()

