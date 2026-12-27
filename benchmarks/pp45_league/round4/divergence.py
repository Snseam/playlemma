"""Find the first different choice, preserving the whole deal as the sampling unit."""
from collections import Counter
from time import monotonic
from audit_pilot import HERE, check, end_at, read, digest, deal, records, require, json


def main():
    start=monotonic()
    end=end_at(40)
    path=HERE/"components.jsonl"
    require(digest(path)==read(HERE/"components.json")["sha"],"matched")
    log={r["seed"]:r for r in records(path)}
    stats={name:Counter() for name in ("all","changed_winner","unchanged_winner")}
    selected=[]
    for b in ("a","b"):
        source=HERE.parent/"round2"/b
        require(digest(source/"games.jsonl")==read(source/"summary.json")["report"]["sha256"],"game file")
        for x in records(source/"games.jsonl"):
            check(end)
            if x["seed"] not in log:
                continue
            c=log[x["seed"]]
            s=deal(x["seed"])
            details=[]
            for arm,fast in zip(("control","paired"),c["fast_games"],strict=True):
                baseline=x["games"]["deep"][arm][s.turn]
                now=s
                changed=fast["winner"]!=baseline["winner"]
                for index,(left,right) in enumerate(zip(baseline["steps"],fast["steps"])):
                    acts=now.actions()
                    if left!=right:
                        require(index>0 and 0<=left<len(acts) and 0<=right<len(acts),"branch")
                        group=("first_reply" if index==1 else "opener_second" if index==2 else
                               "moves_4_to_6" if index<6 else "move_7_plus")
                        info=dict(group=group,ply=index+1,legal=len(acts),who="opener" if now.turn==s.turn else "other",
                                  deep=acts[left].kind,fast=acts[right].kind)
                        break
                    now=now.play(acts[left])
                else:
                    require(baseline["steps"]==fast["steps"] and not changed,"truncated trajectory")
                    info=dict(group="identical")
                for key in ("all","changed_winner" if changed else "unchanged_winner"):
                    stats[key][info["group"]]+=1
                details.append(dict(winner_changed=changed,**info))
            selected.append(dict(seed=x["seed"],batch=b,arms=details))
    require(len(selected)==212 and sum(stats["all"].values())==424,"count")
    def group(changed):
        rows=[q for q in selected if any(a["winner_changed"] for a in q["arms"])==changed]
        return dict(n=len(rows),first_reply_diff=sum(any(a["group"]=="first_reply" for a in q["arms"]) for q in rows),
                    first_two_diff=sum(any(a["group"] in ("first_reply","opener_second") for a in q["arms"]) for q in rows))
    out=HERE/"divergence.jsonl"
    with out.open("x") as f:
        for q in selected:
            print(json.dumps(q,separators=(",",":")),file=f)
    print(json.dumps(dict(candidate_counts=stats,by_deal=dict(changed=group(True),same=group(False)),
                          sha=digest(out),seconds=monotonic()-start),indent=2))


if __name__=="__main__":
    main()
