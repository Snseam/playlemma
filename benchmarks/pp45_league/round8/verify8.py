"""Replay both indicators and all outcome paths, plus live calls on mistakes."""
from compare import load_rows, paired, lines, label, replay
from cross import *
from pp45.engine import State, remove, DECK


def verify():
    t=monotonic()
    end=end_at(90)
    p=Paired()
    data=load_rows()
    result={}
    for b,rows in data.items():
        check(end)
        path=HERE/b/"paths.jsonl"
        report=read(HERE/b/"report.json")
        need(report["paths"]==digest(path) and report["lock"]==digest(HERE/"lock.json"),"hash")
        paths=lines(path)
        y,steps=replay(rows,paths,end)
        stats=paired(rows,y)
        need(all(report[k]==v for k,v in stats.items()) and steps==report["steps"],"report")
        tops=[]
        for method in ("new","control"):
            key=lambda j: (rows[j] if method=="new" else rows[j]["control"])["score"]
            chosen=set(sorted(range(len(y)),key=key,reverse=True)[:len(y)//4])
            top={j for j in chosen if y[j]}
            need(len(top)==stats[method]["covered"],"independent ranking")
            tops.append(top)
        need((len(tops[0]-tops[1]),len(tops[1]-tops[0]))==
             (stats["positive_new_only"],stats["positive_old_only"]),"matched positives")
        failures={x[0]["seed"] for x in stats["new"]["examples"].values() if x}
        examples=[]
        changed=0
        for row,g in zip(rows,paths,strict=True):
            s=deal(row["seed"])
            v=View.from_state(s)
            alt=next(z for z in games(v,64) if z.hands[1-v.seat]!=s.hands[1-v.seat])
            expected=paired_feature(View.from_state(alt),row["ids"],64,p,end)
            need(all(expected[k]==row[k] for k in expected),"recompute after substitution")
            # Rebuild a simulated reply with a different hidden opener remainder.
            for i in row["ids"]:
                after=alt.play(v.actions[i])
                rv=View.from_state(after)
                unseen=remove(DECK,rv.hand+rv.target.cards)
                h=unseen[:rv.opp_n]
                if h==after.hands[v.seat]:
                    h=unseen[-rv.opp_n:]
                hands=list(after.hands)
                hands[v.seat]=h
                replacement=State(tuple(hands),rv.seat,after.target,after.bombs,after.history)
                other=View.from_state(replacement)
                need(h!=after.hands[v.seat] and rv==other and choose(rv,p)==choose(other,p),"reply private")
                changed+=1
            if row["seed"] in failures:
                need(label(row,p,end)==g,"live failure replay")
                examples.append(dict(seed=row["seed"],new=row["score"],old=row["control"]["score"],
                     leads=row["ids"],fast=[a["fast"]["win"] for a in g["arms"]],
                     full=[a["deep"]["win"] for a in g["arms"]]))
        result[b]=dict(deals=len(rows),reply_substitutions=changed,steps=steps,examples=examples)
    out=dict(batches=result,seconds=monotonic()-t)
    save(HERE/"verified.json",out)
    print(out)


if __name__=="__main__":
    verify()
