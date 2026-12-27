"""Verify stored paths and recompute all public features with alternative unseen cards."""
from evaluate import population, label, lines, replay, metric
from flip import *


def main():
    t=monotonic()
    end=end_at(75)
    p=Paired()
    evidence={}
    for name,rows in population().items():
        f=HERE/name
        saved=read(f/"report.json")
        need(digest(f/"paths.jsonl")==saved["paths"] and digest(HERE/"lock.json")==saved["lock"],"receipt")
        paths=lines(f/"paths.jsonl")
        y,steps=replay(rows,paths,end)
        need(saved["steps"]==steps and all(v==saved[k] for k,v in metric(rows,y).items()),"report")
        missed=saved["examples"]["missed"][0]["seed"]
        wrong=saved["examples"]["false_alarm"][0]["seed"]
        cases=[]
        for row,path in zip(rows,paths,strict=True):
            s=deal(row["seed"])
            v=View.from_state(s)
            other=next(g for g in games(v,64) if g.hands[1-v.seat]!=s.hands[1-v.seat])
            expected=feature(View.from_state(other),row["ids"],64,p,end)
            need(all(expected[k]==row[k] for k in expected),"feature replay")
            if row["seed"] in (missed,wrong):
                need(label(row,p,end)==path,"live replay")
                cases.append(dict(seed=row["seed"],risk_count=row["score"],actions=row["ids"],
                         fast=[arm["fast"]["win"] for arm in path["arms"]],
                         deep=[arm["deep"]["win"] for arm in path["arms"]]))
        evidence[name]=dict(checked=len(rows),steps=steps,examples=cases)
    save(HERE/"verified.json",dict(batches=evidence,seconds=monotonic()-t))
    print(evidence)


if __name__=="__main__":
    main()
