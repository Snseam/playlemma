"""Reconstruct decisions and simulated results from public information only."""
import argparse
from dataclasses import replace
import json
from statistics import fmean
from pp45.engine import deal,show
from pp45.player import View,label
from pp45.belief import sample_hands
from .lock9 import BATCHES,choose,PRIMARY
from .generate import OUT
from .quick import fast
from .policy import network
from .nine import finish


def explain(view,choice,cfg):
    actions=view.actions
    if len(actions)==1:
        return [[label(actions[0])]],"规则强制","这一手只有一种合法选择。"
    if choose(view)!=choice:raise ValueError("Selected V9 action not reproducible")
    cells=[[label(m)] for m in actions]
    if finish(view,True) is not None:
        if view.hand==actions[choice].cards:
            return cells,"直接收尾","这一手能出完。结算还要计入已生效的炸分。"
        return cells,"保留炸分","未见牌中没有能压住这手炸弹的组合，余牌可一次出完。分两次出可多拿 10 分。"
    q=network("v8-6.bin").infer(view)[0]
    order=sorted(range(len(q)),key=lambda i:-q[i])
    keep=[i for i in order[:PRIMARY["top"]] if q[i]>=q[order[0]]-PRIMARY["cut"]]
    for i in order:cells[i].append(round(q[i],4))
    if len(keep)==1:return cells,"网络筛选","其余动作与首选的网络分差都超过 0.21，本手直接选网络首选。"
    hh=sample_hands(view.hand,view.opp_n,view.history,view.seat,PRIMARY["worlds"])
    if not hh:return cells,"网络回退","相容暗牌样本为空，按网络分数选择。"
    u=replace(view,actions=tuple(actions[i] for i in keep))
    rows=fast().infer(u,hh,len(keep))[1]
    scores={}
    for j,i in enumerate(keep):
        p,w=rows[j]
        net=fmean(p);chance=(1+fmean(w))/2
        total=net+PRIMARY["bonus"]*fmean(w)+PRIMARY["prior"]*q[i]
        cells[i].extend([round(100*chance,1),round(net,3),round(total,4)])
        scores[i]=(total,q[i])
    if max(scores,key=scores.get)!=choice:raise ValueError("Scoring mismatch")
    base,selected=order[0],label(actions[choice])
    if base==choice:why=f"网络和推演都选 {selected}。"
    else:
        why=f"网络首选 {label(actions[base])}，推演后改出 {selected}。"
        why+=f"两个动作的预计净分分别为 {cells[base][3]:+.2f} 和 {cells[choice][3]:+.2f}。"
    why+=f"共比较 {len(keep)} 个候选，各用相同的 {len(hh)} 组相容暗牌。"
    return cells,"暗牌推演",why

def get_data(name):
    cfg=BATCHES[name]
    games=(OUT/name/"games.jsonl").read_text().splitlines()
    if len(games)!=cfg["n"]:raise ValueError("Incomplete batch")
    return [json.loads(line) for line in games]


def review(g,cfg):
    seat=g["seat"]
    s=deal(g["seed"])
    players=[cfg["opponent"]]*2
    players[seat]="V9"
    steps=[]
    for i in g["steps"]:
        m=s.actions()[i]
        v=View.from_state(s)
        if len(v.actions)==1 or s.turn==seat:
            cells,kind,hint=explain(v,i,cfg)
        else:
            cells=[[label(a)] for a in v.actions]
            kind="对手选择"
            hint="这里只展示对手实际选择和合法出法，预测值仅在 V9 一侧复算。"
        steps.append(dict(p=s.turn,hands=[show(h) for h in s.hands],a=i,
                          cards=show(m.cards),target=label(v.target) if v.target else "",
                          bombs=s.bombs,note=kind,hint=hint,cells=cells))
        s=s.play(m)
    if s.scores[seat]!=g["score"] or s.winner!=g["winner"]:raise ValueError("Outcome mismatch")
    return dict(seed=g["seed"],players=players,steps=steps,winner=s.winner,
                scores=s.scores,bombs=s.bombs,left=[show(h) for h in s.hands])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("batch",choices=["v9-A","v9-B","v9-v2max","v9-runfast","v9-k48"])
    ap.add_argument("seed",type=int)
    ap.add_argument("--seat",type=int,choices=(0,1),default=0,help="Seat of V9")
    ap.add_argument("--ply",type=int)
    args=ap.parse_args()
    k=args.batch
    idx=args.seed-BATCHES[k]["seed"]
    if not 0<=idx<BATCHES[k]["n"]:ap.error("Seed outside batch")
    g=review(get_data(k)[idx][args.seat],BATCHES[k])
    if args.ply is not None and not 1<=args.ply<=len(g["steps"]):ap.error("Invalid ply")
    print("牌号",g["seed"],"座位",g["players"])
    for j,r in enumerate(g["steps"],1):
        if args.ply and args.ply!=j:continue
        print(j,g["players"][r["p"]],r["hands"][r["p"]],r["cells"][r["a"]][0],r["note"])
        if args.ply:
            print(r["hint"])
            print("动作 / 网络 q / 先出完率 % / 预计增量净分 / 综合评分")
            for i,c in sorted(enumerate(r["cells"]),key=lambda z:-z[1][4] if len(z[1])>=5 else 999):
                print("*" if i==r["a"] else " ",*c)
    print("先出完",g["players"][g["winner"]],"有效炸",g["bombs"],"净分",g["scores"])


if __name__=="__main__":main()
