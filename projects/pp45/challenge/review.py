"""Offline PP45 review. Recompute V7 from the active player's View only."""
import argparse
import json
from statistics import fmean
from pp45.engine import deal,show
from pp45.player import View,label
from pp45.oracle import one_card_values
from pp45.belief import sample_hands
from phase2.late import solve
from .student import OUT
from .study import load
from .confirm import BATCHES


def explain(view,choice,cfg):
    actions=view.actions
    if len(actions)==1:
        return [[label(actions[0])]],"规则强制","这一手只有一种合法选择。"
    params=cfg["search"]
    model=load(cfg["weights"])
    if model.choose(view,**params)!=choice:
        raise ValueError("Selected V7 action not reproducible")
    hand,n,t=view.hand,view.opp_n,view.target
    cells=[[label(m)] for m in actions]
    if n in (2,3) and len(hand)<=3 and params["late"]:
        vals=solve(view)
        if vals:
            for i,m in enumerate(actions):cells[i]+=[None,None,round(vals[m],3),vals[m]]
            return cells,"残局求解","枚举符合公开记录的暗牌，按一期固定续打对手计算最优回应。表中给出增量净分。"
    hh=sample_hands(hand,n,view.history,view.seat,params["worlds"])
    if n==1 and len(hand)<=8 and hh:
        vals=one_card_values(hand,hh,t)
        for i,m in enumerate(actions):cells[i]+=[None,None,round(vals[m],3),vals[m]]
        return cells,"报单精算","枚举所有符合历史的单张实体牌。表中是选定首手后按最优方式续打的增量净分。"
    if hand==actions[choice].cards:
        return cells,"直接收尾","这一手能出完。结算仍要计入此前已经生效的炸分。"
    q,rows,_=model.infer(view,hh,params["top"])
    for i,r in enumerate(cells):r.append(round(q[i],3))
    if not hh:
        for i,r in enumerate(cells):r.extend([None,None,q[i]])
        return cells,"网络回退","未抽到相容暗牌，采用网络首选。"
    weights=model.weights(view,hh,params["temp"],params["length"],params["power"]) if n!=1 else [1/len(hh)]*len(hh)
    for i,(points,wins) in rows.items():
        net=sum(a*p for a,p in zip(points,weights))
        wr=sum((a+1)*.5*p for a,p in zip(wins,weights))
        val=sum(p*(a+params["bonus"]*b) for a,b,p in zip(points,wins,weights))+params["prior"]*q[i]
        if n==1:
            net,wr=fmean(points),.5*(fmean(wins)+1)
            val=net+params["bonus"]*fmean(wins)+params["prior"]*q[i]
        cells[i].extend([round(wr*100,1),round(net,3),val])
    if max(rows,key=lambda i:(cells[i][4],q[i]))!=choice:raise ValueError(("Different selection",view,choice,cells))
    netbest=max(rows,key=lambda i:cells[i][3])
    raw=max(range(len(q)),key=q.__getitem__)
    if raw!=choice:
        text="网络首选"+label(actions[raw])+"。模拟续打后，综合评分更高的是"+label(actions[choice])+"。"
    else:
        text="网络和推演的首选一致。"
    if netbest!=choice:
        text+="单看预计净分，"+label(actions[netbest])+" 更高。"
    text+=f"比较了 {len(rows)} 个候选，每个候选都用同样的 {len(hh)} 组暗牌。"
    return cells,"暗牌推演",text


def get_data(name):
    cfg=BATCHES[name]
    games=(OUT/name/"games.jsonl").read_text().splitlines()
    if len(games)!=cfg["n"]:raise ValueError("Incomplete batch")
    return [json.loads(line) for line in games]


def review(g,cfg):
    seat=g["seat"]
    s=deal(g["seed"])
    players=[cfg["opponent"]]*2
    players[seat]="V7"
    steps=[]
    for i in g["steps"]:
        m=s.actions()[i]
        v=View.from_state(s)
        if len(v.actions)==1 or s.turn==seat:
            cells,kind,hint=explain(v,i,cfg)
        else:
            cells=[[label(a)] for a in v.actions]
            kind="对手选择"
            hint="这里只展示对手实际选择和合法出法，预测值仅在 V7 一侧复算。"
        steps.append(dict(p=s.turn,hands=[show(h) for h in s.hands],a=i,
                          cards=show(m.cards),target=label(v.target) if v.target else "",
                          bombs=s.bombs,note=kind,hint=hint,cells=cells))
        s=s.play(m)
    if s.scores[seat]!=g["score"] or s.winner!=g["winner"]:raise ValueError("Outcome mismatch")
    return dict(seed=g["seed"],players=players,steps=steps,winner=s.winner,
                scores=s.scores,bombs=s.bombs,left=[show(h) for h in s.hands])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("batch",choices=list(BATCHES))
    ap.add_argument("seed",type=int)
    ap.add_argument("--seat",type=int,choices=(0,1),default=0,help="Seat of V7")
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
