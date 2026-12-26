"""Build a standalone review with deterministic examples from both confirmations."""
import json
from pathlib import Path
from .lock9 import BATCHES
from .review import get_data,review
from .generate import ROOT,OUT

PICKS=[(131173008,0,"对 4 还是对 8"),(131173002,1,"换座两局都赢"),
       (131173004,0,"出完却扣 6 分"),(131173013,0,"换座两局都输")]
def segment(text,beg,end,new):
    i=text.index(beg)
    j=text.index(end,i+len(beg))
    return text[:i]+new+text[j:]


def build():
    data={}
    for k in ("A","B"):
        name="v9-"+k
        cfg=BATCHES[name]
        pairs=get_data(name)
        stats=json.loads((OUT/name/"summary.json").read_text())
        # Example selection is for teaching only. Summary covers all deals.
        seeds=[s for s,_,_ in PICKS] if k=="A" else []
        for i in range(0,len(pairs),571):
            if len(seeds)>=24:break
            if pairs[i][0]["seed"] not in seeds:seeds.append(pairs[i][0]["seed"])
        games=[review(g,cfg) for s in seeds for g in pairs[s-cfg["seed"]]]
        data[k]=dict(title="正式 "+k+" 批",games=games,
                     summary=f'全批 {stats["games"]:,} 局 · V9 胜率 {100*stats["win_rate"]["mean"]:.2f}% · 场均 {stats["net"]["mean"]:+.3f} 分')
        print(k,len(games),flush=True)
    html=(ROOT.parent/"pp45"/"viewer.html").read_text()
    html=html.replace("跑得快 · 实战复盘","V9 对 Kuapao · 双人跑得快")
    html=html.replace("实验<select","批次<select").replace("当时的决策依据","本手怎么选")
    html=html.replace("<th>余手</th><th>可回压</th><th>估计净分</th>",
                      "<th>网络 q</th><th>先出完</th><th>预计净分</th><th>综合分</th>")
    html=html.replace("max-width:1240px","max-width:1350px").replace("1.65fr) minmax(360px","1.35fr) minmax(440px")
    html=html.replace("font-size:13px}td,th{padding:9px 4px}","font-size:13px}td,th{padding:9px 3px}")
    html=html.replace("</style>","@media(max-width:560px){table{font-size:11px}td,th{padding:9px 3px}.panel{padding:12px}.heading{gap:4px}.layout{display:block}.layout aside{margin-top:16px}h1{font-size:16px}.controls label{display:flex}} </style>")
    html=html.replace('forced?"规则强制":"模型选择"','s.note')
    shortcuts="".join(f'<button data-run="A" data-seed="{s}" data-leg="{leg}">{title}</button>' for s,leg,title in PICKS)
    html=segment(html,'<button data-run="holdout"','</nav>',shortcuts)
    html=segment(html,'<footer>','</footer>',"<footer>每批选 24 副做教学，两局交换策略。顶部统计覆盖该批全部 14,000 副。底部为当前出牌方，明牌仅用于事后复盘。左右键逐手查看，T 代表 10。</footer>")
    html=segment(html,' const ev=played',' const scroll=',"""
 const ev=s.note==="暗牌推演";
 choices.sort((a,b)=>(b[0][4]??-1e6)-(a[0][4]??-1e6)||(b[0][1]??-1e6)-(a[0][1]??-1e6));
 $("why").textContent=s.hint;
 const score=(z,d=2)=>z==null?"—":(z>0?"+":"")+z.toFixed(d);
 $("rows").innerHTML=choices.map(([c,i])=>'<tr class="'+(i===s.a?'selected':'')+'"><td>'+(i===s.a?'✓ ':'')+pretty(c[0])+'</td><td>'+score(c[1],3)+'</td><td>'+(c[2]==null?'—':c[2]+'%')+'</td><td class="'+tone(Number(c[3]))+'">'+score(c[3])+'</td><td>'+score(ev?c[4]:null)+'</td></tr>').join("");
""")
    html=segment(html,' $("guide").textContent=', ' $("result").textContent=',"""
 $("guide").textContent=ev?"按当时可见信息重算。综合分 = 预计增量净分 + （2 × 先出完率 − 1）+ 6 × 网络 q。先出完率来自样本，推演用轻量网络续打，已生效炸分另计。横线表示该项未计算。":"对手暗牌不进入选牌模型。划线处未计算该项，结算按实际牌局计分。";
""")
    html=segment(html,' $("summary").innerHTML=', ' $("seed").replaceChildren();',"""
 $("summary").textContent=r.summary+"　｜　下方为本批教学选局";
""")
    html=html.replace('leg=$("run").value==="holdout"?1:0;jump(0);','leg=0;jump(0);')
    html=html.replace('r.games.length+" 局"','r.games.length+" 局选例"')
    html=html.replace('+" 局 · 同牌换座 · 离线记录"','+" 局选例 · 同牌换座 · 离线复盘"')
    html=html.replace("__EXPERIMENTS__",json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c"))
    path=ROOT.parent/"phase2_reports"/"replay9.html"
    path.write_text(html)
    print(path,path.stat().st_size)


if __name__=="__main__":build()
