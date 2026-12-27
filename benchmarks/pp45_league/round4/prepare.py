"""Export only public candidate properties, never the deal seed or opponent."""
from pathlib import Path
import json, sys
from itertools import islice
from hashlib import sha256
from time import monotonic
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"round3"))
from rank import deal, read, digest, check, end_at
from pp45.engine import RANKS, DECK, plays, remove
from pp45.player import View


def shape(m):
    n=len(m.cards)
    return [dict(single=1,pair=2,triple=3,four=4,bomb=0,straight=1,pairs=2,plane=3)[m.kind],
            dict(straight=n,pairs=n//2,plane=n//5).get(m.kind,1), RANKS.index(m.rank)]


def case(v, i):
    if not isinstance(v,View) or v.history or len(v.hand)!=15:
        raise ValueError("opening only")
    lead=v.actions[i]
    rest=remove(v.hand,lead.cards)
    if not rest:
        raise ValueError("finished")
    routes=[]
    for m in plays(rest):
        after=remove(rest,m.cards)
        if not after:
            routes=[None]
            break
        if any(z.cards==after for z in plays(after)) and shape(m) not in routes:
            routes.append(shape(m))
    return dict(stock=[DECK.count(r)-v.hand.count(r) for r in RANKS],lead=shape(lead),
                own=max((j for j,r in enumerate(RANKS) if rest.count(r)==4),default=-1),routes=routes)


def jobs(end):
    p=HERE.parent/"round3/bias.jsonl"
    if digest(p)!=read(HERE/"bias.json")["sha"]:
        raise ValueError("bias file")
    for line in p.read_text().splitlines():
        check(end)
        q=json.loads(line)
        v=View.from_state(deal(q["seed"]))
        for i in q["ids"]:
            yield case(v,i)


def worker():
    guard_source=HERE.parent/"node/reply.cjs"
    if digest(guard_source)!="f960106bde48ef949dbaae19115221ff77aed0bfffddb9fa14af9dbb31f99f36":
        raise ValueError("Unexpected version of the Windows guard")
    src=guard_source.read_text()
    # The pilot needs only one compute thread. Keep the verified CI and memory
    # checks, and repeat them just before writing either output.
    src=src.replace("if (low ||", """if (process.env.PP45_LEAGUE_STOP && fs.existsSync(process.env.PP45_LEAGUE_STOP))
    throw Error('Stopped');
  if (process.env.PP45_BATCH_END && Date.now() >= 1000*Number(process.env.PP45_BATCH_END))
    throw Error('Deadline');
  if (low ||""")
    src=src.replace("os.setPriority(0,", "if (os.getPriority(0) < os.constants.priority.PRIORITY_BELOW_NORMAL) os.setPriority(0,")
    src=src.replace("['-Q']", "['-Q'], {timeout:5000}")
    src=src.replace("const chunks = await", "const chunks = n === 1 ? [rows.map(row=>trial(row,repetitions))] : await")
    src=src.replace("const data = JSON.stringify", "guard();\n    const data = JSON.stringify")
    return (src[:src.index("function trial")] + (HERE/"kernel.js").read_text()
          + src[src.index("function guard"):]).encode()


if __name__=="__main__":
    start=monotonic()
    rows=list(islice(jobs(end_at(50)),32))
    if len(rows)!=32:
        raise ValueError("incomplete")
    folder=HERE/"pilot"
    folder.mkdir()
    for k,data in (("jobs.json",json.dumps(rows,separators=(",",":")).encode()),("risk.cjs",worker())):
        (folder/k).write_bytes(data)
        print(folder.name,k,sha256(data).hexdigest())
    print("routes",sum(bool(x["routes"]) for x in rows),"seconds",monotonic()-start)
