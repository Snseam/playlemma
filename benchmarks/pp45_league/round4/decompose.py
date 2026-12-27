"""Score the fast model using a separate Python referee for every action."""
from pathlib import Path
import sys, json
from time import monotonic
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"round3"))
from rank import paired_stat, deal, digest, check, end_at, np, read
from pp45.player import View
from research.pp45_league.paired import Paired


def score(s, first, actor, end):
    seat = s.turn
    steps = []
    while s.winner is None:
        check(end)
        v = View.from_state(s)
        i = first if not steps else 0
        if steps and len(v.actions)>1:
            i = next((j for j,m in enumerate(v.actions) if m.cards==v.hand),None)
            if i is None:
                i = int(np.argmax(actor.roller.values(v)))
        steps.append(i)
        s = s.play(v.actions[i])
    return dict(winner=s.winner,seat=seat,left=list(map(len,s.hands)),score=s.scores[seat],
                steps=steps,bombs=s.bombs)


def parts(g):
    a = g["seat"]
    n = g["left"][1-g["winner"]]
    sign = 1 if a==g["winner"] else -1
    x = np.array([sign*n if n<15 else 0,sign*30 if n==15 else 0,
                  10*(g["bombs"][a]-g["bombs"][1-a])])
    if sum(x)!=g["score"]:
        raise ValueError("scoring")
    return x


def main():
    begin = monotonic()
    end = end_at(50)
    p = Paired()
    if not p.roller.lib.fast11_init(p.params,len(p.params)):
        raise ValueError("weights")
    path = HERE.parent/"round3/bias.jsonl"
    if digest(path)!=read(HERE/"bias.json")["sha"]:
        raise ValueError("bias")
    actual = {g["seed"]:g for g in (json.loads(line) for line in path.read_text().splitlines())}
    rows = []
    for batch in ("a","b"):
        f = HERE.parent/"round2"/batch
        path = f/"games.jsonl"
        if digest(path)!=read(f/"summary.json")["report"]["sha256"]:
            raise ValueError("frozen control")
        for line in path.read_text().splitlines():
            x = json.loads(line)
            if x["seed"] not in actual:
                continue
            a = actual[x["seed"]]
            s = deal(x["seed"])
            fast = [score(s,i,p,end) for i in a["ids"]]
            deep = [x["games"]["deep"][arm][s.turn] for arm in ("control","paired")]
            row = dict(seed=x["seed"],fast_games=fast)
            for key,games in (("deep",deep),("matched",fast)):
                d = parts(games[1])-parts(games[0])
                w = [int(g["winner"]==s.turn) for g in games]
                if [sum(d),w[1]-w[0]]!=a[key]:
                    raise ValueError(("mismatch",x["seed"],d,w,a[key]))
                row[key] = d.tolist()
            rows.append(row)
    if len(rows)!=212:
        raise ValueError("incomplete")
    data = {k: np.array([x[k] for x in rows]) for k in ("deep","matched")}
    data["bias"] = data["matched"]-data["deep"]
    result = {k:{m:dict(total=int(sum(d)),nonzero=int(np.count_nonzero(d)),**paired_stat(d))
                 for m,d in zip(("ordinary","shutout","bomb"),v.T)} for k,v in data.items()}
    path = HERE/"components.jsonl"
    with path.open("x") as out:
        for row in rows:
            print(json.dumps(row,separators=(",",":")),file=out)
    print(json.dumps(dict(results=result,seconds=monotonic()-begin,sha=digest(path)),indent=2))


if __name__=="__main__":
    main()
