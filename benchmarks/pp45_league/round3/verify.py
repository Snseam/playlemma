"""Validate hidden-information boundary and compare only reachable same-lead games."""
from rank import (HERE, events, read, digest, summary, json, end_at, check, Conditional,
                  deep, deal, np, PHASE, BUDGET, REF, sample_hands)
from research.pp45_league.conditional import stratified, reference, support, index, reached, packed_hands
from pp45.engine import PASS, DECK, RANKS, State, remove, legal
from pp45.player import View
from challenge.student import pack
from challenge.stats import verify
from v13.compact import Specialist
from run import metric
from time import monotonic
from collections import Counter
from math import comb


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def validate(r, v, row, actor, extra):
    stock, caps = support(v)
    # Independent forward count, no ticket decoder.
    d = Counter({0:1})
    for n,c in zip(stock,caps):
        nxt = Counter()
        for u,mass in d.items():
            for k in range(min(15-u,c)+1):
                nxt[u+k] += mass*comb(n,k)
        d = nxt
    require(d[15] == index(stock,caps)[2], "physical multiplicity")
    generated = [packed_hands(v,BUDGET), stratified(v), reference(v)]
    ranks = 3*np.arange(13,dtype=np.uint64)
    arrays = (np.concatenate(generated)[:,None] >> ranks) & 7
    require((arrays <= caps).all() and (arrays.sum(1) == 15).all(), "invalid pass")
    first = v.history[0][1]
    count = 0
    for h in arrays[::64]:
        hand = tuple(r for n,r in zip(h,RANKS) for _ in range(int(n)))
        require(legal(hand,len(v.hand),first) == (PASS,), "referee disproved pass")
        count += 1
    if extra:
        require(list(map(pack,sample_hands(v.hand,15,v.history,v.seat,544))) == generated[0].tolist(),
                "unpacked baseline differs")
        start = deal(r["seed"])
        require(deep.choose(View.from_state(start)) == r["lead"], "wrong opening")
        hands = list(start.hands)
        alt = next(tuple(r for n,r in zip(h,RANKS) for _ in range(int(n))) for h in arrays[:544]
                   if pack(hands[1-v.seat]) != int(h @ (1 << ranks)))
        hands[1-v.seat] = alt
        other = State(tuple(hands), v.seat).play(first).play(PASS)
        require(View.from_state(other) == v and actor(View.from_state(other)) == row["strat"]["action"],
                "hidden hand changed decisions")
        try:
            actor(start)
        except ValueError:
            pass
        else:
            raise ValueError("full State accepted")
    return count


def play(seed, seat, actor, enemy, end, cache):
    s = deal(seed)
    first = s.turn
    steps = []
    while s.winner is None:
        check(end)
        v = View.from_state(s)
        policy = actor if s.turn == seat else enemy
        if len(v.actions) == 1:
            a = 0
        else:
            if policy is not deep.choose and isinstance(policy, Conditional) and not reached(v):
                policy = deep.choose
            if isinstance(policy, Specialist) and v.opp_n > 3:
                policy = deep.choose
            key = policy,v
            if key not in cache:
                cache[key] = policy(v)
            a = cache[key]
        steps.append(a)
        s = s.play(v.actions[a])
    return dict(seed=seed, seat=seat, first=first, steps=steps, winner=s.winner, score=s.scores[seat],
                bombs=list(s.bombs),left=list(map(len,s.hands)))


def run(name, end, actor, specialist):
    f = HERE/name
    data = read(f/"rank.json")
    rows = [json.loads(line) for line in (f/"ranking.jsonl").read_text().splitlines()]
    require(summary(rows) == data["summary"] and digest(f/"ranking.jsonl") == data["sha256"], "rank report")
    checks = extra = 0
    games = []
    for j, ((r,v),row) in enumerate(zip(events(name),rows,strict=True)):
        check(end)
        require(r["seed"] == row["seed"] and row["deep"] == row["iid"]["action"], "bad row")
        checks += validate(r,v,row,actor,j%16==0)
        extra += j%16==0
        if name == "pilot":
            continue
        cache = {}
        games.append({o:{arm:[play(r["seed"],seat,player,enemy,end,cache) for seat in (0,1)]
                     for arm,player in (("iid",deep.choose),("strat",actor))}
                     for o,enemy in (("deep",deep.choose),("specialist",specialist))})
    result = dict(views=len(rows), valid_hands=len(rows)*(2*BUDGET+REF), referee_checks=checks,
                  hidden_replacements=extra)
    if games:
        path = f/"games.jsonl"
        text = "".join(json.dumps(g,separators=(",",":"))+"\n" for g in games)
        if not path.exists():
            with path.open("x") as output:
                output.write(text)
        require(path.read_text() == text, "game reproduction")
        result["sha256"] = digest(path)
        result["games"] = 8*len(games)
        for o in ("deep","specialist"):
            totals = {}
            for arm in ("iid","strat"):
                pairs = [g[o][arm] for g in games]
                totals[arm] = dict(replay=verify(pairs),
                    wins=[sum(g["seat"]==g["winner"] for g in pair)/2 for pair in pairs],
                    score=[sum(g["score"] for g in pair)/2 for pair in pairs])
            for r,g in zip(rows,games):
                pos = g[o]["iid"][0]["first"]
                require(g[o]["strat"][1-pos] == g[o]["iid"][1-pos], "non-lead changed")
                for arm in ("iid","strat"):
                    require(g[o][arm][pos]["steps"][2] == r[arm]["action"], "history action")
            result[o] = {}
            for k in ("wins","score"):
                a,b = [totals[arm][k] for arm in ("iid","strat")]
                result[o][k] = dict(iid=metric(a),strat=metric(b),delta=metric([y-x for x,y in zip(a,b)]))
    return result


if __name__ == "__main__":
    end = end_at(145)
    start = monotonic()
    actor, specialist = Conditional(), Specialist()
    reports = {k:run(k,end,actor,specialist) for k in ("pilot","a","b")}
    reports["seconds"] = monotonic()-start
    print(json.dumps(reports, indent=2))
