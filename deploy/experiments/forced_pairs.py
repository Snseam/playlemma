"""PP45 forced passes: joint response counts for two candidate actions."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations, islice
import json
from math import comb, sqrt
from pathlib import Path
from random import Random
from statistics import fmean

from history import cases
from openings import DECK, KINDS, PASS, RANKS, ROOT, deal, legal, remove, response, sha
from pp45.belief import sample_hands

ROUND = ROOT / "benchmarks/pp45_league/round3"
EXTRA_START = 994500001
BASE = Path(__file__).with_name("pp45_gpu.py")
BASE_SHA = "ad2558a9336811b1cd0f4472aceb71181a726b368f10c4e99e331af3f2efbee2"


def shape(m, left):
    # No bomb survives an earlier forced single/pair pass. A finish has
    # no opponent reply; four-with-three also requires four equal cards.
    n = len(m.cards)
    if m.kind in ("bomb", "four") or n == left:
        return [4, 1, 12]
    return [KINDS[m.kind], {"straight":n, "pairs":n//2, "plane":n//5}.get(m.kind, 1),
            RANKS.index(m.rank)]


def sources():
    return {k:sha(ROUND/k/"ranking.jsonl") for k in ("a", "b")}


def queries(extra):
    if not 0 <= extra <= 16384:
        raise ValueError("Invalid number of new deals")
    for pair, digest in sources().items():
        path = ROUND/pair
        if digest != json.loads((path/"rank.json").read_text())["sha256"]:
            raise ValueError("Frozen round 3 digest mismatch")
        for line in (path/"ranking.jsonl").read_text().splitlines():
            r = json.loads(line)
            s = deal(r["seed"])
            first = s.actions()[r["lead"]]
            if first.kind not in ("single", "pair") or s.play(first).actions() != (PASS,):
                raise ValueError("Unreachable history")
            view = s.play(first).play(PASS)
            actions = view.actions()
            hand = view.hands[view.turn]
            stock = Counter(remove(DECK, hand + first.cards))
            for i, j in combinations(r["ids"], 2):
                a, b = actions[i], actions[j]
                key = "disagree" if {i, j} == {r["deep"], r["strat"]["action"]} else "other"
                row = dict(stock=[stock[x] for x in RANKS], lead=shape(first, 15),
                           a=shape(a, len(hand)), b=shape(b, len(hand)))
                yield row, (r["seed"], key, hand, view.history, view.turn, a, b)
    if not extra:
        return
    rng = Random(376122)
    for source, (seed, hand, events, seat, a) in cases(EXTRA_START, extra):
        options = {}
        left = len(hand)
        first_shape = tuple(shape(a, left))
        for b in legal(hand, 15):
            signature = tuple(shape(b, left))
            if signature != first_shape and signature[0] < 4:
                options[signature] = b
        b = rng.choice(list(options.values()))
        row = dict(stock=source["stock"], lead=shape(events[0][1], 15),
                   a=shape(a, left), b=shape(b, left))
        yield row, (seed, "extra", hand, events, seat, a, b)


def exact(row):
    # Forward rank DP with run lengths for both replies. Physical copies
    # contribute C(n,k). A pass bounds multiplicity, excluding all bombs.
    cap, _, high = row["lead"]
    dp = {(0, 0, 0): 1}
    left = 30
    for i, n in enumerate(row["stock"]):
        left -= n
        max_k = min(n, 3 if i <= high else cap-1)
        def advance(run, k, spec):
            copies, length, end = spec
            if run < 0:
                return -1
            if k < copies or (length > 1 and i == 12):
                return 0
            return -1 if run+1 >= length and i > end else min(run+1, length-1)
        nxt = defaultdict(int)
        for (used, a, b), weight in dp.items():
            for k in range(max(0, 15-used-left), min(max_k, 15-used)+1):
                nxt[used+k, advance(a, k, row["a"]), advance(b, k, row["b"])] += weight*comb(n, k)
        dp = nxt
    return [[sum(dp.values()), sum(w for (_, a, _), w in dp.items() if a == -1)],
            [sum(w for (_, _, b), w in dp.items() if b == -1), dp.get((15, -1, -1), 0)]]


def worker():
    """Specialize the frozen enumeration worker, preserving its safety checks."""
    if sha(BASE) != BASE_SHA:
        raise ValueError("Recheck base kernel before specializing")
    src = BASE.read_text()
    def replace(start, end, new):
        nonlocal src
        i = src.index(start)
        src = src[:i] + new + src[src.index(end, i):]
    replace("ulong total, ulong threshold,", "    uint tid", """ulong cap,
                    ulong ta, int la, ulong ea, ulong tb, int lb, ulong eb) {
""")
    replace("        uint a = replies", "    }\n    __local", """        uint valid = ((x + cap) & HI) == 0;
        uint a = valid & replies(x,ta,la,ea,0);
        uint b = valid & replies(x,tb,lb,eb,0);
        r += (uint4)(valid, a, b, a & b);
""")
    replace("        stock, copies, length", "        physical =", """        stock = row["stock"]
        if len(stock) != 13 or sum(stock) != 30 or not all(0 <= x <= 4 for x in stock):
            raise ValueError("Bad stock")
        limit, length, high = row["lead"]
        if limit not in (1,2) or length != 1 or not 0 <= high < 13:
            raise ValueError("Bad history")
""")
    replace("        ones = ", "        self.run(self.reduce", """        cap = sum((8-(limit if i > high else 4)) << (4*i) for i in range(13))
        def spec(copies, n, end):
            if not (1 <= copies <= 4 and 1 <= n <= 12 and 0 <= end <= 12):
                raise ValueError("Bad action")
            ends = sum(8 << (4*i) for i in range(end+1, 13 if n == 1 else 12))
            return c.c_ulonglong(0x1111111111111*(8-copies)), c.c_int(n), c.c_ulonglong(ends)
        self.run(self.count, N*WIDTH, self.pairs, self.sums, self.results,
                 c.c_ulonglong(cap), *spec(*row["a"]), *spec(*row["b"]))
""")
    replace("        a, b, both, total =", "\n\ndef gpu_status", """        total, a, b, both = (sum(output[i::4]) for i in range(4))
        if not (0 < total <= WORLDS and max(0, a+b-total) <= both <= min(a,b) <= max(a,b) <= total):
            raise ValueError("Joint count bounds")
        return [[total, a], [b, both]]
""")
    return src.encode()


def check_referee(row, context):
    _, _, hand, events, seat, a, b = context
    samples = sample_hands(hand, 15, events, seat, 8)
    if len(samples) != 8:
        raise ValueError("Missing conditional hands")
    for h in samples:
        if legal(h, len(hand), events[0][1]) != (PASS,):
            raise ValueError("Invalid forced pass")
        for m, (copies, length, high) in ((a, row["a"]), (b, row["b"])):
            spec = dict(copies=copies, length=length, high=high, kind=m.kind)
            got = bool(len(hand)-len(m.cards)) and legal(h, len(hand)-len(m.cards), m) != (PASS,)
            if response(spec, h) != got:
                raise ValueError("Referee mismatch")
    return 3*len(samples)


def inputs(extra):
    for i, (row, context) in enumerate(queries(extra)):
        if i < 8 or i % 2048 == 0:
            row["expected"] = exact(row)
        yield row, context


def prepare(folder, extra, limit=None):
    folder.mkdir(parents=True, exist_ok=False)
    data = [row for row, _ in islice(inputs(extra), limit)]
    (folder/"jobs.json").write_text(json.dumps(data, separators=(",", ":")))
    (folder/"worker.py").write_bytes(worker())
    return dict(count=len(data), file=sha(folder/"worker.py"), jobs=sha(folder/"jobs.json"))


def stats(group):
    independent, shared = [], []
    for [[total, a], [b, both]] in group:
        independent.append((a*(total-a)+b*(total-b))/(total*total))
        shared.append((a+b-2*both)/total - ((a-b)/total)**2)
    n = len(group)
    return dict(pairs=n, same_response=sum(a == b == both for (_, a), (b, both) in group),
                common_better=sum(x < y-1e-12 for x, y in zip(shared, independent)),
                common_worse=sum(x > y+1e-12 for x, y in zip(shared, independent)),
                independent_rmse544=sqrt(fmean(independent)/544),
                common_rmse544=sqrt(fmean(shared)/544))


def reference(folder, extra, limit=None):
    """Write a separate CPU reference in the Windows transport format."""
    digest = sha(folder/"jobs.json")
    rows = json.loads((folder/"jobs.json").read_bytes())
    with (folder/"mac-reference.jsonl").open("xb") as out:
        for i, ((row, _), stored) in enumerate(zip(islice(inputs(extra), limit), rows, strict=True)):
            if row != stored:
                raise ValueError(f"Input mismatch at {i}")
            out.write((json.dumps([digest, i, *exact(row)]) + "\r\n").encode())
    return verify(folder, extra, limit, cpu=True)


def verify(folder, extra, limit=None, *, cpu=False):
    if (folder/"worker.py").read_bytes() != worker():
        raise ValueError("Worker mismatch")
    jobs = folder/"jobs.json"
    digest = sha(jobs)
    counts = folder/("mac-reference.jsonl" if cpu else "counts.jsonl")
    groups = defaultdict(list)
    checks, views, changes = 0, set(), []
    for i, ((row, context), stored, line) in enumerate(zip(
            islice(inputs(extra), limit), json.loads(jobs.read_bytes()),
            counts.read_bytes().splitlines(), strict=True)):
        tag, idx, first, second = json.loads(line)
        if tag != digest or idx != i or row != stored or [first, second] != exact(row):
            raise ValueError(f"Mismatch at {i}")
        seed, key, *_ = context
        if key != "extra":
            views.add(seed)
        if i % 32 == 0 or key == "disagree" or i < 8:
            checks += check_referee(row, context)
        groups["extra" if key == "extra" else "real"].append([first, second])
        if key == "disagree":
            changes.append(dict(seed=seed, counts=[first, second]))
            groups[key].append([first, second])
    return dict(method="mac-cpu-reference" if cpu else "opencl", extra=extra,
                real_views=len(views), referee_checks=checks, sources=sources(),
                file=sha(folder/"worker.py"), jobs=digest, counts=sha(counts),
                stats={k:stats(v) for k,v in groups.items()}, changes=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "reference", "verify"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--extra", type=int, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    op = {"prepare": prepare, "reference": reference, "verify": verify}[args.action]
    print(json.dumps(op(args.folder, args.extra, args.limit), indent=2))
