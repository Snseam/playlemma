"""Estimate complement effects on action value, not just on one-step legal replies."""
import argparse
from random import Random
from time import monotonic, process_time
from run import Race, View, check, deal, digest, Path, np, json
from pp45.engine import DECK, remove, show
from reply import PILOT, queries
from audit import fast

NAMES = ("net", "win", "objective")
SCALE = np.array([1., 1., 10.])


def variances(delta):
    # A fixed action pair; D is score(outsider) minus score(root) on a given hidden hand.
    # X=D(H), Y=D(unseen-H). Cross-pair independence permits ordinary sample variances.
    x, y = np.split(delta, 2)
    iid = (x.var(axis=0, ddof=1) + y.var(axis=0, ddof=1)) / 2
    paired = (x+y).var(axis=0, ddof=1) / 2
    return np.array([iid, paired]) / PILOT


def run_case(row, a, b, race):
    view = View.from_state(deal(row["seed"]))
    ids = [view.actions.index(m) for m in (a, b)]
    unseen = remove(DECK, view.hand)
    rng = Random("pp45/league1/complement/" + show(view.hand))
    hands = [tuple(sorted(rng.sample(unseen, 15))) for _ in range(PILOT)]
    complements = [remove(unseen, h) for h in hands]
    d = fast(race, race.params, view, ids, hands + complements)
    return dict(seed=row["seed"], ids=ids, d=d.tolist())


def analyze(rows):
    if len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("Duplicated query")
    data = []
    for row in rows:
        d = np.asarray(row["d"])
        if d.shape != (2*PILOT, 2) or np.abs(d[:, 1]).max() > 1:
            raise ValueError("Invalid sample shape or winner")
        # The E11 bonus is 1.8 * sign, hence net difference + 3.6 * win difference.
        data.append(variances(np.column_stack([d, 10*d[:, 0]+36*d[:, 1]])/SCALE))
    data = np.array(data)
    n = len(data)
    avg = data.mean(axis=0)
    rng = np.random.default_rng(270117)
    stats = []
    for _ in range(100):
        draws = data[rng.integers(0, n, size=(100, n))].mean(axis=1)
        stats.append(1-draws[:, 1]/draws[:, 0])
    ci = np.quantile(np.concatenate(stats), [.025, .975], axis=0)
    return {name:dict(iid_rmse=float(np.sqrt(avg[0, i])), paired_rmse=float(np.sqrt(avg[1, i])),
                      variance_reduction=float(1-avg[1, i]/avg[0, i]), ci95=ci[:, i].tolist())
            for i, name in enumerate(NAMES)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    t, c = monotonic(), process_time()
    n, start = (32, 966000001) if args.pilot else (4096, 967000001)
    end = t + 280
    check(end)
    path, summary = args.out/"delta.jsonl", args.out/"summary.json"
    if not args.verify:
        args.out.mkdir(exist_ok=False)
        race = Race()
        cases = queries(start, n)
        jobs = json.loads((Path(__file__).parent/"node/jobs.json").read_bytes()) if not args.pilot else None
        with path.open("x") as f:
            for i, (row, a, b) in enumerate(cases):
                check(end)
                if jobs is not None and jobs[i] != row:
                    raise ValueError("Wrong Node pair")
                print(json.dumps(run_case(row, a, b, race), separators=(",", ":")), file=f, flush=True)
                if (i+1) % 1024 == 0:
                    print(i+1, round(monotonic()-t, 2), flush=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != n:
        raise ValueError("Incomplete sample")
    report = dict(count=n, start=start, pairs_per_hand=PILOT, rollouts=n*PILOT*4,
                  sha256=digest(path), stats=analyze(rows))
    if args.verify:
        if report != json.loads(summary.read_text())["report"]:
            raise ValueError("Summary mismatch")
        race = Race()
        for i, (row, a, b) in enumerate(queries(start, n)):
            check(end)
            if (i % 512 == 0 or i == n-1) and run_case(row, a, b, race) != rows[i]:
                raise ValueError("Rollout sample differs")
    else:
        summary.write_text(json.dumps(dict(report=report, elapsed_s=monotonic()-t,
                                           cpu_s=process_time()-c), indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
