"""Post-selection check: fast vs actual deep continuations on identical held-out worlds."""
from rank import HERE, check, end_at, read, digest, json, deal, np, paired_stat
from pp45.player import View
from research.pp45_league.paired import Paired
from audit import fast, continuation, worlds
from time import monotonic, process_time


def main():
    t, c = monotonic(), process_time()
    end = end_at(115)
    actor = Paired()
    rows = []
    for k in ("a","b"):
        folder = HERE.parent/"round2"/k
        path = folder/"games.jsonl"
        if digest(path) != read(folder/"summary.json")["report"]["sha256"]:
            raise ValueError("Changed prior trajectories")
        for line in path.read_text().splitlines():
            check(end)
            r = json.loads(line)
            ids = [r["base"], r["opening"]["action"]]
            if ids[0] == ids[1]:
                continue
            s = deal(r["seed"])
            v = View.from_state(s)
            # All choices locked before the evaluator examines the true hidden hand.
            truth = []
            for i, arm in zip(ids, ("control","paired"), strict=True):
                g = r["games"]["deep"][arm][s.turn]
                replay = continuation(s, i, end, steps=g["steps"])
                if replay["net"] != g["score"] or replay["win"] != (g["winner"] == s.turn):
                    raise ValueError("Prior game does not replay")
                truth.append([g["score"], replay["win"]])
            outcomes = fast(actor, actor.params, v, ids, [s.hands[1-s.turn]] + worlds(v,1024,"round3"))
            rows.append(dict(seed=r["seed"], ids=ids, deep=np.subtract(truth[1],truth[0]).tolist(),
                             matched=outcomes[0].tolist(), random=outcomes[1:].mean(axis=0).tolist()))
    if len(rows) != 212:
        raise ValueError("Wrong disagreement count")
    path = HERE/"bias.jsonl"
    with path.open("x") as f:
        for r in rows:
            print(json.dumps(r,separators=(",",":")),file=f)
    stats = {}
    for j, metric in enumerate(("net","win")):
        data = {k:np.array([r[k][j] for r in rows]) for k in ("deep","matched","random")}
        data["matched_minus_deep"] = data["matched"]-data["deep"]
        data["random_minus_deep"] = data["random"]-data["deep"]
        stats[metric] = {k:paired_stat(v) for k,v in data.items()}
    print(json.dumps(dict(n=len(rows), old_games_replayed=2*len(rows), rollouts=len(rows)*2*1025,
                 metrics=stats, sha=digest(path), seconds=monotonic()-t, cpu=process_time()-c),indent=2))


if __name__ == "__main__":
    main()
