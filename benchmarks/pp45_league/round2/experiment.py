"""Bounded local arms. Reuse the first round's paired referee and deal bootstrap."""
import argparse
import json
import resource
from time import monotonic, process_time
from preflight import HERE, WINDOWS, PP, read, signature, end_at, sha256
from run import play, check, summarize, digest, Specialist, deep, deal, View, np, OPEN, ROOT
from research.pp45_league.paired import Paired

SOURCES = [HERE/"experiment.py", HERE/"preflight.py", HERE.parent/"run.py",
           ROOT/"research/pp45_league/opening.py", ROOT/"research/pp45_league/paired.py",
           PP/"v14/packed.py", PP/"v12_data/paired-k48/protocol.json", PP/"v13_data/protocol.json"]


def locked(name):
    plan = read(HERE/"preflight.json")
    start, n = WINDOWS[name]
    records = [(s, deal(s).turn, deal(s).hands) for s in range(start, start+n)]
    fingerprint = sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()
    if (plan["deal_hashes"][name] != fingerprint or plan["seed_overlap"]
            or plan["unordered_hand_pair_overlap"] or plan["windows"][name] != [start, n]):
        raise ValueError("Preflight mismatch")
    return start, n


def rename(row, old, new):
    # The first round's runner calls the challenger slot 'race'.
    for pair in row["games"].values():
        pair[new] = pair.pop(old)
    return row


def summary(rows, start, n):
    info = summarize([rename(r, "paired", "race") for r in rows], start, n)
    for row in rows:
        rename(row, "race", "paired")
    if info.pop("expanded") or info.pop("outside_six"):
        raise ValueError("Candidate set widened")
    for value in info["results"].values():
        value["paired"] = value.pop("race")
    info["searches"] = sum(r["base_rollouts"] > 0 for r in rows)
    info["substitutions"] = sum(r["base"] != r["opening"]["action"] for r in rows)
    if info["substitutions"] != info["changed"]:
        raise AssertionError("Count mismatch")
    for r in rows:
        m = r["opening"]
        if r["base"] not in m["ids"] or m["action"] not in m["ids"] or len(m["ids"]) > 6:
            raise ValueError("Changed shortlist")
        if m["rollouts"] != (len(m["ids"])*576 if len(m["ids"]) > 1 else 0):
            raise ValueError("Changed budget")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", choices=("pilot", "a", "b"))
    parser.add_argument("--out", type=type(HERE))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    end = end_at(520)
    t, cpu = monotonic(), process_time()
    start, n = locked(args.window)
    folder = args.out or HERE/args.window
    path = folder/"games.jsonl"
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in SOURCES}
    if args.window != "pilot" and hashes != read(HERE/"pilot/summary.json")["sources"]:
        raise ValueError("Code changed after pilot")
    if not args.verify:
        folder.mkdir(parents=True, exist_ok=False)
        actor, specialist = Paired(), Specialist()
        with path.open("x") as f:
            for j in range(n):
                check(end)
                row = rename(play(start+j, actor, specialist, end), "race", "paired")
                print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
                if (j+1) % 256 == 0:
                    print(args.window, j+1, round(monotonic()-t, 2), flush=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    info = summary(rows, start, n)
    info["sha256"] = digest(path)
    out = folder/"summary.json"
    if args.verify:
        saved = read(out)
        if saved["report"] != info or saved["sources"] != hashes:
            raise ValueError("Changed games, results or software")
    else:
        payload = dict(report=info, wall_s=monotonic()-t, cpu_s=process_time()-cpu,
                       peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       open_spec=OPEN, sources=hashes)
        out.write_text(json.dumps(payload, indent=2)+"\n")
    print(args.window, n, info["changed"], "changed", round(monotonic()-t, 2), flush=True)


if __name__ == "__main__":
    main()
