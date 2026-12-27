"""Check duplicate-view sensitivity, stratifying only by public reply covariance."""
from time import monotonic
from run import Path, check, json, digest
from reply import moments
from variance import analyze

ROOT = Path(__file__).resolve().parent


def main():
    t = monotonic()
    end = t + 180
    check(end)
    path = ROOT/"var-dev/delta.jsonl"
    jobs = ROOT/"node/jobs.json"
    if digest(path) != json.loads((path.parent/"summary.json").read_text())["report"]["sha256"]:
        raise ValueError("Wrong rollout rows")
    if digest(jobs) != json.loads((ROOT/"node/receipt.json").read_text())["digest"]:
        raise ValueError("Wrong jobs")
    unique = {}
    for job, line in zip(json.loads(jobs.read_text()), path.read_text().splitlines(), strict=True):
        r = json.loads(line)
        if job["seed"] != r["seed"]:
            raise ValueError("Wrong auxiliary queries")
        key = tuple(job["stock"])
        old, first = unique.setdefault(key, (job, r))
        if (old["a"], old["b"], first["ids"], first["d"]) != (job["a"], job["b"], r["ids"], r["d"]):
            raise ValueError("Repeated hand did not give the same deterministic result")
    better, other = [], []
    for job, row in unique.values():
        check(end)
        _, iid, paired = moments(job)
        (better if paired < iid - 1e-16 else other).append(row)
    result = {}
    for k, group in (("unique", better+other), ("reply_improves", better), ("other", other)):
        check(end)
        result[k] = dict(views=len(group), stats=analyze(group))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
