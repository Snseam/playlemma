"""Compute selection-query error variances independently of the Node draws."""
import argparse
from collections import Counter
from math import sqrt
from statistics import fmean
from time import monotonic
from run import digest, check, json, Path
from reply import queries, moments, referee, PILOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--start", type=int, default=967000001)
    parser.add_argument("--count", type=int, default=4096)
    args = parser.parse_args()
    t = monotonic()
    path = args.folder / "jobs.json"
    rows = json.loads(path.read_text())
    if len(rows) != args.count:
        raise ValueError("Wrong query count")
    iid, paired, direction = [], [], Counter()
    checks = 0
    for index, (row, (source, a, b)) in enumerate(zip(rows, queries(args.start, args.count), strict=True)):
        if index % 32 == 0:
            check(t+180)
        if row != source:
            raise ValueError("Wrong candidates")
        if index < 8 or index % 32 == 0:
            referee(row, (a, b))
            checks += 32
        _, u, v = moments(row)
        iid.append(u)
        paired.append(v)
        direction["better" if v < u-1e-16 else "worse" if v > u+1e-16 else "tie"] += 1
    print(json.dumps(dict(start=args.start, last=rows[-1]["seed"], count=args.count,
          jobs=digest(path), worlds=PILOT, legal_checks=checks, paired_variance=direction,
          iid_rmse=sqrt(fmean(iid)), paired_rmse=sqrt(fmean(paired)),
          relative_variance_reduction=1-sum(paired)/sum(iid), seconds=monotonic()-t), indent=2))


if __name__ == "__main__":
    main()
