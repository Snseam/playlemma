"""Independent recursive physical-count oracle, not a rerun of the Node worker."""
from functools import lru_cache
from itertools import islice
from math import comb
from time import monotonic
from prepare import HERE, check, end_at, jobs, worker, digest, json, read
import sys


def exact(row):
    stock,a,own=row["stock"],row["lead"],row["own"]
    def mass(b):
        # Classify hands by legal non-bomb reply, bomb and overcall availability.
        specs=[a]+([b] if b else [])
        floor=a[2] if a[0]==0 else -1
        @lru_cache(None)
        def rec(r,left,runs,bomb,low):
            if left<0 or left>sum(stock[r:]):
                return (0,0)
            if r==13:
                return (int(not bomb),int(bomb and not low))
            total=[0,0]
            for k in range(min(left,stock[r])+1):
                t=tuple(min(length,run+1) if c and k>=c and (r<12 or length==1) else 0
                         for (c,length,h),run in zip(specs,runs))
                if any(r>h and (u>=length if c else k==4 and j==1)
                       for j,((c,length,h),u) in enumerate(zip(specs,t))):
                    continue
                usable=k==4 and r>floor
                pair=rec(r+1,left-k,t,bomb or usable,low or (usable and r<=own))
                for i,x in enumerate(pair):
                    total[i]+=comb(stock[r],k)*x
            return tuple(total)
        return rec(0,15,(0,)*len(specs),False,False)
    return [*mass(None),max((mass(b)[0] for b in row["routes"]),default=0)]


def verify(folder,n):
    start=monotonic()
    end=end_at(80)
    p=folder/"jobs.json"
    rows=read(p)
    got=read(folder/"sample.json")
    receipt=read(folder/"receipt.json")
    if n!=32 or len(rows)!=n or rows!=list(islice(jobs(end),n)) or (folder/"risk.cjs").read_bytes()!=worker():
        raise ValueError("unrecognized public inputs or worker")
    for name,path in (("digest",p),("result",folder/"sample.json"),("file",folder/"risk.cjs")):
        if digest(path)!=receipt[name]:
            raise ValueError(name)
    if receipt["count"]!=n or receipt["repetitions"]!=1 or receipt["n"]!=1:
        raise ValueError("partial")
    for i,(row,z) in enumerate(zip(rows,got,strict=True)):
        check(end)
        if (not isinstance(z,list) or len(z)!=3 or any(type(x)!=int or x<0 for x in z)
                or z!=exact(row) or z[0]+z[1]>comb(30,15) or not 0<=z[2]<=z[0]):
            raise ValueError(("physical allocation mismatch",i))
    print(json.dumps(dict(receipt=receipt,oracle_seconds=monotonic()-start,physical_total=comb(30,15),
                         affected_pairs=[sum(a[j]!=b[j] for a,b in zip(got[::2],got[1::2])) for j in (1,2)])))


if __name__=="__main__":
    verify(HERE/sys.argv[1],int(sys.argv[2]))
