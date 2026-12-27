"""Independent chronological DFS using the unmodified PP45 referee for every turn."""
from functools import lru_cache
from time import monotonic
from features import HERE, digest, read, check, end_at, legal, State, parse, show, remove, deal, View, pilot, public, runner, json, sys, CFG


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def solve(hand,end):
    # No anchoring or last-group flags: actually play each move in chronological order.
    @lru_cache(None)
    def best(h):
        if not h:
            return 0
        if best.cache_info().misses%128==0:
            check(end)
        moves=legal(h,15)
        if any(len(a.cards)==len(h) for a in moves):
            return 1
        upper=len(h)
        for a in sorted(moves,key=lambda x:-len(x.cards)):
            upper=min(upper,1+best(remove(h,a.cards)))
            if upper==2:
                break
        return upper
    return best


def verify(folder,end):
    start=monotonic()
    meta=read(folder/"receipt.json")
    data=read(folder/"jobs.json")
    out=read(folder/"sample.json")
    selected=pilot()
    require(selected==read(folder/"selection.json") and (folder/"turns.cjs").read_bytes()==runner(),"source")
    require(len(data)==len(out)==meta["count"]==148 and meta["repetitions"]==meta["n"]==1,"count")
    for key,name in (("result","sample.json"),("file","turns.cjs"),("digest","jobs.json")):
        require(digest(folder/name)==meta[key],"manifest")
    checks=states=0
    scores=[]
    for i,c in enumerate(selected):
        s=deal(c["seed"])
        v=View.from_state(s)
        jobs=public(v,c["ids"],8,end)
        require(jobs==data[i*8:i*8+8],"simulator")
        other=State((v.hand,parse(jobs[0]["hand"])),0)
        require(public(View.from_state(other),c["ids"],8,end)==jobs,"private information")
        hit=[0,0]
        for j,q in enumerate(jobs):
            check(end)
            h=parse(q["hand"])
            f=solve(h,end)
            s0=State((v.hand,h),0)
            arms=out[8*i+j]
            require(len(arms)==2,"arms")
            for k,m in enumerate(c["ids"]):
                after=s0.play(s0.actions()[m])
                rests=[after.play(a).hands[1] for a in after.actions()]
                require(list(map(show,rests))==q["rests"][k],"reply set")
                values=[f(r) for r in rests]
                require(values==arms[k],(i,j,k,values,arms[k]))
                checks+=len(values)
                hit[k]+=int(len(values)>=2 and max(values)-min(values)>=2)
            states+=f.cache_info().misses
            f.cache_clear()
        scores.append(hit)
        print("verified",i+1,round(monotonic()-start,2),file=sys.stderr,flush=True)
    for q,a in zip(data[128:],out[128:],strict=True):
        h=parse(q["hand"])
        z=solve(h,end)(h)
        require(a==[[z],[z]],("boundary",h,z,a))
    print(json.dumps(dict(legal_rows=256,residuals=checks,dfs_states=states,boundaries=len(data)-128,
                           hidden_replacements=16,hits=scores,score=[max(x)/8 for x in scores],
                           receipt=meta,seconds=monotonic()-start),indent=2))


if __name__=="__main__":
    verify(HERE/(sys.argv[1] if len(sys.argv)>1 else "pilot"),end_at(110))
