"""Fixed public-position, single-thread complete-call latency measurements."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import sys
import time

from pp45.arena import save
from pp45.engine import deal
from pp45.player import View
from compute import timing
from .arena import _canonical, _factory, _sources

STRATA=timing.STRATA


def corpus(seed,per_stratum,forced=None):
    if type(seed) is not int or type(per_stratum) is not int or per_stratum<1:
        raise ValueError("Integer seed and positive per_stratum required")
    forced=per_stratum if forced is None else forced
    if type(forced) is not int or forced<0:
        raise ValueError("forced must be nonnegative")
    rows=[];counts=Counter()
    for offset in range(50000):
        key=seed+offset
        s=deal(key);rng=Random(key+73111);choices=[]
        while s.winner is None:
            v=View.from_state(s);k=timing.stratum(v)
            if len(v.actions)>1 and counts[k]<per_stratum:
                choices.append((len(s.history),k,v))
            s=s.play(rng.choice(v.actions))
        if choices:
            least=min(counts[k] for _,k,_ in choices)
            ply,k,v=rng.choice([r for r in choices if counts[r[1]]==least])
            rows.append(dict(seed=key,ply=ply,stratum=list(k),forced=False,view=timing.encode(v)))
            counts[k]+=1
        if all(counts[k]==per_stratum for k in STRATA):
            break
    else:
        raise RuntimeError("Cannot fill timing strata")
    added=0
    for offset in range(50000):
        if added==forced:
            break
        key=seed+100000+offset
        s=deal(key);rng=Random(key+73111);choices=[]
        while s.winner is None:
            v=View.from_state(s)
            if len(v.actions)==1:
                choices.append((len(s.history),v))
            s=s.play(rng.choice(v.actions))
        if choices:
            ply,v=rng.choice(choices)
            rows.append(dict(seed=key,ply=ply,stratum=list(timing.stratum(v)),
                             forced=True,view=timing.encode(v)))
            added+=1
    if added!=forced:
        raise RuntimeError("Cannot collect forced supplements")
    return dict(seed=seed,per_stratum=per_stratum,forced_supplement=forced,
                engine_sha256=timing.digest(timing.ROOT/"pp45/engine.py"),
                generator_sha256=timing.digest(__file__),positions=rows)


def validate(data):
    if data["engine_sha256"]!=timing.digest(timing.ROOT/"pp45/engine.py"):
        raise ValueError("Timing referee changed")
    seen=set();counts=Counter();forced=0
    for r in data["positions"]:
        if r["seed"] in seen:
            raise ValueError("Repeated timing deal")
        seen.add(r["seed"])
        v=timing.decode(r["view"]);s=deal(r["seed"])
        for p,m in v.history:
            if p!=s.turn:
                raise ValueError("Timing history turn differs")
            s=s.play(m)
        if (View.from_state(s)!=v or len(v.history)!=r["ply"] or
                r["stratum"]!=list(timing.stratum(v)) or type(r["forced"]) is not bool
                or r["forced"]!=(len(v.actions)==1)):
            raise ValueError("Timing view differs")
        if r["forced"]:forced+=1
        else:counts[tuple(r["stratum"])]+=1
    if counts!=Counter({k:data["per_stratum"] for k in STRATA}) or forced!=data["forced_supplement"]:
        raise ValueError("Timing quotas differ")
    return data


def clear_caches(fn=None):
    timing.clear_shared_caches()
    module=sys.modules.get("gpu.sample_fast")
    sample=getattr(module,"sample_hands",None) if module else None
    if hasattr(sample,"cache_clear"):
        sample.cache_clear()
    clean=getattr(fn,"clear_caches",None)
    if callable(clean):
        clean()


def assert_private_caches(loaded,anchor=None):
    handles={} if anchor is None else {anchor.lib._handle:"V9"}
    for name,fn in loaded.items():
        for cell in getattr(fn,"__closure__",None) or ():
            obj=cell.cell_contents
            if type(obj).__name__!="Continuation":continue
            h=obj.lib._handle
            if h in handles:raise RuntimeError(f"Shared native memo table: {name} and {handles[h]}")
            handles[h]=name
    return list(handles.values())


def _call(fn,v):
    clear_caches(fn)
    wall=time.perf_counter_ns();cpu=time.thread_time_ns();process=time.process_time_ns()
    action=fn(v)
    process=(time.process_time_ns()-process)/1e6
    cpu=(time.thread_time_ns()-cpu)/1e6
    wall=(time.perf_counter_ns()-wall)/1e6
    if type(action) is not int or not 0<=action<len(v.actions):
        raise ValueError("Timed policy returned an illegal action")
    return dict(action=action,wall_ms=wall,thread_cpu_ms=cpu,process_cpu_ms=process)


def _summary(rows,name,limit):
    if not rows:
        return dict(n=0,wall_ms=None,thread_cpu_ms=None,process_cpu_ms=None)
    return dict(n=len(rows),**{k:timing.metric([r["results"][name][k] for r in rows],limit)
                               for k in ("wall_ms","thread_cpu_ms","process_cpu_ms")})


def measure(policies,seed,per_stratum,out,*,corpus_path=None,timeout_ms=20.,order_seed=781003):
    """Measure config policies on one frozen corpus, with optional corpus reuse.

    For remeasurement, pass another run's corpus.json as corpus_path and use a
    new output directory. Overruns are reported after completion, without abort,
    fallback or dropped observations. Forced moves are supplementary.
    """
    if not isinstance(policies,dict) or not policies or timeout_ms<=0:
        raise ValueError("Nonempty policy configs and positive timeout required")
    if any(not isinstance(k,str) or not k for k in policies):
        raise ValueError("Policy labels must be nonempty strings")
    cfg=_canonical(policies);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/"timing.json").exists():
        raise ValueError("Timing result exists, use a new output directory")
    for name in timing.THREAD_ENV:
        os.environ[name]="1"
    cp=out/"corpus.json"
    if corpus_path is not None:
        data=validate(json.loads(Path(corpus_path).read_text()))
    elif cp.exists():
        data=validate(json.loads(cp.read_text()))
    else:
        data=corpus(seed,per_stratum)
    validate(data)
    if (data["seed"],data["per_stratum"])!=(seed,per_stratum):
        raise ValueError("Frozen corpus request differs")
    if cp.exists() and json.loads(cp.read_text())!=data:
        raise ValueError("Frozen corpus differs")
    save(cp,data)
    wp=out/"warmup.json"
    warm=validate(json.loads(wp.read_text())) if wp.exists() else corpus(seed+1000000,1,forced=1)
    if not wp.exists():save(wp,warm)
    if {r["seed"] for r in warm["positions"]}&{r["seed"] for r in data["positions"]}:
        raise ValueError("Warmup and measurement overlap")
    # On Darwin dyld can alias the first temporary image of quick.so to V9
    # by its Mach-O install name. Always load V9 from its real path first.
    anchor=None
    if any(c.get("model")=="V9" for c in cfg.values()):
        from compact.quick import fast
        anchor=fast()
    loaded={name:_factory(config) for name,config in cfg.items()}
    assert_private_caches(loaded,anchor)
    plan=dict(policies=cfg,seed=seed,per_stratum=per_stratum,timeout_ms=timeout_ms,
              order_seed=order_seed,source_sha256=_sources(),
              corpus_sha256=timing.digest(cp),warmup_sha256=timing.digest(wp),
              timer_sha256=timing.digest(__file__),
              thread_environment={k:os.environ[k] for k in timing.THREAD_ENV})
    pp=out/"plan.json"
    if pp.exists() and json.loads(pp.read_text())!=plan:
        raise ValueError("Frozen timing plan changed")
    save(pp,plan)
    for r in warm["positions"]:
        v=timing.decode(r["view"])
        for fn in loaded.values():_call(fn,v)
    rng=Random(order_seed);names=list(loaded);rng.shuffle(names)
    indices=list(range(len(data["positions"])));rng.shuffle(indices);rows=[]
    for serial,index in enumerate(indices):
        r=data["positions"][index];v=timing.decode(r["view"])
        offset=serial%len(names);order=names[offset:]+names[:offset]
        results={name:_call(loaded[name],v) for name in order}
        rows.append(dict(index=index,seed=r["seed"],ply=r["ply"],stratum=r["stratum"],
                         forced=r["forced"],legal_actions=len(v.actions),order=order,results=results))
    if _sources()!=plan["source_sha256"]:
        raise ValueError("Policy source changed during measurement")
    summary={}
    for name in cfg:
        regular=[r for r in rows if not r["forced"]]
        forced=[r for r in rows if r["forced"]]
        summary[name]=dict(overall=_summary(rows,name,timeout_ms),
                           nonforced=_summary(regular,name,timeout_ms),
                           forced=_summary(forced,name,timeout_ms),
                           strata={"/".join(k):_summary([r for r in regular if r["stratum"]==list(k)],name,timeout_ms)
                                   for k in STRATA})
    report=dict(policies=cfg,seed=seed,per_stratum=per_stratum,timeout_ms=timeout_ms,
                measured_positions=len(rows),warmup_positions=len(warm["positions"]),
                summary=summary,rows=rows,environment=timing.environment(),
                plan_sha256=timing.digest(pp),corpus_sha256=timing.digest(cp),
                cache_policy="Clear shared Python caches, gpu.sample_fast.sample_hands and optional policy.clear_caches before every call; native caches otherwise persist.",
                overrun_definition="Completed call exceeds threshold; no abort or fallback.",
                referee_view_construction_timed=False,model_loading_timed=False,cache_clearing_timed=False)
    save(out/"timing.json",report)
    return report
