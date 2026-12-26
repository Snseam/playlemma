"""Register one fixed V11 candidate before two independent confirmation batches."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from pp45.arena import save
from v10 import measure as timer
from . import arena
from . import measure as clocks

BATCHES={"A":677001001,"B":678001001}
DEALS=14000
OPPONENTS=("V9","K8")


def _digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def register(out,candidate,reference_configs=None,*,corpus_path=None,timing_seed=652600001,
             per_stratum=250,choice="Supplied candidate selected using development data only"):
    """Freeze configs, source hashes and a shared corpus without formal games."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    refs=clocks.references() if reference_configs is None else arena._canonical(reference_configs)
    if set(refs)!={"V9","K8","K8fast"} or candidate.get("model")!="V11":
        raise ValueError("Expected V11 candidate and V9/K8/K8fast references")
    arena._init(candidate,refs["V9"])
    for name in ("K8","K8fast"):arena._factory(refs[name])
    cp=out/"timing-corpus.json"
    if corpus_path is not None:
        data=clocks.validate(json.loads(Path(corpus_path).read_text()))
    elif cp.exists():data=clocks.validate(json.loads(cp.read_text()))
    else:data=clocks.corpus(timing_seed,per_stratum)
    if (data["seed"],data["per_stratum"])!=(timing_seed,per_stratum):
        raise ValueError("Retained corpus parameters differ")
    if cp.exists() and json.loads(cp.read_text())!=data:
        raise ValueError("Frozen retained corpus differs")
    if not cp.exists():save(cp,data)
    plan=dict(candidate=arena._canonical(candidate),references=refs,choice=choice,
              batches=BATCHES,deals_each=DEALS,opponents=list(OPPONENTS),
              timing_seed=timing_seed,per_stratum=per_stratum,
              timing_corpus_sha256=_digest(cp),source_sha256=arena._sources(),
              program_sha256=_digest(__file__),
              win_rule="Each opponent, each batch separately requires paired 95% win CI lower > .50 and net CI lower > 0.",
              time_rule="Nonforced mean thread CPU and wall <= simultaneous V9 and K8fast; p50,p95 and completed-call rates above 20ms also reported.",
              timing_scope="Complete choose(View), including sampling, posterior, features, inference and search; loading and referee construction excluded.",
              budget_gate_before_games=True,library_threads=1,multiprocessing_start_method="spawn")
    path=out/"protocol.json"
    if path.exists():
        if json.loads(path.read_text())!=plan:
            raise ValueError("Protocol already registered differently; use a new campaign")
    else:
        if any(out.glob("*/games.jsonl")):
            raise ValueError("Cannot register after formal journals exist")
        save(path,plan)
    return plan


def protocol(out):
    out=Path(out);p=json.loads((out/"protocol.json").read_text())
    if (p["source_sha256"]!=arena._sources() or p["program_sha256"]!=_digest(__file__)
            or p["timing_corpus_sha256"]!=_digest(out/"timing-corpus.json")
            or p["batches"]!=BATCHES or p["deals_each"]!=DEALS or p["opponents"]!=list(OPPONENTS)):
        raise ValueError("Registered protocol, inference source or corpus changed")
    clocks.validate(json.loads((out/"timing-corpus.json").read_text()))
    return p


def _verify_timing(out,plan):
    folder=Path(out)/"timing"
    report=json.loads((folder/"timing.json").read_text())
    tplan=json.loads((folder/"plan.json").read_text())
    configs=dict(V11=plan["candidate"],**plan["references"])
    if (report["policies"]!=configs or tplan["policies"]!=configs
            or tplan["source_sha256"]!=plan["source_sha256"]
            or report["corpus_sha256"]!=plan["timing_corpus_sha256"]
            or report["plan_sha256"]!=_digest(folder/"plan.json")
            or _digest(folder/"corpus.json")!=plan["timing_corpus_sha256"]):
        raise ValueError("Timing record differs from registration")
    data=clocks.validate(json.loads((folder/"corpus.json").read_text()))
    seen=set()
    for r in report["rows"]:
        i=r["index"]
        if type(i) is not int or not 0<=i<len(data["positions"]) or i in seen:
            raise ValueError("Invalid or duplicate timed observation")
        seen.add(i);item=data["positions"][i]
        if any(r[k]!=item[k] for k in ("seed","ply","stratum","forced")):
            raise ValueError("Timing observation differs from corpus")
        if set(r["results"])!=set(configs) or sorted(r["order"])!=sorted(configs):
            raise ValueError("Timed policies missing or repeated")
        for value in r["results"].values():
            if type(value["action"]) is not int or not 0<=value["action"]<len(item["view"]["actions"]):
                raise ValueError("Invalid timed action")
            if any(type(value[k]) not in (int,float) or not isfinite(value[k]) or value[k]<0
                   for k in ("wall_ms","thread_cpu_ms","process_cpu_ms")):
                raise ValueError("Invalid timing clock")
    if len(seen)!=len(data["positions"]):raise ValueError("Missing timing observations")
    for name in configs:
        rows=report["rows"];regular=[r for r in rows if not r["forced"]]
        forced=[r for r in rows if r["forced"]]
        expected=dict(overall=timer._summary(rows,name,report["timeout_ms"]),
                      nonforced=timer._summary(regular,name,report["timeout_ms"]),
                      forced=timer._summary(forced,name,report["timeout_ms"]),
                      strata={"/".join(k):timer._summary(
                          [r for r in regular if r["stratum"]==list(k)],name,report["timeout_ms"])
                          for k in clocks.STRATA})
        if report["summary"][name]!=expected:raise ValueError("Timing summary differs")
    if report["budget"]!=clocks.budgets(report):raise ValueError("Timing gate flags differ")
    return report


def execute(out,workers=1,*,timing_only=False):
    """Run registered timing and, only after the time gate passes, formal matches."""
    out=Path(out);p=protocol(out);td=out/"timing"
    if not (td/"timing.json").exists():
        clocks.measure(dict(V11=p["candidate"],**p["references"]),p["timing_seed"],
                       p["per_stratum"],td,corpus_path=out/"timing-corpus.json")
    timing=_verify_timing(out,p);budget=timing["budget"]
    save(out/"budget.json",budget)
    eligible=budget["candidates"]["V11"]["eligible"]
    if timing_only:return dict(timing_sha256=_digest(td/"timing.json"),budget=budget,eligible=eligible)
    if not eligible:
        raise ValueError("Registered mean CPU/wall gate failed; no formal games started")
    matches={}
    for opponent in OPPONENTS:
        for label,start in BATCHES.items():
            folder=out/(opponent+"-"+label)
            if (folder/"summary.json").exists():
                result=arena.replay(folder)
                if result!=json.loads((folder/"summary.json").read_text()):
                    raise ValueError("Saved contest summary differs from replay")
            else:result=arena.run(folder,p["candidate"],p["references"][opponent],start,DEALS,workers)
            matches[opponent+"-"+label]=result
    result=dict(protocol_sha256=_digest(out/"protocol.json"),timing_sha256=_digest(td/"timing.json"),
                budget=budget,matches=matches,passed=all(r["passed"] for r in matches.values()))
    save(out/"confirmation.json",result)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest="operation",required=True)
    reg=sub.add_parser("register");reg.add_argument("out",type=Path)
    reg.add_argument("--candidate",required=True,help="JSON V11 policy config")
    reg.add_argument("--references",help="JSON configs labeled V9,K8,K8fast")
    reg.add_argument("--corpus-path",type=Path)
    reg.add_argument("--timing-seed",type=int,default=652600001)
    reg.add_argument("--per-stratum",type=int,default=250)
    reg.add_argument("--choice",default="Supplied candidate selected using development data only")
    run=sub.add_parser("run");run.add_argument("out",type=Path)
    run.add_argument("--workers",type=int,default=1);run.add_argument("--timing-only",action="store_true")
    inspect=sub.add_parser("inspect");inspect.add_argument("out",type=Path)
    a=ap.parse_args()
    if a.operation=="register":
        result=register(a.out,json.loads(a.candidate),None if a.references is None else json.loads(a.references),
                        corpus_path=a.corpus_path,timing_seed=a.timing_seed,
                        per_stratum=a.per_stratum,choice=a.choice)
    elif a.operation=="run":result=execute(a.out,a.workers,timing_only=a.timing_only)
    else:result=protocol(a.out)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


if __name__=="__main__":main()
