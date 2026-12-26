"""V11 stub tests use development seeds only, with fixtures below testarena."""
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from v11 import arena, measure, confirm

ROOT=Path(__file__).resolve().parents[1]
TEST_ROOT=ROOT/"v11_data"/"testarena"


def stub_make(config):
    def choose(v):
        if config.get("bad"):return True
        return len(v.actions)-1 if config.get("last") else 0
    return choose


class ArenaTests(unittest.TestCase):
    def setUp(self):
        TEST_ROOT.mkdir(parents=True,exist_ok=True)

    def test_resume_replay_and_frozen_definition(self):
        with TemporaryDirectory(dir=TEST_ROOT) as d, patch.object(arena,"_factory",side_effect=stub_make), \
                patch.object(arena,"_sources",return_value={"stub":"frozen"}):
            out=Path(d)
            a=arena.run(out,{"model":"stub"},{"model":"stub","last":True},652000101,2)
            original=(out/"games.jsonl").read_bytes()
            line=original.splitlines(keepends=True)[0]
            (out/"games.jsonl").write_bytes(line+b'{"partial"')
            b=arena.play(out,{"model":"stub"},{"model":"stub","last":True},652000101,2)
            self.assertEqual(a,b)
            self.assertEqual(original,(out/"games.jsonl").read_bytes())
            self.assertEqual(a,arena.replay(out))
            self.assertEqual(a["replay"]["games"],4)
            plan=json.loads((out/"plan.json").read_text())
            self.assertEqual(plan["multiprocessing_start_method"],"spawn")
            with self.assertRaises(ValueError):
                arena.run(out,{"model":"different"},{"model":"stub"},652000101,2)
            bad=json.loads(original.splitlines()[0]);bad[0]["score"]+=1
            (out/"games.jsonl").write_text(json.dumps(bad)+"\n"+original.splitlines()[1].decode()+"\n")
            with self.assertRaises(ValueError):arena.replay(out)

    def test_real_spawn_process_pool_with_local_stub_module(self):
        with TemporaryDirectory(dir=TEST_ROOT) as d:
            folder=Path(d)
            script=folder/"spawn_check.py"
            script.write_text(
                "import sys,types,json\n"
                "from pathlib import Path\n"
                "from v11.test_arena import stub_make\n"
                "module=types.ModuleType('v11.policy');module.make=stub_make\n"
                "sys.modules['v11.policy']=module\n"
                "from v11 import arena\n"
                "arena._sources=lambda:{'stub':'frozen'}\n"
                "if __name__=='__main__':\n"
                " r=arena.run(Path(__file__).parent/'games',{'model':'stub'},"
                "{'model':'stub','last':True},652000201,2,workers=2)\n"
                " print(json.dumps({'deals':r['deals'],'games':r['games'],'verified':r['replay']['verified']}))\n")
            env=dict(os.environ,PYTHONPATH=str(ROOT))
            proc=subprocess.run([sys.executable,"-B",str(script)],cwd=ROOT,env=env,
                                capture_output=True,text=True,timeout=60)
            self.assertEqual(proc.returncode,0,proc.stdout+proc.stderr)
            data=json.loads(proc.stdout.splitlines()[-1])
            self.assertEqual(data,dict(deals=2,games=4,verified=True))

    def test_measure_reuses_balanced_corpus_and_safe_warmup(self):
        configs={"V11":{"model":"V11"},"stub":{"model":"stub","last":True}}
        with TemporaryDirectory(dir=TEST_ROOT) as d, patch.object(measure,"_factory",side_effect=stub_make), \
                patch.object(measure,"_sources",return_value={"stub":"frozen"}):
            out=Path(d)
            first=measure.measure(configs,652100001,1,out/"a")
            second=measure.measure(configs,652100001,1,out/"b",corpus_path=out/"a"/"corpus.json")
            self.assertEqual(first["corpus_sha256"],second["corpus_sha256"])
            self.assertEqual(first["summary"]["V11"]["nonforced"]["n"],6)
            self.assertEqual(first["summary"]["V11"]["forced"]["n"],1)
            data=json.loads((out/"a"/"corpus.json").read_text())
            warm=json.loads((out/"a"/"warmup.json").read_text())
            self.assertTrue(all(652000001<=r["seed"]<=652999999
                                for r in data["positions"]+warm["positions"]))
            self.assertFalse({r["seed"] for r in data["positions"]}&{r["seed"] for r in warm["positions"]})
            self.assertEqual(Counter(tuple(r["stratum"]) for r in data["positions"] if not r["forced"]),
                             Counter({k:1 for k in measure.STRATA}))
            with self.assertRaises(ValueError):
                measure.measure(configs,652100001,1,out/"a")

    def test_mean_budget_gate_and_separate_p95_flags(self):
        def clocks(mean,p95):
            return {k:dict(mean_ms=mean,p50_ms=mean,p95_ms=p95,over_limit_rate=0)
                    for k in ("thread_cpu_ms","wall_ms")}
        data=dict(policies={n:dict(model=n,mode="time") for n in ("V11","V9","K8fast")},
                  summary={n:dict(nonforced=clocks(*v)) for n,v in
                           (("V11",(1.,8.)),("V9",(2.,7.)),("K8fast",(1.5,6.)))},rows=[])
        gate=measure.budgets(data)["candidates"]["V11"]
        self.assertTrue(gate["eligible"]);self.assertFalse(gate["p95_eligible"])
        data["summary"]["V11"]["nonforced"]["wall_ms"]["mean_ms"]=3
        self.assertFalse(measure.budgets(data)["candidates"]["V11"]["eligible"])

    def test_registration_persists_without_formal_games_and_time_gate_blocks(self):
        candidate={"model":"V11"}
        refs={k:dict(model="stub",last=True) for k in ("V9","K8","K8fast")}
        with TemporaryDirectory(dir=TEST_ROOT) as d, patch.object(arena,"_factory",side_effect=stub_make), \
                patch.object(arena,"_sources",return_value={"stub":"frozen"}), \
                patch.object(measure,"_factory",side_effect=stub_make), \
                patch.object(measure,"_sources",return_value={"stub":"frozen"}):
            out=Path(d)
            p=confirm.register(out,candidate,refs,timing_seed=652500001,per_stratum=1)
            self.assertEqual(p["batches"],{"A":677001001,"B":678001001})
            self.assertEqual(p["deals_each"],14000)
            self.assertFalse(list(out.glob("*/games.jsonl")))
            self.assertEqual(p,confirm.protocol(out))
            self.assertEqual(p,confirm.register(out,candidate,refs,timing_seed=652500001,per_stratum=1))
            with self.assertRaises(ValueError):
                confirm.register(out,dict(candidate,change=1),refs,timing_seed=652500001,per_stratum=1)
            result=confirm.execute(out,timing_only=True)
            self.assertFalse(result["eligible"])
            with patch.object(arena,"run",side_effect=AssertionError("Formal game must not run")):
                with self.assertRaises(ValueError):
                    confirm.execute(out)
            self.assertFalse(list(out.glob("*/games.jsonl")))
            timing_path=out/"timing"/"timing.json"
            tampered=json.loads(timing_path.read_text())
            tampered["summary"]["V11"]["nonforced"]["wall_ms"]["mean_ms"]+=1
            timing_path.write_text(json.dumps(tampered))
            with self.assertRaises(ValueError):
                confirm.execute(out,timing_only=True)


if __name__=="__main__":
    unittest.main()
