"""Small, offline regressions for the fleet's public-view experiments."""
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

LAB = Path(__file__).resolve().parent/"experiments"
sys.path.insert(0, str(LAB))
import history
import forced_pairs
import openings
import pp45_gpu
from pp45.engine import DECK, RANKS, PASS, legal


class ProbabilityChecks(unittest.TestCase):
    def test_partitions(self):
        seen = set()
        worlds = 0
        for mask, lo, hi, _ in pp45_gpu.partitions():
            self.assertTrue(0 <= lo < hi <= 2**15)
            seen.add(mask)
            worlds += hi-lo
        self.assertEqual(len(seen), 2**15)
        self.assertEqual(worlds, openings.SIZE)

    def test_constant_opening(self):
        # No unseen bomb and no legal higher single than a two.
        row = dict(stock=[3]*10+[0]*3, length=1, copies=1, high=12)
        self.assertEqual(openings.exact_cpu(row), [0, 0])
        row["high"] = 0
        self.assertEqual(openings.exact_cpu(row), [openings.SIZE, openings.SIZE])

    def test_history_enumeration(self):
        # Only sixteen physical cards are eligible, so enumerate omitted cards.
        pool = [r for r in RANKS[:5] for _ in range(3)] + [RANKS[5]]
        stock = [3]*5+[1]+[3]*4+[2, 0, 0]
        self.assertTrue(Counter(dict(zip(RANKS, stock))) <= Counter(DECK))
        for length, copies, high in ((5, 1, 4), (2, 2, 3), (1, 3, 3), (1, 1, 5)):
            row = dict(stock=stock, passCopies=1, passHigh=5, length=length,
                       copies=copies, high=high, kind="straight" if length == 5 else "other")
            hits = sum(openings.response(row, pool[:i]+pool[i+1:]) for i in range(16))
            self.assertEqual(history.exact(row), (16, hits))

    def test_joint_events_against_omitted_card(self):
        # The two response tests fail on disjoint omitted-card events.
        stock = [3]*5+[1]+[3]*4+[2, 0, 0]
        row = dict(stock=stock, lead=[1, 1, 5], a=[1, 5, 4], b=[3, 1, 3])
        hands = [v for k, rank in enumerate(RANKS[:6]) for v in [rank]*stock[k]]
        expected = [0, 0, 0, 0]
        for i in range(len(hands)):
            h = hands[:i]+hands[i+1:]
            a = all(rank in h for rank in RANKS[1:6])
            b = h.count(RANKS[4]) == 3
            for j, event in enumerate((True, a, b, a and b)):
                expected[j] += int(event)
        self.assertEqual(forced_pairs.exact(row), [expected[:2], expected[2:]])

    @unittest.skipUnless((forced_pairs.ROUND/"b/ranking.jsonl").exists(), "No round 3 data")
    def test_distinguish_reference_and_gpu_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"job"
            forced_pairs.prepare(path, 0, limit=8)
            meta = forced_pairs.reference(path, 0, limit=8)
            self.assertEqual(meta["method"], "mac-cpu-reference")
            self.assertFalse((path/"counts.jsonl").exists())
            with self.assertRaises(FileNotFoundError):
                forced_pairs.verify(path, 0, limit=8)
            (path/"counts.jsonl").write_text("[]\n")
            with self.assertRaises(ValueError):
                forced_pairs.verify(path, 0, limit=8)

    def test_real_views(self):
        for row, context in history.cases(975500000, 12):
            seed, hand, events, seat, target = context
            state = openings.deal(seed)
            first = events[0][1]
            self.assertEqual(state.play(first).actions(), (PASS,))
            self.assertIn(target, legal(hand, 15))
            self.assertTrue({"seed", "opponent", "expected"}.isdisjoint(row))
            first_query = dict(row, length=1, high=row["passHigh"], copies=row["passCopies"])
            passes = openings.SIZE - openings.exact_cpu(first_query)[0]
            denom, hits = history.exact(row)
            self.assertEqual(denom, passes)
            self.assertTrue(0 <= hits <= denom)
            self.assertTrue(0 <= history.reference(row, context) <= 1)


@unittest.skipUnless(shutil.which("node"), "Optional Node.js runner unavailable")
class NodeChecks(unittest.TestCase):
    def test_physical_indices(self):
        prog = """
const {makeSampler} = require(process.argv[1]);
const stock = [3,3,3,3,3,1,3,3,3,3,2,0,0];
const sampler = makeSampler(stock, stock.map((n,r)=> r<=5?n:0));
const out = {}, hand = new Uint8Array(13);
for(let i=0; i<sampler.size; ++i) {
  sampler.decode(hand,i);
  const key = hand.join('');
  out[key] = (out[key] || 0) + 1;
}
console.log(JSON.stringify(out));
"""
        runs = json.loads(subprocess.check_output(["node", "-e", prog, history.WORKER], timeout=10))
        self.assertEqual(sorted(runs.values()), [1, 3, 3, 3, 3, 3])
        self.assertTrue(all(sum(map(int, hand)) == 15 for hand in runs))

    def test_repeatability_integrity_and_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            samples = []
            for workers in (1, 2):
                folder = Path(tmp)/str(workers)
                meta = history.prepare(folder, 975500000, 8)
                cmd = ["node", history.WORKER, "jobs.json", meta["digest"], str(workers), "8"]
                def run(args):
                    return subprocess.run(args, cwd=folder, capture_output=True, timeout=20)
                if workers == 1:
                    self.assertIn(b"Input checksum", run(cmd[:3]+["wrong"]+cmd[4:]).stderr)
                    (folder/"STOP").touch()
                    self.assertIn(b"Stopped", run(cmd).stderr)
                    (folder/"STOP").unlink()
                    self.assertFalse((folder/"sample.json").exists())
                p = run(cmd)
                self.assertEqual(p.returncode, 0, p.stderr)
                result = history.verify(folder, 975500000, 8, 8, stride=1)
                samples.append(result["result"])
                with self.assertRaisesRegex(ValueError, "View mismatch"):
                    history.verify(folder, 975510000, 8, 8)
                (folder/"sample.json").write_bytes(b"[]")
                with self.assertRaisesRegex(ValueError, "Receipt mismatch"):
                    history.verify(folder, 975500000, 8, 8)
            self.assertEqual(samples[0], samples[1])


if __name__ == "__main__":
    unittest.main()
