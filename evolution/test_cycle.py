"""Integrator checks for the PP45 scheduler, authorization and evidence chain."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import cycle, history, league, policies, replicate, runtime, status, store, train, verify


class LoopTests(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.home = Path(d.name)
        fake = patch.object(history, "_inventory", return_value=([42], {"test":1}, ["test"]))
        fake.start()
        self.addCleanup(fake.stop)
        history.prepare(self.home)

    def test_random_collision_retries_but_explicit_reuse_is_rejected(self):
        with patch.object(store.secrets, "randbits", side_effect=[42, 70, 70, 71]):
            self.assertEqual(cycle.fresh(self.home, "t", 1), [70])
            self.assertEqual(cycle.fresh(self.home, "new", 1), [71])
        with self.assertRaises(ValueError):
            store.reserve(self.home, "arena:x", 1, [70])
        with self.assertRaisesRegex(ValueError, "allocation mismatch"):
            cycle.fresh(self.home, "t", 2)
        self.assertEqual(cycle.fresh(self.home, "t", 1), [70])

    def test_exclusive_stop_and_resume(self):
        with store.coordinator(self.home), self.assertRaises(RuntimeError):
            cycle.run(self.home)
        (self.home/"STOP").touch()
        with self.assertRaises(InterruptedError):
            cycle.run(self.home)
        self.assertFalse(cycle.rounds(self.home))
        (self.home/"STOP").unlink()
        jobs = [(0, seed) for seed in range(5)]
        target = self.home/"train"
        seen = []
        def once(x):
            seen.append(x[1])
            if x[1] == 1:
                (self.home/"STOP").touch()
            return x[1]
        with ThreadPoolExecutor(1) as pool:
            args = pool, self.home, target, jobs, once, monotonic()+10, 2
            with self.assertRaises(InterruptedError):
                league.blocks(*args)
            (self.home/"STOP").unlink()
            self.assertEqual(league.blocks(*args), list(range(5)))
            self.assertEqual(seen, list(range(5)))
            store.save(target/"0000000.json", dict(input="forged", data=[], digest="wrong"))
            with self.assertRaises(ValueError):
                league.blocks(*args)

    def test_permissions_and_overlap(self):
        row = dict(id="m", seed=20, training=False, research=True, moves=[0])
        self.assertEqual(cycle._inputs(self.home, [], [row]), [])
        with self.assertRaises(ValueError):
            train.examples([], [row])
        row["training"] = True
        with self.assertRaises(ValueError):
            cycle._inputs(self.home, [], [row])
        store.reserve(self.home, "arena:123", 1, [20])
        self.assertEqual(cycle._inputs(self.home, [], [row]), [row])
        self.assertFalse(cycle._inputs(self.home, [{"external":["m"]}], [row]))

    def test_artifact_and_cycle_mutation(self):
        key = policies.register(self.home, policies.BASE)
        path = self.home/"models"/(key+".json")
        data = store.read(path)
        data["spec"]["guard"] = .3
        store.save(path, data)
        with self.assertRaises(ValueError):
            policies.player(self.home, key)
        with self.assertRaises(ValueError):
            policies.register(self.home, dict(policies.BASE, shell="x"))
        first = train.propose(None, None, policies.BASE)
        previous = dict(recipe=first, selected=dict(weighted={"delta_win":{"mean":-.1},
                                                            "delta_net":{"mean":.1}}))
        new = train.propose(previous, None, policies.BASE)
        self.assertEqual(new["decision"], "recover")
        self.assertNotEqual(first["pilot"], new["pilot"])
        self.assertGreater(new["guard"], 0)

    def test_bootstrap_resamples_training_groups(self):
        # Conditional on each training group all deals are identical.
        x = np.array([[[0., d]]*16 for d in (-1., 1.)])
        stats = replicate.interval(x, draws=500)
        self.assertEqual(stats["delta_net"]["ci95"], [-1., 1.])
        self.assertEqual(stats["delta_win"]["ci95"], [0., 0.])

    def test_real_iterations_resume_and_verify(self):
        # Both rounds now include paired phase training. Allow slower CPU-only hosts
        # enough wall time without relaxing the policy deadlines or promotion limits.
        opts = dict(jobs=2, seconds=1800, counts=dict(train=96, dev=4, batch=3, timing=2))
        draws = iter(range(781100000100, 781100001000))
        with patch.object(store.secrets, "randbits", side_effect=lambda _:next(draws)):
            # Simulate a crash immediately after freezing and debiting the attempt.
            with patch.object(cycle, "_time", side_effect=InterruptedError), self.assertRaises(InterruptedError):
                cycle.run(self.home, reason="scheduled", **opts)
            folder = cycle.rounds(self.home)[0]
            freeze = store.read(folder/"freeze.json")
            self.assertFalse((folder/"A").exists())
            self.assertEqual(status.public(self.home), dict(rounds=[], pending=1))
            r1, r2 = cycle.run(self.home, n=2, **opts)
        self.assertEqual(r1["freeze"], store.digest(freeze))
        self.assertEqual(r1["trigger"], "scheduled")
        self.assertEqual(r2["parent"], r1["selected"]["key"])
        self.assertEqual([r["verdict"]["attempt"] for r in (r1,r2)], [1,2])
        self.assertEqual(cycle.run(self.home, reason="scheduled", interval=7200, **opts), [])
        self.assertEqual(runtime.status(self.home)["champion"], "deep")
        self.assertEqual(len(verify.verify(self.home, refit=True, rerun=1)), 2)
        public = store.encoded(status.public(self.home))
        for k in (b'"seed"', b'"steps"', b'"external"', b'"moves"', b'"opponent"'):
            self.assertNotIn(k, public)
        with self.assertRaisesRegex(ValueError, "did not pass"):
            verify.release(self.home, cycle.rounds(self.home)[-1])
        clock = store.read(folder/"clock.json")
        clock["samples"]["deep"][0][1] += 3
        store.save(folder/"clock.json", clock)
        with self.assertRaisesRegex(ValueError, "clock stats"):
            verify.check(self.home, folder)
