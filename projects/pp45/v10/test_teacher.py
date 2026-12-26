"""Independent NumPy parity and input-contract checks for the native teacher.

Run with a NumPy Python using `python -B -m unittest v10.test_teacher -v`.
For an exported PyTorch fixture use `python -B -m v10.test_teacher WEIGHTS.npz
FIXTURE.npz`. A fixture contains ranks/history/global_x/actions/output. None of
these checks imports PyTorch or uses GPU resources.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .teacher import Native, build, shapes


def reference(weights, ranks, history, global_x, actions):
    """Direct NumPy translation of TransformerPolicy for one unpadded view."""
    def linear(name, x):
        return x @ weights[name + ".weight"].T + weights[name + ".bias"]
    def relu(x):
        return np.maximum(x, 0)
    def norm(name, x):
        z = x - x.mean(axis=-1, keepdims=True)
        return z / np.sqrt((z*z).mean(axis=-1, keepdims=True) + 1e-5) * weights[name + ".weight"] + weights[name + ".bias"]
    def attention(name, q, context):
        query = linear(name + ".query", q).reshape(-1, 4, 32).transpose(1, 0, 2)
        key = linear(name + ".key", context).reshape(-1, 4, 32).transpose(1, 0, 2)
        value = linear(name + ".value", context).reshape(-1, 4, 32).transpose(1, 0, 2)
        logits = (query @ key.transpose(0, 2, 1)) * np.float32(1 / np.sqrt(32))
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        merged = (probs @ value).transpose(1, 0, 2).reshape(-1, 128)
        return linear(name + ".out", merged)

    rank = np.concatenate((linear("rank_in", ranks), linear("global_in", global_x)[None]))
    rank += weights["rank_pos"]
    time = np.concatenate((weights["history_summary"][None], linear("history_in", history)))
    time += weights["time_pos"][:len(time)]
    for b in range(4):
        prefix = f"blocks.{b}"
        context = norm(prefix + ".rank_norm", np.concatenate((rank, time)))
        rank += attention(prefix + ".rank_attn", context[:14], context)
        context = norm(prefix + ".time_norm", np.concatenate((rank, time)))
        time += attention(prefix + ".time_attn", context[14:], context)
        whole = np.concatenate((rank, time))
        x = norm(prefix + ".ff_norm", whole)
        gate = linear(prefix + ".ff.gate", x)
        up = linear(prefix + ".ff.up", x)
        ff = linear(prefix + ".ff.down", (gate / (1 + np.exp(-gate))) * up)
        whole += ff
        rank, time = whole[:14], whole[14:]
    state = np.concatenate((rank[13], time[0], rank[:13].mean(axis=0)))
    x = relu(linear("state_in", state))
    x = relu(x + linear("state_blocks.0.fc2", relu(linear("state_blocks.0.fc1", x))))
    u = relu(linear("state_out", x))
    v = relu(linear("action_out", relu(linear("action_in", actions))))
    u = np.broadcast_to(u, v.shape)
    return linear("joint_out", relu(linear("joint_in", np.concatenate((u, v, u*v), axis=-1))))


def random_weights(seed=319917):
    rng = np.random.default_rng(seed)
    weights = {}
    for name, shape in shapes().items():
        scale = .55 / np.sqrt(shape[-1]) if len(shape) == 2 and name.endswith(".weight") else .025
        v = rng.normal(0, scale, shape).astype(np.float32)
        if "norm.weight" in name:
            v += 1
        weights[name] = v
    return weights


def inputs(t, a, seed=199233):
    rng = np.random.default_rng(seed)
    return tuple(rng.normal(0, .7, shape).astype(np.float32)
                 for shape in ((13, 16), (t, 64), (32,), (a, 128)))


@unittest.skipUnless(platform.system() == "Darwin", "Accelerate runtime requires macOS")
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory(prefix="pp45-teacher-test-")
        cls.weights = random_weights()
        cls.path = Path(cls.tmp.name) / "teacher.npz"
        np.savez(cls.path, **cls.weights)
        cls.model = Native("T", cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.model.close()
        cls.tmp.cleanup()

    def test_exact_parameter_count(self):
        self.assertEqual(sum(value.size for value in self.weights.values()), 2_029_955)

    def test_numpy_parity_unpadded_including_empty_history(self):
        for t, a in ((0, 1), (1, 4), (13, 37), (32, 113)):
            with self.subTest(history=t, actions=a):
                x = inputs(t, a, 5011+t)
                expected = reference(self.weights, *x)
                actual = self.model(*x)
                self.assertEqual(actual.dtype, np.float32)
                self.assertEqual(actual.shape, (a, 3))
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-5)

    def test_action_permutation_and_singleton_match_batch(self):
        x = inputs(7, 19)
        y = self.model(*x)
        order = np.random.default_rng(9004).permutation(19)
        permuted = self.model(*x[:3], x[3][order])
        np.testing.assert_allclose(permuted, y[order], atol=2e-6, rtol=1e-5)
        np.testing.assert_allclose(self.model(*x[:3], x[3][5:6]), y[5:6], atol=2e-6, rtol=1e-5)

    def test_raw_outputs_no_probability_activation(self):
        y = self.model(*inputs(0, 5))
        self.assertTrue(np.any(y < 0))
        self.assertFalse(np.allclose(y.sum(axis=1), 1))

    def test_empty_actions_and_noncontiguous_inputs(self):
        x = inputs(0, 0)
        self.assertEqual(self.model(*x).shape, (0, 3))
        x = inputs(7, 5)
        np.testing.assert_allclose(self.model(*x[:3], x[3][::-1]), self.model(*x)[::-1], atol=2e-6)

    def test_bad_input_dimensions_and_nonfinite(self):
        x = list(inputs(3, 4))
        for i, bad in ((0, np.zeros((16, 13))), (1, np.zeros((33, 64))),
                       (2, np.zeros(33)), (3, np.zeros((4, 127)))):
            broken = list(x)
            broken[i] = bad
            with self.assertRaises(ValueError):
                self.model(*broken)
        x[0][0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.model(*x)

    def test_wrong_checkpoint_shapes_missing_and_extra_rejected(self):
        for mode in ("shape", "missing", "extra"):
            weights = dict(self.weights)
            if mode == "shape": weights["rank_in.weight"] = weights["rank_in.weight"].T
            elif mode == "missing": del weights["rank_pos"]
            else: weights["unknown"] = np.zeros(1, dtype=np.float32)
            path = Path(self.tmp.name) / (mode + ".npz")
            np.savez(path, **weights)
            with self.assertRaises(ValueError):
                Native("bad", path)

    def test_close_is_idempotent(self):
        other = Native("another", self.path)
        other.close()
        other.close()
        with self.assertRaises(RuntimeError):
            other(*inputs(0, 1))

    def test_parallel_calls_keep_weights_and_scratch_independent(self):
        cases = [inputs(i, 2+i, 19000+i) for i in range(4)]
        expected = [self.model(*x) for x in cases]
        with ThreadPoolExecutor(max_workers=2) as pool:
            actual = list(pool.map(lambda x: self.model(*x), cases))
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)


def check_fixture(weights, fixture):
    with np.load(fixture, allow_pickle=False) as f, Native("T", weights) as model:
        actual = model(f["ranks"], f["history"], f["global_x"], f["actions"])
        expected = f["output"]
        if expected.shape != actual.shape:
            raise ValueError(f"Output shape differs, {actual.shape} versus {expected.shape}")
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=3e-5)
        return dict(actions=len(actual), maximum_absolute_error=float(np.max(np.abs(actual-expected), initial=0)))


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3:
        print(check_fixture(sys.argv[1], sys.argv[2]))
    else:
        unittest.main()
