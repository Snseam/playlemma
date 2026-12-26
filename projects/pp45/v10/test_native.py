"""Independent NumPy checks for the V10 C++ actor, without Torch."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from .native import CACHE, Native, build


def parameters(width, seed=71331):
    rng = np.random.default_rng(seed)
    out = {}
    def value(name, shape):
        out[name] = rng.normal(0, .065, shape).astype("float32")
    def linear(name, ni, no):
        value(name + ".weight", (no, ni))
        value(name + ".bias", (no,))
    value("rank_in.weight", (32,16,1))
    value("rank_in.bias", (32,))
    for i in range(4):
        value(f"rank_blocks.{i}.weight", (32,32,3))
        value(f"rank_blocks.{i}.bias", (32,))
    for label in ("ih", "hh"):
        value(f"history_gru.weight_{label}_l0", (192,64))
        value(f"history_gru.bias_{label}_l0", (192,))
    linear("state_in", 512, width)
    for i in range(2):
        linear(f"state_blocks.{i}.fc1", width, width)
        linear(f"state_blocks.{i}.fc2", width, width)
    linear("state_out", width, 64)
    linear("action_in", 128, 64)
    linear("action_out", 64, 64)
    linear("joint_in", 192, 32)
    linear("joint_out", 32, 3)
    return out


def reference(weights, ranks, history, global_x, actions):
    def relu(x): return np.maximum(x, 0)
    def linear(key, x): return x @ weights[key + ".weight"].T + weights[key + ".bias"]
    x = relu(weights["rank_in.weight"][:,:,0] @ ranks.T + weights["rank_in.bias"][:,None])
    for i, d in enumerate((1,1,2,2)):
        w = weights[f"rank_blocks.{i}.weight"]
        y = np.repeat(weights[f"rank_blocks.{i}.bias"][:,None],13,axis=1)
        for k in range(3):
            shift = (k-1)*d
            first, last = max(0,-shift), min(13,13-shift)
            y[:,first:last] += w[:,:,k] @ x[:,first+shift:last+shift]
        x = relu(x+y)
    h = np.zeros(64,"float32")
    for row in history:
        gi = weights["history_gru.weight_ih_l0"] @ row + weights["history_gru.bias_ih_l0"]
        gh = weights["history_gru.weight_hh_l0"] @ h + weights["history_gru.bias_hh_l0"]
        r = 1/(1+np.exp(-(gi[:64]+gh[:64])))
        z = 1/(1+np.exp(-(gi[64:128]+gh[64:128])))
        n = np.tanh(gi[128:] + r*gh[128:])
        h = (1-z)*n + z*h
    s = relu(linear("state_in", np.concatenate([x.ravel(),h,global_x])))
    for i in range(2):
        s = relu(s+linear(f"state_blocks.{i}.fc2",relu(linear(f"state_blocks.{i}.fc1",s))))
    u = relu(linear("state_out",s))
    v = relu(linear("action_out",relu(linear("action_in",actions))))
    joint = np.concatenate([np.broadcast_to(u,v.shape),v,u*v],axis=1)
    return linear("joint_out",relu(linear("joint_in",joint)))


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        CACHE.mkdir(exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(prefix="native-test-",dir=CACHE)
        cls.paths, cls.weights = {}, {}
        for name,width in (("M",256),("L",512)):
            cls.weights[name] = parameters(width)
            path = Path(cls.temp.name)/(name+".npz")
            np.savez(path,**cls.weights[name])
            cls.paths[name]=path
        build()

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_both_models_match_independent_numpy(self):
        rng=np.random.default_rng(73198)
        for name in ("M","L"):
            model=Native(name,self.paths[name])
            for length,count in ((0,1),(1,7),(11,41),(32,129),(0,0)):
                ranks=rng.normal(0,.7,(13,16)).astype("float32")
                history=rng.normal(0,.7,(length,64)).astype("float32")
                global_x=rng.normal(0,.7,32).astype("float32")
                actions=rng.normal(0,.7,(count,128)).astype("float32")
                y=model(ranks,history,global_x,actions)
                z=reference(self.weights[name],ranks,history,global_x,actions)
                np.testing.assert_allclose(y,z,atol=5e-6,rtol=5e-5)
                self.assertEqual(y.shape,(count,3))
                self.assertEqual(y.dtype,np.dtype("float32"))
            model.close()

    def test_portable_backend_and_raw_output(self):
        w={key:np.zeros_like(v) for key,v in self.weights["M"].items()}
        w["joint_out.bias"][:]=[-2.,0.,3.]
        path=Path(self.temp.name)/"zero.npz"
        np.savez(path,**w)
        model=Native("M",path,backend="scalar")
        y=model(np.zeros((13,16)),np.zeros((0,64)),np.zeros(32),np.zeros((4,128)))
        np.testing.assert_array_equal(y,np.tile([-2.,0.,3.],(4,1)))
        model.close()
        model=Native("M",self.paths["M"],backend="scalar")
        rng=np.random.default_rng(81317)
        inputs=[rng.normal(0,.4,s).astype("float32") for s in ((13,16),(7,64),(32,),(9,128))]
        np.testing.assert_allclose(model(*inputs),reference(self.weights["M"],*inputs),atol=5e-6,rtol=5e-5)
        model.close()

    def test_archive_shapes_model_names_and_input_shapes(self):
        with self.assertRaises(ValueError): Native("X",self.paths["M"])
        with self.assertRaisesRegex(ValueError,"shape"): Native("L",self.paths["M"])
        bad=dict(self.weights["M"])
        bad["rank_in.weight"]=np.zeros((31,16,1),dtype="float32")
        path=Path(self.temp.name)/"bad.npz"
        np.savez(path,**bad)
        with self.assertRaisesRegex(ValueError,"shape"): Native("M",path)
        bad=dict(self.weights["M"])
        bad["joint_out.bias"]=np.array([object(),object(),object()],dtype=object)
        path=Path(self.temp.name)/"object.npz"
        np.savez(path,**bad)
        with self.assertRaises(ValueError): Native("M",path)
        model=Native("M",self.paths["M"])
        with self.assertRaises(ValueError): model(np.zeros((16,13)),np.zeros((0,64)),np.zeros(32),np.zeros((1,128)))
        with self.assertRaises(ValueError): model(np.zeros((13,16)),np.zeros(0),np.zeros(32),np.zeros((1,128)))
        with self.assertRaises(ValueError): model(np.zeros((13,16)),np.zeros((0,64)),np.zeros(32),np.full((1,128),np.nan))
        model.close()
        with self.assertRaises(RuntimeError): model(np.zeros((13,16)),np.zeros((0,64)),np.zeros(32),np.zeros((1,128)))


if __name__=="__main__": unittest.main()
