"""Numerical checks for GPU distillation. Run with unittest, or --benchmark."""
import argparse
from argparse import Namespace
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from . import distill as d

try:
    import numpy as np
except ImportError:
    np = None
try:
    import torch
except ImportError:
    torch = None


def fixture():
    rng = np.random.default_rng(128813)
    sizes = np.array([2, 4, 3, 7], dtype='i')
    x = rng.random((int(sizes.sum()), 384), dtype=np.float32)
    x[:, 249:256] = 0
    x[::2, 252] = 1
    x[:, 381] = np.arange(len(x)) % 2
    y = rng.normal(0, .2, len(x)).astype('f')
    return x, y, sizes


@unittest.skipIf(np is None, 'NumPy is unavailable')
class NumpyChecks(unittest.TestCase):
    def test_signal_positions_have_equal_mass(self):
        x = np.zeros((5, 384), 'f')
        pred = np.ones(5, 'f')
        result = d.numpy_signal(pred, np.zeros(5, 'f'), x, np.array([2, 3]))
        self.assertAlmostEqual(float(result[:2].sum()), .5)
        self.assertAlmostEqual(float(result[2:].sum()), .5)

    def test_same_initialization(self):
        for name in d.SHAPES:
            a = d.initial_parameters(d.SHAPES[name], d.SEEDS[name])
            b = d.initial_parameters(d.SHAPES[name], d.SEEDS[name])
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)
            count = sum(p.size for p in a)
            self.assertEqual(count, 59649 if name == 'large' else 27265)

    def test_metrics_do_not_assume_chosen_label_is_best(self):
        result = d.metrics(np.array([1., 2., 0., 4., 1.]), np.array([2., 1., 5., 3., 0.]), [2, 3])
        self.assertEqual(result['regret'], 2.5)
        self.assertEqual(result['optimal'], 0)


@unittest.skipIf(torch is None or np is None, 'PyTorch and NumPy are required')
class TorchChecks(unittest.TestCase):
    def test_group_gradient_matches_original(self):
        x, target, sizes = fixture()
        pred = np.linspace(-.1, .5, len(x)).astype('f')
        expect = d.numpy_signal(pred, target, x, sizes)
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            actual = d.backward_signal(torch.tensor(pred, device=device), torch.tensor(target, device=device),
                                       torch.tensor(x, device=device), torch.tensor(sizes, device=device))
            np.testing.assert_allclose(actual.cpu().numpy(), expect, atol=1e-7, rtol=3e-6)

    def test_forward_export_roundtrip(self):
        from challenge.fit import forward
        x, _, _ = fixture()
        for name in ['large', 'small']:
            params = d.initial_parameters(d.SHAPES[name], d.SEEDS[name])
            model = d.model_from_parameters(params)
            actual = model(torch.tensor(x)).detach().numpy()
            np.testing.assert_allclose(actual, forward(x, params)[-1], atol=2e-6, rtol=3e-6)
            with tempfile.TemporaryDirectory() as folder:
                file = Path(folder)/'weights.bin'
                digest = d.export(model, file)
                expected = b''.join(p.astype('<f4').tobytes() for p in params)
                self.assertEqual(file.read_bytes(), expected)
                self.assertEqual(digest, d.sha256(expected).hexdigest())

    def test_original_adam_step(self):
        from challenge.fit import forward
        x, y, ns = fixture()
        params = d.initial_parameters(d.SHAPES['small'], d.SEEDS['small'])
        model = d.model_from_parameters(params)
        optimizer = torch.optim.Adam(model.parameters(), lr=.0015, eps=1e-8/np.sqrt(1-.999), foreach=False)
        pred = model(torch.tensor(x)).ravel()
        pred.backward(d.backward_signal(pred, torch.tensor(y), torch.tensor(x), torch.tensor(ns)))
        optimizer.step()
        inp = forward(x, params)
        g = d.numpy_signal(inp[-1], y, x, ns)[:, None]
        expected = [p.copy() for p in params]
        for i in range(len(expected)-2, -1, -2):
            dx = g @ params[i].T if i else None
            for j, grad in enumerate([inp[i//2].T @ g, g.sum(0)], i):
                mom, sq = .1*grad, .001*grad*grad
                expected[j] -= .0015*np.sqrt(1-.999)/(1-.9)*mom/(np.sqrt(sq)+1e-8)
            if i:
                g = dx*(inp[i//2]>0)
        for p, q in zip(d.parameters_from_model(model), expected):
            np.testing.assert_allclose(p, q, atol=1e-7, rtol=2e-5)

    def test_cpu_training_writes_independent_report(self):
        data = fixture()
        with tempfile.TemporaryDirectory() as folder:
            cache, out = Path(folder)/'cache', Path(folder)/'result'
            cache.mkdir()
            for f in ['data0.bin', 'smoke.bin']:
                (cache/f).write_bytes(b'fixture')
            args = Namespace(shape='small',seed=None,device='cpu',precision='fp32',cpu_threads=1,
                out=out,cache=cache,shards=1,epochs=2,batch_groups=2,resident='all',eval_rows=64)
            with patch.object(d, 'read_shard', return_value=data), redirect_stdout(io.StringIO()):
                result = d.fit(args)
            self.assertEqual(len(result['curve']), 2)
            self.assertEqual(len(result['sources']), 2)
            self.assertTrue((out/result['selected']['file']).exists())
            self.assertEqual(json.loads((out/'report.json').read_text())['architecture'], list(d.SHAPES['small']))
            self.assertEqual(result['selected']['regret'], min(r['regret'] for r in result['curve']))
            self.assertEqual(result['curve'][0]['training_groups'], 4)
            self.assertGreater(result['curve'][1]['rows_per_second'], 0)
            with self.assertRaises(FileExistsError):
                d.fit(args)


def benchmark(args):
    if torch is None or np is None:
        raise RuntimeError('PyTorch and NumPy required')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    x, y, ns = d.read_shard(args.cache, 'smoke')
    groups = min(args.groups, len(ns))
    count = int(ns[:groups].sum())
    x,y,ns=x[:count],y[:count],ns[:groups]
    params=d.initial_parameters(d.SHAPES[args.shape],d.SEEDS[args.shape])
    model=d.model_from_parameters(params,args.device)
    features=torch.tensor(x,device=args.device)
    targets=torch.tensor(y,device=args.device)
    counts=torch.tensor(ns,device=args.device)
    def step():
        model.zero_grad(set_to_none=True)
        pred=model(features).ravel()
        pred.backward(d.backward_signal(pred,targets,features,counts))
    for _ in range(4):step()
    if args.device.startswith('cuda'):torch.cuda.synchronize()
    t=time.perf_counter()
    for _ in range(args.repeats):step()
    if args.device.startswith('cuda'):torch.cuda.synchronize()
    used=time.perf_counter()-t
    from challenge.fit import forward
    for _ in range(2):forward(x,params)
    t=time.perf_counter()
    for _ in range(args.repeats):
        inp=forward(x,params)
        g=d.numpy_signal(inp[-1],y,x,ns)[:,None]
        for i in range(len(params)-2,-1,-2):
            dx=g@params[i].T if i else None
            _=inp[i//2].T@g,g.sum(0)
            if i:g=dx*(inp[i//2]>0)
    cpu=time.perf_counter()-t
    result=dict(shape=args.shape,groups=groups,rows=count,repeats=args.repeats,device=args.device,
                torch_seconds=used,numpy_seconds=cpu,speedup=cpu/used,
                torch_rows_per_second=count*args.repeats/used,
                definition='FP32 forward and grouped backward only, resident tensors, optimizer and decoding excluded')
    print(json.dumps(result,indent=2))
    if args.out:
        d.atomic_json(args.out,result)


if __name__=='__main__':
    import sys
    if '--benchmark' in sys.argv:
        ap=argparse.ArgumentParser(description=__doc__)
        ap.add_argument('--benchmark',action='store_true')
        ap.add_argument('--cache',type=Path,default=d.BASE/'challenge'/'cache')
        ap.add_argument('--device',default='cuda')
        ap.add_argument('--shape',choices=d.SHAPES,default='large')
        ap.add_argument('--groups',type=int,default=4096)
        ap.add_argument('--repeats',type=int,default=20)
        ap.add_argument('--out',type=Path)
        args=ap.parse_args()
        if min(args.groups,args.repeats)<1:ap.error('Positive counts required')
        benchmark(args)
    else:
        unittest.main()
