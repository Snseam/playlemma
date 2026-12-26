"""V10 shape, padding, gradient, parameter and export contracts.

python -m unittest v10.test_models -v
python -m v10.test_models --cuda -v
"""
import os
import sys
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'PyTorch is required')
class ModelsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from .models import make
        cls.make = staticmethod(make)
        cls.device = 'cuda' if os.environ.get('PP45_MODELS_TEST_CUDA') == '1' else 'cpu'
        if cls.device == 'cuda' and not torch.cuda.is_available():
            raise unittest.SkipTest('CUDA is unavailable')
        torch.set_num_threads(2)
        torch.manual_seed(723291)

    def inputs(self, b=3, t=9, a=7, lengths=None, device=None):
        device = device or self.device
        if lengths is None:
            lengths = [0, t//2, t][:b] if b<=3 else [t]*b
        return (torch.randn(b,13,16,device=device),torch.randn(b,t,64,device=device),
                torch.tensor(lengths,dtype=torch.int64,device=device),
                torch.randn(b,32,device=device),torch.randn(b,a,128,device=device))

    def test_parameter_counts(self):
        from .models import parameter_count
        for name,count in [('M',467555),('L',1402723),('T',2029955)]:
            with self.subTest(name=name):
                self.assertEqual(parameter_count(self.make(name)),count)
        with self.assertRaises(ValueError):self.make('unknown')

    def test_shape_and_empty_history(self):
        for name in ['M','L','T']:
            model=self.make(name).to(self.device).eval()
            for t in [0,1,9,32]:
                with self.subTest(name=name,t=t),torch.inference_mode():
                    inputs=self.inputs(t=t)
                    result=model(*inputs)
                    self.assertEqual(tuple(result.shape),(3,7,3))
                    self.assertTrue(torch.isfinite(result).all())
            with torch.inference_mode():
                result=model(*self.inputs(a=0))
                self.assertEqual(tuple(result.shape),(3,0,3))
        with self.assertRaises(ValueError):self.make('T').to(self.device)(*self.inputs(t=33))

    def test_right_padding_and_zero_lengths_do_not_affect_scores(self):
        for name in ['M','L','T']:
            with self.subTest(name=name):
                model=self.make(name).to(self.device).eval()
                x=self.inputs(t=12,lengths=[0,3,7])
                changed=list(x)
                changed[1]=x[1].clone()
                for row,length in enumerate([0,3,7]):
                    changed[1][row,length:]=torch.randn_like(changed[1][row,length:])*25
                with torch.inference_mode():
                    want=model(*x)
                    actual=model(*changed)
                    trimmed=model(x[0],x[1][:,:7],x[2],x[3],x[4])
                    empty=model(x[0][:1],x[1][:1,:0],x[2][:1],x[3][:1],x[4][:1])
                torch.testing.assert_close(actual,want,atol=3e-6,rtol=3e-5)
                torch.testing.assert_close(trimmed,want,atol=3e-6,rtol=3e-5)
                torch.testing.assert_close(empty,want[:1],atol=3e-6,rtol=3e-5)

    def test_action_permutation_and_batch_independence(self):
        x=self.inputs(t=6,lengths=[0,3,6])
        permutation=torch.tensor([4,1,0,6,3,2,5],device=self.device)
        for name in ['M','L','T']:
            model=self.make(name).to(self.device).eval()
            with torch.inference_mode():
                reference=model(*x)
                reorder=model(*x[:-1],x[-1][:,permutation])
                one=torch.cat([model(*(v[j:j+1] for v in x)) for j in range(3)])
            torch.testing.assert_close(reorder,reference[:,permutation],atol=3e-6,rtol=3e-5)
            torch.testing.assert_close(one,reference,atol=3e-6,rtol=3e-5)

    def test_backward_and_history_sensitivity(self):
        for name in ['M','L','T']:
            model=self.make(name).to(self.device)
            x=self.inputs(t=8,lengths=[0,4,8])
            result=model(*x)
            result.square().mean().backward()
            missing=[k for k,p in model.named_parameters() if p.grad is None]
            self.assertEqual(missing,[])
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
            changed=list(x);changed[1]=x[1].clone();changed[1][2]=changed[1][2].flip(0)
            with torch.inference_mode():altered=model(*changed)
            self.assertGreater(float((altered[2]-result.detach()[2]).abs().max()),1e-8)

    def test_gru_gate_order_and_last_valid_event(self):
        from .models import ConvGRUPolicy
        model=ConvGRUPolicy(256).to(self.device).eval()
        x=self.inputs(b=3,t=5,lengths=[0,2,5])
        h=torch.zeros(3,64,device=self.device)
        selected=torch.zeros_like(h)
        gru=model.history_gru
        with torch.inference_mode():
            for i in range(5):
                a=torch.nn.functional.linear(x[1][:,i],gru.weight_ih_l0,gru.bias_ih_l0)
                b=torch.nn.functional.linear(h,gru.weight_hh_l0,gru.bias_hh_l0)
                ir,iz,inn=a.chunk(3,-1);hr,hz,hn=b.chunk(3,-1)
                r=torch.sigmoid(ir+hr);z=torch.sigmoid(iz+hz)
                candidate=torch.tanh(inn+r*hn)
                h=(1-z)*candidate+z*h
                selected=torch.where((x[2]==i+1)[:,None],h,selected)
            encoded=model.encode_state(*x[:4])
        torch.testing.assert_close(encoded[:,416:480],selected,atol=2e-6,rtol=2e-5)

    def test_export_cpu_graphs(self):
        if not hasattr(torch,'export'):self.skipTest('torch.export is unavailable')
        for name in ['M','L','T']:
            with self.subTest(name=name):
                model=self.make(name).cpu().eval()
                x=self.inputs(t=4,device='cpu',lengths=[0,2,4])
                exported=torch.export.export(model,x).module()
                with torch.inference_mode():
                    torch.testing.assert_close(exported(*x),model(*x),atol=3e-6,rtol=3e-5)
                changed=list(x);changed[2]=torch.tensor([1,1,3])
                with torch.inference_mode():
                    torch.testing.assert_close(exported(*changed),model(*changed),atol=3e-6,rtol=3e-5)


if __name__=='__main__':
    if '--cuda' in sys.argv:
        os.environ['PP45_MODELS_TEST_CUDA']='1'
        sys.argv.remove('--cuda')
    unittest.main()
