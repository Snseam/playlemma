"""Compare CUDA/CPU grouped gradients and metrics to the original NumPy path."""
import unittest
import numpy as np
from .refine import pack,signal,validate,WEIGHTS,restore,model_from_parameters
from compact.train import evaluate,softmax,center
from challenge.fit import forward
from importlib.util import find_spec


@unittest.skipUnless(find_spec('torch'),'needs torch on training machine')
class Check(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(1983)
        n=np.array([2,5,9,3,6,10,8,3,3,7,10],dtype='i')
        rows=rng.normal(size=(n.sum(),391)).astype('f')
        rows[:,0]=np.repeat(n,n)
        rows[:,6]=np.concatenate([np.arange(k) for k in n])
        rows[:,4]=rng.integers(1,16,size=len(rows))
        rows[:,5]=rng.integers(2,size=len(rows))
        self.rows=rows
        self.sizes=n

    def test_signal_and_validation(self):
        import torch
        rows=self.rows
        n=self.sizes
        ix=np.r_[0,n.cumsum()[:-1]]
        params=restore(WEIGHTS['large'])
        x=rows[:,7:]
        p=forward(x,params)[-1].ravel()
        y=(rows[:,2]+3*rows[:,3])/21.
        w=1+np.minimum(1,(np.maximum.reduceat(y,ix)-y[ix])*4)+.32*(rows[ix,4]>=9)+.38*x[ix,381]*rows[ix,5]+.30*x[ix,161:164].sum(1)
        expected=(np.repeat(w,n)*((center(p-y,ix,n)+.09*(p-rows[:,1]))/np.repeat(n,n)
                  +.045*(softmax(p,ix,n,.075)-softmax(y,ix,n,.075)))/len(ix))
        for device in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
            arrays=pack(rows,device)
            valid=arrays[1]
            pred=torch.full(valid.shape,99.,device=device)
            pred[valid]=torch.tensor(p,device=device)
            out=signal(pred,*arrays[1:5])
            self.assertEqual(out[~valid].abs().sum().item(),0)
            np.testing.assert_allclose(out[valid].cpu().numpy(),expected,atol=2e-7,rtol=1e-5)
            ref=evaluate(rows,params)
            got=validate(model_from_parameters(params,device),arrays)
            for k in ref:self.assertAlmostEqual(got[k],ref[k],places=5)

    def test_corrupt_groups(self):
        with self.assertRaises(ValueError):pack(self.rows[:-1],'cpu')
        self.rows[2,6]=10
        with self.assertRaises(ValueError):pack(self.rows,'cpu')
