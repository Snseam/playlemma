"""Estimate relative likelihoods among already legal hypotheses only."""
import numpy as np
from .posterior import features
from hashlib import sha256
class Posterior:
    def __init__(self,file,digest):
        if sha256(file.read_bytes()).hexdigest()!=digest:raise ValueError('filter checksum')
        with np.load(file,allow_pickle=False) as a:
            self.mu,self.inv=a['mean'],1/a['std']
            self.layers=[(a[f'{k}.weight'].T.copy(),a[f'{k}.bias']) for k in (0,2,4)]
    def logits(self,x):
        h=(x-self.mu)*self.inv
        for w,b in self.layers[:-1]:
            h=h@w+b
            np.maximum(h,0.,out=h)
        w,b=self.layers[-1]
        return (h@w+b).squeeze(-1)
    def weights(self,v,hands,power,mix):
        y=self.logits(features(v,hands))
        u=np.exp(power*(y-y.max()))
        return ((1.-mix)*u/u.mean()+mix).tolist()
