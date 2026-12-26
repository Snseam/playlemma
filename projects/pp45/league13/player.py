"""Deploy a deterministic policy distilled from league regularized self-play."""
from pathlib import Path
import json,numpy as np
from hashlib import sha256
from .encode import features
from pp45.player import View
from v13.compact import Specialist
D=Path(__file__).resolve().parents[1]/'league13_data'

def network(tag):
    r=json.loads((D/'gpu.json').read_text())['runs'][tag]
    path=D/(tag+'.npz')
    if sha256(path.read_bytes()).hexdigest()!=r['sha']:raise ValueError('weight mismatch')
    with np.load(path,allow_pickle=False) as z:return [(z[str(i)+'.weight'].T.copy(),z[str(i)+'.bias']) for i in (0,2,4,6)]

def scores(net,x):
    z=x.astype('f2').astype('f4')
    for i,(w,b) in enumerate(net):
        z=z@w+b
        if i<3:np.maximum(z,0,out=z)
    return z[...,0]

class League:
    def __init__(self,tag=None):
        if tag is None:tag=json.loads((D/'choice.json').read_text())['tag']
        self.net=network(tag)
        self.base=Specialist()
    def __call__(self,v):
        if not isinstance(v,View) or not v.actions:raise ValueError('live public view required')
        if len(v.actions)==1:return 0
        if max(len(v.hand),v.opp_n)>3:return self.base(v)
        for i,a in enumerate(v.actions):
            if a.cards==v.hand:return i
        return int(np.argmax(scores(self.net,features(v))[:len(v.actions)]))
