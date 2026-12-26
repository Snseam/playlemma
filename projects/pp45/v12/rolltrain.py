"""Fine-tune a 27k continuation from league search replay, independent of the 59k actor."""
from . import imit_loop as task
from pathlib import Path
from gpu.distill import SHAPES
import numpy as np
def small(path):
    raw=np.fromfile('compact_data/small-5.bin','<f4')
    params=[]
    shape=SHAPES['small']
    for a,b in zip(shape,shape[1:]):
        params.extend([raw[:a*b].reshape(a,b),raw[a*b:a*b+b]])
        raw=raw[(a+1)*b:]
    if raw.size:raise ValueError('small weights')
    return params
if __name__=='__main__':
    task.main('roller',small,12)
