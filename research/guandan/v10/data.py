"""Build bounded CPU batches from one independent mixed self-play partition."""
import json
import numpy as np

from .build import BASE, CACHE, PTR, INT, build, digest, prior, sources

WIDTH=432
def load(name):
    folder=CACHE/name
    meta=json.loads((folder/'samples.json').read_text())
    path=folder/'samples.bin'
    if meta['sha256']!=digest(path) or meta['sources']!=sources('collect'):
        raise ValueError('dataset mismatch')
    lib=build('extract')
    lib.extract.argtypes=[PTR,PTR,INT,PTR,PTR]
    params=prior()
    n=meta['pairs']
    raw=np.memmap(path,mode='r',dtype='u1')
    if meta['width']!=lib.width() or raw.size!=lib.width()*n:
        raise ValueError('record width')
    features=np.empty((n,2,WIDTH),dtype=np.float16)
    labels=np.empty((n,2,7),dtype=np.int32)
    for i in range(0,n,2048):
        k=min(2048,n-i)
        x=np.empty((k,2,WIDTH),'f')
        if lib.extract(params,raw[i*meta['width']:].ctypes.data,k,x.ctypes.data,
                       labels[i:].ctypes.data)!=k or not np.isfinite(x).all():
            raise ValueError('invalid training record')
        features[i:i+k]=x
    return features,labels,meta
