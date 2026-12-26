"""Explicit continuation weight selection. The V11 engine has a private native image."""
import ctypes as C
from threading import RLock
from . import contest,policy,accelerator
from .contest import ROOT,digest,require
from .screen import student
from . import dev
from .lock import BATCHES
import sys,json
_lock=RLock()
def config(mode,e=11,**kw):
    p='v12_data/roller/e%d.bin'%e
    return student('imit/e7',mode,roller=p,roller_sha=digest(ROOT/p),**kw)
def make(c):
    choose=policy.make(c)
    if c['model']!='V12' or c['mode']=='pure':return choose
    path=ROOT/c['roller'] if 'roller' in c else accelerator.WEIGHTS
    require(digest(path)==c.get('roller_sha',policy.WEIGHTS['small-5.bin']),'continuation')
    lib=accelerator.library();buf=path.read_bytes()
    params=(C.c_float*27265).from_buffer_copy(buf)
    def act(v):
        with _lock:
            if not lib.fast11_init(params,len(params)):raise ValueError('weights')
            return choose(v)
    act.counts=choose.counts;act.clear_caches=choose.clear_caches
    return act

def install():
    # Spawn workers re-import the entry point. Keep the registered pure implementation unchanged.
    contest._factory=make
    dev.make=make

def calibrate(c,tag,seed=706700001,n=125):
    return dev.clock({'V12':c},seed,n,'budget-'+tag+'.json',('V11',))
