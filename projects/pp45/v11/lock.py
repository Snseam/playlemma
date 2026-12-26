"""Lock one candidate using only the ablation and independent development sets."""
from hashlib import sha256
from pathlib import Path
import json,shutil
from . import confirm,arena
from pp45.arena import save
from .policy import ROOT,make
from . import fast11,posterior,ending
OUT=ROOT/'v11_data'
def main():
    reference=json.loads((OUT/'dev/confirmdev-V9/spec.json').read_text())['first']
    tests=['late-strong-V9','confirmdev-V9','confirmdev-K8']
    for key in tests:
        r=OUT/'dev'/key
        assert json.loads((r/'spec.json').read_text())['first']==reference
        assert json.loads((r/'result.json').read_text())['audit']['verified']
    dest=OUT/'selected';dest.mkdir(exist_ok=True)
    name='v11_data/selected/filter.npz'
    if not (ROOT/name).exists():shutil.copyfile(ROOT/reference['filter'],ROOT/name)
    if sha256((ROOT/name).read_bytes()).hexdigest()!=reference['filter_sha']:raise ValueError('selected weights')
    cfg=dict(reference,mode='time',filter=name,cut=.21,mix=.12,late_bonus=3.)
    file=dest/'player.json'
    if file.exists() and json.loads(file.read_text())!=cfg:raise ValueError('locked candidate differs')
    if not file.exists():save(file,cfg)
    from compact.quick import fast
    from compact.policy import network
    fast11.build();posterior.build();ending.build()
    trial=make(cfg)
    assert fast11.library()._handle!=fast().lib._handle
    assert next(cell.cell_contents for cell in trial.__closure__ if type(cell.cell_contents).__name__=='Root').lib._handle!=network('v8-6.bin').lib._handle
    plan=confirm.register(OUT/'confirmation',cfg,timing_seed=667000001,per_stratum=250,
        choice='late-strong. Development on 657000001 and cross-check on 659000001. Keep V9 action distribution above six opponent cards to reduce variance and cost. Positive results versus both references. No formal data used.')
    print('Frozen',sha256((OUT/'confirmation/protocol.json').read_bytes()).hexdigest(),plan['batches'],flush=True)
if __name__=='__main__':main()
