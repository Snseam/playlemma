"""Check exported real policy weights against a T4 FP32 reference fixture."""
from .policy import config,native_model,ROOT
import numpy as np
from hashlib import sha256
import json
from pathlib import Path

def check(tag,name):
    cfg=config(name,tag=tag)
    net=native_model(cfg)
    path=ROOT/cfg['path']
    with np.load(path,allow_pickle=False) as z:count=sum(z[k].size for k in z.files)
    assert count=={'M':467555,'L':1402723,'T':2029955}[name[0]]
    with np.load(path.with_name('fixture.npz'),allow_pickle=False) as z:
        actual=net(*(z[k] for k in ('ranks','history','global_x','actions')))
        expected=z['output'];diff=float(np.max(np.abs(actual-expected)))
        np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=4e-5)
        assert actual[:,0].argmax()==expected[:,0].argmax()
    return dict(model=name,parameters=count,sha256=cfg['sha256'],fixture_actions=len(expected),max_error=diff)

if __name__=='__main__':
    import sys
    tag=sys.argv[1] if len(sys.argv)>1 else 'round1'
    path=ROOT/'v10_data'/tag
    checked=[check(tag,p.parent.name) for p in sorted(path.glob('*/weights.npz'))]
    print(checked)
    (path/'native-checks.json').write_text(json.dumps(checked,indent=2))
