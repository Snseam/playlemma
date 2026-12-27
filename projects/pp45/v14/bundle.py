from .inputs import BASE,D,sha
import tarfile,json
paths='''pp45/__init__.py pp45/player.py pp45/engine.py pp45/oracle.py pp45/belief.py
gpu/__init__.py gpu/sample_fast.py gpu/bulk.cu gpu/rollouts.cu gpu/rollouts.py gpu/bulk.py
challenge/student.py challenge/rules.hpp challenge/encode.hpp compact/fast.cpp
v11/posterior.py v11/posterior.cpp v11_data/selected/filter.npz v12/accelerator.cpp
v12_data/roller/e11.bin v12_data/imit/e7.bin v13_data/traces.gz v13_data/inputs.json v13_data/fast/best.npz
v14/__init__.py v14/inputs.py v14/history.cpp v14/prepare.py v14/train.py'''.split()
if __name__=='__main__':
    p=D/'cache/in.tgz'
    with tarfile.open(p,'w:gz') as f:
        for a in paths:f.add(BASE/a,arcname=a)
    (D/'input.json').write_text(json.dumps(dict(sha=sha(p),files={a:sha(BASE/a) for a in paths}),indent=2))
    print(sha(p),p.stat().st_size)
