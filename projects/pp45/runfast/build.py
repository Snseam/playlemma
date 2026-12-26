"""Build the local frozen-weight opponent. Upstream assets stay in cache only."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shutil,subprocess
from urllib.request import urlopen
from .checkpoint import ROOT,CACHE,REV,read,export
SOURCE_FILES=('game/__init__.py','game/action.py','game/cards.py','game/config.py','src/__init__.py',
 'src/engine/__init__.py','src/engine/obs_encoder.py','src/engine/action_generator.py',
 'src/training/actor_critic.py','src/eval/heuristic_overrides.py','src/eval/ai_vs_ai.py','src/service/service.py',
 'PROJECT.md','checkpoints/manifest.json')

def source(p):
 path=CACHE/'upstream'/p
 url=f'https://raw.githubusercontent.com/quincey-z-zhy/run_fast_2p_16/{REV}/{p}'
 data=urlopen(url,timeout=45).read()
 path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
 return p,sha256(data).hexdigest()

def main():
 ap=ArgumentParser(description=__doc__);ap.add_argument('--fetch',action='store_true');ap.add_argument('--source',action='store_true');a=ap.parse_args()
 CACHE.mkdir(parents=True,exist_ok=True)
 read(a.fetch)
 export()
 compiler=shutil.which('clang++') or shutil.which('g++')
 if not compiler:raise RuntimeError('C++17 compiler required')
 subprocess.run([compiler,'-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(ROOT/'infer.cpp'),'-o',str(CACHE/'infer.so')],check=True)
 if a.source:
  with ThreadPoolExecutor(3) as pool:digests=dict(pool.map(source,SOURCE_FILES))
  (ROOT.parent/'runfast_data'/'source.json').write_text(json.dumps(dict(revision=REV,files=digests),indent=2)+'\n')
 print(CACHE/'infer.so')
if __name__=='__main__':main()
