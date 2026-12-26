from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json,unittest,subprocess,sys,os
from . import contest as c

class Policy:
    def __init__(self,cfg):self.cfg=cfg;self.counts=Counter(rollouts=0,searches=0)
    def __call__(self,v):
        self.counts.update(rollouts=48*min(5,len(v.actions)),searches=1)
        return len(v.actions)-1 if self.cfg.get('last') else 0

def spec():
    return dict(purpose='development',files={'v12/contest.py':c.digest(c.__file__)},matches=[
        dict(name='pure-K48-A',first=dict(model='stub',mode='pure'),second=dict(model='stub',mode='pure',last=True),
             seed=700000101,deals=2,batch='A')])

class ContestTests(unittest.TestCase):
    def test_resume_counts_and_referee(self):
        with TemporaryDirectory() as t,patch.object(c,'_factory',side_effect=Policy):
            out=Path(t);c.register(out,spec());a=c.run(out)
            f=out/'pure-K48-A/games.jsonl';raw=f.read_bytes()
            first=raw.splitlines(keepends=True)[0];f.write_bytes(first+b'{"partial"')
            b=c.run(out)
            self.assertEqual(a,b);self.assertEqual(f.read_bytes(),raw)
            r=a['matches']['pure-K48-A']
            self.assertEqual(r['replay']['games'],4)
            self.assertEqual(sum(x['searches'] for x in r['counts']),r['replay']['model_or_policy_choices'])
            self.assertTrue(all(x['rollouts']>0 for x in r['counts']))
            self.assertEqual(c.replay(out),a)
            bad=json.loads(raw.splitlines()[0]);bad['games'][0]['score']+=1
            f.write_text(json.dumps(bad)+'\n'+raw.splitlines()[1].decode()+'\n')
            with self.assertRaises(ValueError):c.replay(out)
    def test_registration_and_split(self):
        with TemporaryDirectory() as t:
            out=Path(t);s=spec();c.register(out,s)
            bad=deepcopy(s);bad['matches'][0]['deals']=3
            with self.assertRaises(ValueError):c.register(out,bad)
            m=deepcopy(s['matches'][0]);m.update(name='b',batch='B',seed=700000102)
            bad=deepcopy(s);bad['matches'].append(m)
            with self.assertRaises(ValueError):c.validate(bad)
            bad=deepcopy(s);bad['files']['v12/contest.py']='bad'
            with self.assertRaises(ValueError):c.validate(bad)
    def test_reject_bad_policy_counter(self):
        f=Policy({});f.counts['rollouts']=True
        with self.assertRaises(ValueError):c.counts(f)
    def test_spawn(self):
        with TemporaryDirectory() as t:
            p=Path(t)/'spawn_test.py'
            p.write_text("import sys,types\nfrom pathlib import Path\nfrom v12.test_contest import Policy,spec\nm=types.ModuleType('v12.policy');m.make=Policy;sys.modules['v12.policy']=m\nfrom v12 import contest as c\nif __name__=='__main__':\n out=Path(__file__).parent/'out'\n c.register(out,spec());r=c.run(out,workers=2)\n assert r==c.replay(out)\n print('SPAWN_OK')\n")
            r=subprocess.run([sys.executable,'-B',str(p)],cwd=c.ROOT,env=dict(os.environ,PYTHONPATH=str(c.ROOT)),capture_output=True,text=True,timeout=45)
            self.assertEqual(r.returncode,0,r.stdout+r.stderr)
            self.assertIn('SPAWN_OK',r.stdout)
    def test_lock(self):
        with TemporaryDirectory() as t,c.lock(Path(t)):
            with self.assertRaises(ValueError):
                with c.lock(Path(t)):pass

if __name__=='__main__':unittest.main()
