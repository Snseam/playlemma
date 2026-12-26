import unittest,sys,tempfile,json,fcntl
from pathlib import Path
from .pipeline import parallel
from .fleet_train import unpack
from .cuda_arena import pack_batch
from .features import encode
from pp45.engine import deal
from pp45.player import View
import numpy as np

class PipelineTests(unittest.TestCase):
    def test_check_concurrent_processes_and_exit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            cmd="from pathlib import Path; import time,sys; Path(sys.argv[1]).touch(); t=time.time();\nwhile not Path(sys.argv[2]).exists():\n if time.time()-t>5: raise RuntimeError('peer did not start')\n time.sleep(.01)"
            r=parallel({a:[sys.executable,'-B','-c',cmd,a,b] for a,b in [('x','y'),('y','x')]},root)
            self.assertEqual({x['exit'] for x in r.values()},{0})
            with self.assertRaisesRegex(RuntimeError,'Failed producer'):
                parallel({'bad':[sys.executable,'-B','-c','raise SystemExit(9)']},root,'failed')
            with (root/'gpu_data/pipeline/stage.lock').open('a+') as file:
                fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError,'already running'):
                    parallel({'abc':['false']},root)
    def test_producer_builds_before_fanout(self):
        from unittest.mock import patch
        from . import pipeline
        events=[]
        with patch.object(sys,'argv',['v10.pipeline','producer']), \
             patch('v10.generate.build',side_effect=lambda:events.append('generator')), \
             patch('v10.features.build',side_effect=lambda:events.append('encoder')), \
             patch.object(pipeline,'parallel',side_effect=lambda tasks,**kw:events.append(set(tasks))), \
             patch.object(pipeline.shutil,'copyfile'):
            pipeline.main()
        self.assertEqual(events,['generator','encoder',{'canonical','validation','first'}])

    def test_untrusted_training_archive_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'incorrect.tar.zst';p.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError,'unrecognized'):
                unpack(p,Path(d)/'target')
            self.assertFalse((Path(d)/'target').exists())
    def test_exact_variable_length_batch(self):
        s=deal(399500001);views=[]
        for _ in range(5):
            views.append(View.from_state(s));s=s.play(s.actions()[0])
        r,h,n,g,a=pack_batch(views)
        for i,v in enumerate(views):
            rr,hh,gg,aa=encode(v)
            self.assertEqual(n[i],len(hh))
            for x,y in [(r[i],rr),(h[i,:n[i]],hh),(g[i],gg),(a[i,:len(aa)],aa)]:np.testing.assert_array_equal(x,y)
            self.assertFalse(h[i,n[i]:].any() or a[i,len(aa):].any())
