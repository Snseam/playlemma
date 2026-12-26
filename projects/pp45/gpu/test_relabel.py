"""CPU tests for shared-world labels, holdout integrity and checkpoint recovery."""
from __future__ import annotations
import array
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from compact.nine import Continuation
from . import relabel
from .rollouts import Rollouts,build,ROOT


class RelabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        library=ROOT/'cache'/'rollouts-cpu.so'
        if not library.exists():build(cpu=True)
        cls.runner=Rollouts(library=library)
        cls.cfg=dict(root_file='v8-6.bin',worlds=4,top=5,extra=2,exploration=.14)

    def test_prepared_worlds_and_features(self):
        groups=[]
        for seed in range(relabel.START,relabel.START+6):groups.extend(relabel.prepare((seed,self.cfg)))
        self.assertGreater(len(groups),5)
        reference=Continuation('small-5.bin','light.so')
        got=list(relabel.labels(groups,self.runner))
        self.assertEqual(len(got),len(groups))
        for item,(blob,stats,meta) in zip(groups,got,strict=True):
            seed,v,ids,q,features,hands=item
            sub=replace(v,actions=tuple(v.actions[i] for i in ids))
            expected=reference.infer(sub,hands,len(ids))[1]
            a=array.array('f');a.frombytes(blob)
            self.assertEqual(meta['seed'],seed)
            self.assertEqual(len(a),len(ids)*391)
            self.assertEqual(stats['trajectories'],len(ids)*len(hands))
            for i in range(len(ids)):
                row=a[i*391:(i+1)*391]
                self.assertEqual((row[0],row[4],row[5],row[6]),(len(ids),len(v.hand),bool(v.history),i))
                self.assertAlmostEqual(row[2],sum(expected[i][0])/len(hands),places=5)
                self.assertAlmostEqual(row[3],sum(expected[i][1])/len(hands),places=6)
                self.assertEqual(row[7:].tobytes(),features[i*1536:(i+1)*1536])
            # Repeated evaluation has one common hypothesis list per position.
            self.assertEqual(self.runner.evaluate([(v,ids,hands)])[0],
                             {ids[i]:(list(expected[i][0]),list(expected[i][1])) for i in range(len(ids))})

    def test_dataset_holdout_and_resume(self):
        options=dict(deals=12,worlds=4,top=5,extra=2,workers=1,batch_deals=4,cpu=True)
        with tempfile.TemporaryDirectory(prefix='pp45-label-test-') as tmp:
            base=Path(tmp)/'clean';recovered=Path(tmp)/'recovered'
            expected=relabel.run(base,**options)
            self.assertEqual(relabel.run(base,resume=True,**options),expected)
            with self.assertRaises(ValueError):relabel.run(base,**options)
            original=relabel.labels
            calls=0
            def interrupt(items,runner):
                nonlocal calls
                calls+=1
                if calls==2:
                    # A partial uncommitted write must be truncated on resume.
                    for row in original(items[:1],runner):yield row
                    raise RuntimeError('Simulated stopped process')
                yield from original(items,runner)
            with patch.object(relabel,'labels',interrupt):
                with self.assertRaisesRegex(RuntimeError,'Simulated stopped process'):
                    relabel.run(recovered,**options)
            actual=relabel.run(recovered,resume=True,**options)
            self.assertEqual(actual['sha256'],expected['sha256'])
            self.assertEqual(actual['all'],expected['all'])
            self.assertEqual((recovered/'groups.jsonl').read_bytes(),(base/'groups.jsonl').read_bytes())
            rows=[json.loads(s) for s in (base/'groups.jsonl').read_text().splitlines()]
            seeds=defaultdict(set)
            for row in rows:seeds[row['split']].add(row['seed'])
            self.assertFalse(seeds['train']&seeds['validation'])
            train_rows=sum(r['rows'] for r in rows if r['split']=='train')
            self.assertEqual(train_rows,expected['split_row'])
            self.assertEqual((base/'search.bin').stat().st_size,expected['rows']*391*4)
            with self.assertRaisesRegex(ValueError,'plan changed'):
                relabel.run(base,resume=True,**(options|dict(worlds=8)))

    def test_bad_sizes(self):
        with tempfile.TemporaryDirectory() as d:
            for kwargs in [dict(deals=1),dict(worlds=0),dict(train_fraction=1),dict(exploration=-1)]:
                with self.assertRaises(ValueError):relabel.run(Path(d)/'data',cpu=True,**kwargs)


if __name__=='__main__':unittest.main()
