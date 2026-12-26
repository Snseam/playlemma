import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from .parallel import split
from .games import generate

class GameShards(unittest.TestCase):
    def test_covered_once(self):
        plan=dict(start=665000001,deals=2048,batch=256,cfg={})
        for n in range(1,9):
            jobs=split(plan,n)
            seeds=[s for _,first,count,batch in jobs for s in range(first,first+count)]
            self.assertEqual(seeds,list(range(plan['start'],plan['start']+plan['deals'])))
            self.assertTrue(all(n%batch==0 for _,_,n,batch in jobs))
    def test_no_contest_seeds_or_overwrite(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(ValueError):generate(677001001,4096,4,Path(d))
            with self.assertRaises(ValueError):generate(665000001,256,4,Path(d))
            with self.assertRaises(FileExistsError):generate(665000001,2048,4,Path(d))
    def test_reject_incomplete_batch(self):
        with self.assertRaises(ValueError):split(dict(start=665000001,deals=513,batch=256,cfg={}),2)
