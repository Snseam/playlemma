import unittest
from unittest.mock import Mock

from benchmarks.backend.arena import Observer
from benchmarks.backend.test_ranking import Control


class ObserverTests(unittest.TestCase):
    def test_only_reduce_the_captured_integer_rows(self):
        observer = Observer(Control())
        rows = observer.capture([([3, -2], [1, -1]), ([9, 2], [1, 1])])
        self.assertEqual(observer.reduce([3, -2]), 1)
        self.assertEqual(observer.reduce((w * x for w, x in zip((0.1, 0.4), rows[0][0]))), -0.5)
        self.assertEqual(observer.calls, 0)
        self.assertEqual(observer.reduce(rows[0][0]), 1)
        self.assertEqual(observer.reduce(rows[1][1]), 2)
        self.assertEqual((observer.calls, observer.cells, observer.sums), (1, 8, 2))
        observer.verify()
        self.assertEqual(observer.records, [])

    def test_unobserved_sums_are_also_verified(self):
        observer = Observer(Control())
        rows = observer.capture([([2], [1]), ([-3], [-1])])
        observer.cpu.solve_batch = Mock(
            return_value=[Mock(numerators=(2, -3)), Mock(numerators=(1, 1))]
        )
        self.assertEqual(observer.reduce(rows[0][0]), 2)
        with self.assertRaisesRegex(ValueError, "continuation sum"):
            observer.verify()
