import tempfile
import unittest
from pathlib import Path

from baseline.e2e_dedup.metrics import decision_metrics, pareto_frontier, load_raw_csv


class MetricTests(unittest.TestCase):
    def test_strict_dominance_and_ties(self):
        points = [(0.9, 100), (0.9, 90), (0.95, 100), (0.95, 100), (0.99, 80), (0.8, 200)]
        rows = [dict(id=i, duplicate_recall=r, qps=q) for i, (r, q) in enumerate(points)]
        self.assertEqual([r['id'] for r in pareto_frontier(rows)], [5, 2, 3, 4])
        # Clipping the x-axis is done only after computing the whole frontier.
        self.assertEqual([r['id'] for r in pareto_frontier(rows) if r['duplicate_recall'] >= .9], [2, 3, 4])

    def test_decisions(self):
        m = decision_metrics([True, False, True, False], [True, True, False, False])
        self.assertEqual((m['tp'], m['fp'], m['fn'], m['tn']), (1, 1, 1, 1))
        self.assertEqual(m['duplicate_recall'], .5)
        self.assertEqual(m['agreement'], .5)
        self.assertIsNone(decision_metrics([False], [False])['duplicate_recall'])

    def test_source_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root/'run'; raw.mkdir()
            good = raw/'RAW.csv'; good.write_text('duplicate_recall,qps\n.95,100\n')
            self.assertEqual(len(load_raw_csv(good, raw)[0]), 1)
            bad = root/'polished'; bad.mkdir()
            other = bad/'RAW.csv'; other.write_text(good.read_text())
            link = raw/'linked.csv'; link.symlink_to(other)
            with self.assertRaises(ValueError):
                load_raw_csv(link, raw)


if __name__ == '__main__':
    unittest.main()
