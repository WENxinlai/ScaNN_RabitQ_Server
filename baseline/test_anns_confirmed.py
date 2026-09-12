"""Small semantic checks for the external-query benchmark."""
import unittest
from unittest.mock import patch
import numpy as np
from benchmark_anns_confirmed import recall, refine_grid, measure


class Checks(unittest.TestCase):
    def test_timing_is_two_warmups_then_three_groups_of_three(self):
        calls=[]; syncs=[]
        def fn():
            calls.append(1)
            return len(calls)
        with patch('benchmark_anns_confirmed.time.perf_counter',side_effect=[0,3,10,16,20,29]):
            result,groups=measure(fn,lambda:syncs.append(1))
        self.assertEqual(result,11)
        self.assertEqual(groups,[1.,2.,3.])
        self.assertEqual(len(syncs),7)

    def test_external_query_ids_are_not_self_filtered(self):
        gt=np.arange(20).reshape(2,10)
        result=recall(gt.copy(),gt,100)
        self.assertTrue(result['valid'])
        self.assertEqual(result['recall_at_10'],1.)
        duplicate=gt.copy(); duplicate[0,1]=0
        result=recall(duplicate,gt,100)
        self.assertFalse(result['valid'])
        self.assertAlmostEqual(result['recall_at_10'],.95)

    def test_refinement_keeps_build_independent_and_fills_bracket(self):
        rows=[dict(valid=True,recall_at_10=r,qps=100,
                   params=dict(tau_query=.6,max_iterations=i)) for i,r in [(8,.7),(16,.96)]]
        self.assertIn(dict(tau_query=.6,max_iterations=12),refine_grid('ggnn',rows))


if __name__=='__main__':
    unittest.main()
