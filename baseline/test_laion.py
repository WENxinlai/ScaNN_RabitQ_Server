"""CPU checks for LAION loading, exact GT merging and adaptive budget coverage."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from benchmark_similarity_join import load_base, normalize
from laion_protocol import exact_topk, search_budgets


class LaionChecks(unittest.TestCase):
    def test_npy_prefix_conversion_keeps_source(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.npy'; x=np.arange(60,dtype=np.float16).reshape(12,5)
            np.save(p,x); before=p.read_bytes()
            actual=load_base(p,7)
            np.testing.assert_array_equal(actual,x[:7].astype(np.float32))
            self.assertEqual(actual.dtype,np.float32); self.assertEqual(before,p.read_bytes())
            for bad in [np.zeros((2,5),np.float32),np.full((2,5),np.nan,np.float32)]:
                with self.assertRaises(ValueError): normalize(bad)

    def test_blocked_exact_matches_full_matrix_with_tail_blocks(self):
        rng=np.random.default_rng(71)
        for dtype in [torch.float32,torch.float64]:
            x=torch.tensor(rng.normal(size=(113,19)),dtype=dtype)
            q=torch.tensor(rng.normal(size=(17,19)),dtype=dtype)
            expected_v,expected_i=(q@x.T).topk(10,dim=1)
            for base_tile in [7,23]:
                ids,vals=exact_topk(x,q,10,query_tile=6,base_tile=base_tile)
                np.testing.assert_array_equal(ids,expected_i.numpy())
                np.testing.assert_allclose(vals,expected_v.numpy(),rtol=1e-5,atol=1e-5)

    def test_extended_grids_and_no_duplicates(self):
        for method in ['ours','cagra','ggnn']:
            rows=[]; params=[]
            for p,stage in search_budgets(method,rows):
                params.append(p)
                rows.append(dict(params=p,valid=True,recall_at_10=.7,qps=10))
            keys=[tuple(sorted(p.items())) for p in params]
            self.assertEqual(len(keys),len(set(keys)))
            if method=='ours': self.assertIn(dict(top_c=2000),params)
            if method=='cagra': self.assertIn(dict(itopk_size=1024,max_iterations=1,search_width=1),params)
            if method=='ggnn': self.assertIn(dict(tau_query=2.,max_iterations=8000),params)

    def test_ours_refinement_uses_measured_brackets(self):
        rows=[]; stages=[]
        for p,stage in search_budgets('ours',rows):
            stages.append(stage)
            rows.append(dict(params=p,valid=True,recall_at_10=min(1,p['top_c']/100),qps=10))
        self.assertIn('refine1',stages)

if __name__=='__main__': unittest.main()
