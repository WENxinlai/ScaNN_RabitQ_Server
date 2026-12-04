"""Small independent checks of the Phase 0 metric definitions (CPU only)."""
import unittest
import numpy as np
import torch
from offline_feasibility import online, top, selftest

class CausalTests(unittest.TestCase):
 def test_scalar_oracle(self):self.assertEqual(selftest('cpu')['status'],'passed')
 def test_no_cross_cluster_threshold(self):
  # A second cluster starts with an empty local top-k even if another cluster scored 100.
  scores=torch.arange(32,dtype=torch.float32)[None]/100
  _,_,keep=online(scores,scores[None]+.01,torch.ones_like(scores,dtype=torch.bool))
  self.assertTrue(bool(keep[0,0,:16].all()))
 def test_fewer_than_k_candidates(self):
  s=torch.tensor([[1.,2.,3.]])
  values,ids=top(s)
  self.assertEqual(values.shape,(1,10));self.assertTrue(torch.isneginf(values[0,3:]).all())
  b,i,k=online(s,s[None]+1,torch.ones_like(s,dtype=torch.bool))
  self.assertTrue(torch.equal(b[0],values))
 def test_union_and_partial_tiles(self):
  # 33 queries, 17 candidates => 2 groups, 4 candidate tiles, 34 group-candidates.
  mask=np.zeros((1,33,17),bool);mask[0,0,0]=True;mask[0,32,16]=True
  union=np.pad(mask,((0,0),(0,31),(0,0))).reshape(1,2,32,17).any(2)
  tiles=np.pad(union,((0,0),(0,0),(0,15))).reshape(1,2,2,16).any(-1)
  self.assertEqual(union.sum(),2);self.assertEqual((~tiles).sum(),2)
  self.assertEqual(mask.sum()/mask.size,2/(33*17))
 def test_fixed_threshold_equal_retained(self):
  tau=.85;ub=np.array([.84,.85,.86]);np.testing.assert_array_equal(ub>=tau,[False,True,True])

if __name__=='__main__':unittest.main()
