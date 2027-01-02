"""No GPU or downloads. Uses local archived inputs only."""
import unittest
from .results import *
from .transfer import design

class TestDecisions(unittest.TestCase):
    def test_precommitted(self):
        for p,h in locked('LOCK')['files'].items():self.assertEqual(sha(ROOT/p),h)
        self.assertEqual(sum(len(reuse(d)) for d in DS),192)
        self.assertEqual(len(locked('DECISIONS')),20)
        self.assertEqual(len(design()),72)
        for z in locked('DECISIONS'):
            p=z['choices']
            self.assertEqual(p['Min-Compute']['s'],p['CM-1']['s'])
            proj=lambda k:[(r['C'],r['R']) for r in p[k]['points']]
            self.assertEqual(proj('Min-Compute'),proj('CM-1'))
    def test_no_mix(self):
        # At low target A is fastest, at high target B, minimax chooses C.
        z=state('DEEP256');z['pool']=[[32,160,64],[64,64,128],[32,96,128]]
        z['static']=[32,128,96];z['choices']={}
        z['metrics']=[dict(s=s,bytes=10) for s in z['pool']]
        data=[dict(s=s,median=cost,C=64,R=32+j*32,recall=g)
              for s,pair in zip(z['pool'],[(1,10),(4,5),(2,6)])
              for j,(g,cost) in enumerate(zip([.95,.97],pair))]
        self.assertEqual(choose(z,data)['oracle'],tuple(z['pool'][2]))
        self.assertIsNone(choose(z,[])['oracle'])
    def test_ratio(self):
        point0=dict(raw=np.arange(1,37).reshape(12,3),recall=.95)
        self.assertEqual(ratio(point0,point0,.95),(1.,1.,1.))
        self.assertEqual(ratio(point0,point0,.97),(None,)*3)
        self.assertEqual(ratio(None,point0,.95),(None,)*3)
    def test_ties(self):
        self.assertIsNone(rho([1,1],[1,2]))
        self.assertAlmostEqual(rho([1,1,3],[3,3,1]),-1)
        self.assertEqual(ranks([1,1,3]).tolist(),[1.5,1.5,3])
    def test_heldout_models(self):
        data=read(P7/'DEVICE_MODEL.json')['micro']
        self.assertEqual(fit(data),locked('MODELS'))

if __name__=='__main__':unittest.main()
