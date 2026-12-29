"""CPU regression tests. No test vectors, cuVS install or GPU needed."""
import unittest
from fractions import Fraction
from . import smq
import numpy as np

class BudgetTest(unittest.TestCase):
    def test_edges(self):
        self.assertEqual(list(smq.legal(256,6)),[(32,32,192)])
        self.assertFalse(list(smq.legal(256,'5.999999999999999999')))
        self.assertEqual(list(smq.legal(512,'39/4')),list(smq.legal(512,9.75)))
        self.assertEqual(len(list(smq.legal(512,9.75))),65)
        for d,count in [(256,7),(512,35),(768,84),(960,132),(1536,276)]:
            for b in (6,7,7.5,8,9.75,10):
                ref=[(h,m,d-h-m) for h in range(32,257,32) for m in range(32,d-h,32)
                     if (d-h-m>=2*h if b==8 else Fraction(4*d+12*h+4*m,d)<=Fraction(b))]
                self.assertEqual(ref,list(smq.legal(d,b)))
                if b==8:self.assertEqual(len(ref),count)
    def test_independent(self):
        m=dict(n=1000000,nonzero_n=1000000,d=256,nclusters=2000)
        w=smq.workload(m,[.95,.97],1000,[32,64,128,256])
        self.assertEqual(w['meta'],m)
        x=np.ones(256)
        grid=smq.space(x,w['meta'],8,smq.model())
        self.assertEqual(len(grid),7)
        self.assertEqual(smq.space(np.zeros(256),m,8,smq.model()),{})
        scores={s:(1.,[(1.,32,64)]) for s in grid}
        self.assertEqual(smq.choose(grid,scores,0)['s'],(32,32,192))
        self.assertIsNone(smq.choose(grid,{},0)['s'])
    def test_invalid(self):
        for b in [0,-1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):smq.budget(b)
if __name__=='__main__':unittest.main()
