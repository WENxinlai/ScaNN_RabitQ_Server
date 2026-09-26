"""Check maximizing both QPS and Recall, including real archived runs."""
import json
import unittest
from pathlib import Path
from draw_bang import frontier
from draw_bang_capacity import pareto

ROOT=Path(__file__).resolve().parents[1]

def coordinates(ps):
    return {(p['recall_at_10'],p['qps']) for p in ps}

def oracle(ps):
    pairs=coordinates(p for p in ps if p.get('valid',True))
    return {(r,q) for r,q in pairs if not any(r2>=r and q2>=q and (r2>r or q2>q) for r2,q2 in pairs)}

class FrontierTests(unittest.TestCase):
    def test_tradeoffs_ties_invalid_and_dominated(self):
        pairs=[(.85,100),(.90,80),(.95,60),(.95,50),(.95,60),(.89,80)]
        rows=[dict(recall_at_10=r,qps=q) for r,q in pairs]
        rows.append(dict(recall_at_10=1.,qps=1000,valid=False))
        for f in (frontier,pareto):
            self.assertEqual(coordinates(f(rows)),{(.85,100),(.90,80),(.95,60)})
            self.assertEqual(len(f(rows)),3)
            self.assertEqual(f([]),[])
    def test_all_archived_measurements(self):
        for folder in ('anns_bang','anns_bang_capacity'):
            for name in ('SIFT','T2I','LAION'):
                path=ROOT/f'V100/{folder}/{name}.json'
                if not path.exists(): continue
                d=json.loads(path.read_text())
                for batch in (1000,10000):
                    ps=[p for p in d['measurements'] if p['batch_size']==batch]
                    for f in (frontier,pareto):
                        out=f(ps)
                        self.assertEqual(coordinates(out),oracle(ps))
                        self.assertEqual(out,sorted(out,key=lambda p:p['recall_at_10']))
                        self.assertEqual(max(p['recall_at_10'] for p in out),max(p['recall_at_10'] for p in ps))
                        self.assertGreaterEqual(len(out),2)

if __name__=='__main__':unittest.main()
