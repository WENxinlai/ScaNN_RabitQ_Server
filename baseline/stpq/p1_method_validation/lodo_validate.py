"""Independent held-out quality run after the isolated LODO selection lock."""
import time,torch
from .common import *
from .data import Context,inventory
from .evaluate import metrics,hit_counts
from .api import search
from baseline.stpq.equal_bit_offline.common import archived
@torch.no_grad()
def run(ds):
 configure();lock();p=OUT/'p1_3/LODO_LOCK.json';assert sha(p)==p.with_suffix('.sha256').read_text().strip();locked=read(p);row=next(r for r in locked['rows'] if r['held_out']==ds);dest=OUT/'p1_3'/ds
 if row['selected'] is None:dump(dest/'LODO_INDEPENDENT_VALIDATION.json',dict(status='INFEASIBLE',selection=row,read_test=False,lock_sha256=sha(p)));return
 c=next(r for r in read(dest/'CANDIDATE_LOCK.json')['oracle'] if r['shape_id']==row['selected']);mode=read(dest/'candidates'/row['selected']/'RESULT.json')['mode'];ctx=Context(ds);before=time.time();assert before>locked['locked_at'];ctx.test();rep=ctx.materialize(c);backend='packed'
 if ds in FROZEN and c['bits']==FROZEN[ds][0] and c['dims']==FROZEN[ds][1]:backend='production_b' if c['bits'][0]!=16 else 'production_a';mode=2 if ds=='GIST' else 0
 idx=ctx.index(c,rep,mode,backend);out,_,e=search(idx,ctx.q,*BUDGET[ds],mode,details=True);h=hit_counts(out.cpu().numpy(),ctx.gt);met=metrics(ctx,rep,ctx.q,ctx.pairs);native=archived(ds,'rabitq_individual');rec=float(h.mean()/10)
 dump(dest/'LODO_INDEPENDENT_VALIDATION.json',dict(status='PASS',selection=row,lock_sha256=sha(p),test_read_started=before,read_test=True,recall=rec,**met,resident_mib=sum(inventory(idx).values())/2**20,formal_quality_pass=rec>=FP16[ds]-.002-1e-12 and met['neighbor_rmse']<=native['neighbor_rmse'],prior_oracle_quality_files_read=False))
if __name__=='__main__':
 import sys;run(sys.argv[1])
