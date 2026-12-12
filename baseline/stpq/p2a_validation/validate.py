"""Query-visible validation starts ONLY after immutable spectra-only selection."""
import argparse
import csv
import gc
import importlib.util
import json
import numpy as np
import torch
from .common import *
from baseline.stpq.equal_bit_p06 import common as p06
from baseline.stpq.equal_bit_p06b import common as p06b
from baseline.stpq.equal_bit_p06b.worker import beta_head
from baseline.stpq.equal_bit_p06b.scanner import Scanner,merge
from baseline.stpq.equal_bit_p06.codec import decode

@torch.no_grad()
def run(ds):
    configure();path=OUT/'allocator/SELECTION_LOCK.json';lock_sha=(path.with_suffix('.sha256')).read_text().strip();assert file_sha(path)==lock_sha
    locked=json.loads(path.read_text());dest=OUT/'offline'/ds;dest.mkdir(parents=True,exist_ok=True)
    assert locked['default_eta']==.70 and not locked['query_or_gt_access']
    selections=[r for r in locked['selections'] if r['dataset']==ds and r['status']=='selected']
    configs={tuple(r['dims']+r['bits']):r for r in selections}
    oldrows=list(csv.DictReader((p06b.OUT/'RECALL_RESULTS.csv').open()));results=[];ctx=None;scanner=None;tc,r,lk=BUDGET[ds]
    for key,selected in configs.items():
        dims=selected['dims'];bits=selected['bits']
        old=next((v for v in oldrows if v['dataset']==ds and json.loads(v['dims'])==dims and json.loads(v['bits'])==bits and v['beta_head_enabled']=='True' and int(v['R'])==r and int(v['local_k'])==lk and int(v['top_c'])==tc),None)
        if old is not None:
            row=dict(dataset=ds,dims=dims,bits=bits,mode=selected['mode'],top_c=tc,R=r,local_k=lk,
                resident_bytes=int(old['resident_bytes']),resident_mib=float(old['resident_mib']),neighbor_rmse=float(old['neighbor_rmse']),neighbor_rmse_ratio_vs_rabitq=float(old['neighbor_rmse_ratio_vs_rabitq']),
                stage1_recall10_in_R=float(old['stage1_recall10_in_R']),final_recall10=float(old['final_recall10']),delta_recall_pp=float(old['delta_recall_pp']),
                fp16_baseline_recall10=float(old['fp16_baseline_recall10']),origin='archived_P06b',source_sha256=file_sha(p06b.OUT/'RECALL_RESULTS.csv'))
        else:
            if ctx is None:
                spec=importlib.util.spec_from_file_location('baseline.stpq.equal_bit_p06._p2a_context',p06.HERE/'worker.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod.OUT=dest/'restored';ctx=mod.Context(ds);scanner=Scanner(ctx)
                assert json.loads((ctx.dest/'INPUTS.json').read_text())==json.loads((p06b.OUT/ds/'INPUTS.json').read_text())
            cfg=p06.make(selected['mode'],dims,bits,beta_bits=16,phase='p2a')
            _,storage16=p06.inventory(ds,cfg);cfg=dict(dataset=ds,config_id=p06.identity(cfg),**cfg,**storage16)
            quality=ctx.evaluate(cfg);parts,reps,bt=ctx.materialize(quality)
            active=1 if selected['mode']=='A' else 2;h=sum(dims[:active]);nn=len(ctx.mapping)
            head=torch.empty((nn,h),device='cuda',dtype=torch.float16)
            for j in range(active):
                for st in range(0,nn,16384):head[st:st+16384,parts[j]['lo']:parts[j]['hi']]=decode(reps[j],slice(st,st+16384)).half()
            cols=torch.cat([p['columns'] for p in parts[:active]],1);qh=torch.cat([ctx.q@p['columns'] for p in parts[:active]],1).half()
            bh=beta_head(ctx.cr,head,ctx.c.double()@cols.double(),ctx.lenc)
            scores,ids=scanner.local_scan(head,qh,bh,lk);_,ci=merge(scores,ids,lk,r);rr=scanner.rerank(parts,reps,bt,ci)
            baseline=json.loads((p06.OUT/ds/'FP16_BASELINE.json').read_text())['recall']
            assert selected['resident_bytes']==storage16['resident_bytes']+bh.numel()*bh.element_size()
            row=dict(dataset=ds,dims=dims,bits=bits,mode=selected['mode'],top_c=tc,R=r,local_k=lk,
                resident_bytes=selected['resident_bytes'],resident_mib=selected['resident_bytes']/2**20,neighbor_rmse=quality['neighbor_rmse'],neighbor_rmse_ratio_vs_rabitq=quality['neighbor_rmse_ratio_vs_rabitq'],
                stage1_recall10_in_R=rr['stage1_recall10_in_R'],final_recall10=rr['final_recall10'],delta_recall_pp=(baseline-rr['final_recall10'])*100,
                fp16_baseline_recall10=baseline,origin='single_new_offline_check',config_id=quality['config_id'],route_sha256=array_sha(scanner.clusters),
                beta_head_sha256=array_sha(bh.cpu().numpy()),beta_total_sha256=quality['beta_sha256'],**{k:rr[k] for k in ('stage1_gt_hits','final_gt_hits','gt_denominator','candidates_sha256','top10_sha256')})
            del parts,reps,bt,head,qh,bh,cols,scores,ids,ci;gc.collect();torch.cuda.empty_cache()
        assert row['resident_bytes']==selected['resident_bytes']
        results.append(row);write_csv(dest/'RESULTS.csv',results);print(json.dumps(row),flush=True)
    assert file_sha(path)==lock_sha
    dump(dest/'COMPLETE.json',dict(status='pass',unique_configs=len(configs),new_checks=sum(r['origin']=='single_new_offline_check' for r in results),selection_lock_sha256=lock_sha,sources=sources()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=DATASETS);run(p.parse_args().dataset)
