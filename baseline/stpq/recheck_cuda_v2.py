"""Confirmed reverse rechecks of order outliers, regressions and target points."""
import sys,json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'baseline/stpq')]
import torch,numpy as np
import bench_cuda_v2 as bench
from build_decoupled import CONFIG
from decoupled_feasibility import coverage,csv_write
from bench_decoupled import timing

@torch.no_grad()
def run():
    torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    points=list(csv.DictReader((bench.OUT/'ALL_POINTS.csv').open()));targets=list(csv.DictReader((bench.OUT/'TARGET_POINTS.csv').open()))
    chosen={};rows=[]
    for p in points:
        if float(p['order_gap'])>.05:chosen[(p['dataset'],p['batch'],p['method'],p['top_c'])]='order gap >5%'
    for p in targets:chosen[(p['dataset'],p['batch'],p['method'],p['top_c'])]='target point'
    for p in csv.DictReader((bench.OUT/'FUSION_PAIRS.csv').open()):
        if float(p['speedup'])<.98:
            for method in (p['method'],p['method'].replace('v2_','unfused_')):
                chosen[(p['dataset'],p['batch'],method,p['top_c'])]='fusion regression >2%'
    for ds in ('SIFT','GIST','LAION'):
        picks=[(k,v) for k,v in chosen.items() if k[0]==ds]
        if not picks:continue
        xn,qn,gt,cn,ln,_=bench.load_data(ds)
        x,q,c=[torch.from_numpy(np.array(z,copy=True)).cuda() for z in (xn,qn,cn)]
        labels=torch.from_numpy(np.asarray(ln,dtype=np.int64)).cuda()
        cp=bench.CACHE/'LAION_decoupled.pt' if ds=='LAION' else ROOT/'.cache/stpq/cuda_v1'/ds/'decoupled.pt'
        idx=torch.load(cp,map_location='cuda',weights_only=False)
        fp,_=bench.controls.build(x,c,labels,'fp16');rb,_=bench.controls.build(x,c,labels,'rabitq');fp['ds']=rb['ds']=ds
        def call(key):
            _,bs,m,tc=key;qq=q[:int(bs)];tc=int(tc)
            if m in ('fp16','rabitq'):return bench.controls.search(fp if m=='fp16' else rb,qq,tc)
            if m=='fp16_tiled':return bench.v2.full_search(fp,qq,tc)
            mode,l,r=m.split('_');lk=int(l[1:]);r=int(r[1:])
            if mode=='v1':return bench.v1.search(idx,qq,tc,r,lk)
            return bench.v2.search(idx,qq,tc,r,lk,fused=mode=='v2')
        for key,_ in picks:call(key)
        for order in ('reverse','forward'):
            for key,reason in (picks[::-1] if order=='reverse' else picks):
                ts=timing(lambda:call(key));ids,_,_=call(key)
                row=dict(dataset=ds,batch=int(key[1]),method=key[2],top_c=int(key[3]),direction=order,reason=reason,
                         recall=coverage(ids.cpu().numpy(),gt[:int(key[1])]),time_s=float(np.mean(ts)),qps=int(key[1])/float(np.mean(ts)))
                rows.append(row);csv_write(bench.OUT/'RECHECK.csv',rows);print(row,flush=True)
        del x,q,c,labels,idx,fp,rb
        torch.cuda.empty_cache()
    (bench.OUT/'RECHECK_COMPLETE.json').write_text(json.dumps(dict(complete=True,points=len(rows)),indent=2))

if __name__=='__main__':run()
