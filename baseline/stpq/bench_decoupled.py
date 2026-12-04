"""Confirmed CUDA-v1 evaluation. All GPU work stays in an isolated process."""
import argparse,csv,gc,hashlib,json,os,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT)]
import numpy as np
import torch
from build_decoupled import data,build,resident,CONFIG
from decoupled import search,extension
from decoupled_feasibility import local_scan,merge,rerank,coverage,csv_write
from offline_feasibility import dump,sha
import baselines_cuda
OUT=ROOT/'V100/stpq/cuda_v1';TCS=[16,24,32,48,64,96,128]

def progress(out,stage,**kwargs):
    dump(out/'PROGRESS.json',dict(stage=stage,time=time.time(),pid=os.getpid(),**kwargs));print(stage,kwargs,flush=True)

def source_lock():
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.cu'))+list(HERE.glob('*.cpp'))
    paths += [ROOT/f for f in ('scann_indexing.py','gemini_quantize.py','integration_copy.py')]
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

@torch.no_grad()
def quality(idx,q,gt,labels,ds,out,r):
    """Full PyTorch local-head oracle, then independent full-vector reranking."""
    progress(out,'quality_reference_head')
    n=len(labels);nq=len(q);dh=idx['dh'];d=q.shape[1];qr=(q@idx['p']).half();cs=q@idx['centers'].T
    cl=cs.topk(64,dim=1).indices.cpu().numpy();ranks=np.full((len(idx['centers']),nq),64,np.int16)
    for j in range(64):ranks[cl[:,j],np.arange(nq)]=j
    order=idx['originals'].long();on=order.cpu().numpy();offset=idx['offsets'].cpu().numpy()
    head=torch.empty_like(idx['head']);head[order]=idx['head']
    # v2 used local128; R=64 can safely use local64 for the globalTop64 control.
    ls,li=local_scan(head,qr[:,:dh],on,offset,ranks,r,cs,progress=lambda c:print('reference cluster',c,flush=True))
    del head
    representation=torch.empty((n,d),device='cuda',dtype=torch.half)
    for st in range(0,n,16384):
        tail=(idx['tail'][st:st+16384].float()*idx['scales'][st:st+16384].float().repeat_interleave(32,dim=1)).half()
        representation[order[st:st+16384]]=torch.cat([idx['head'][st:st+16384],tail],1)
    rows=[];ok=True
    for tc in (32,48,64):
        for lk in (16,32,r):
            ci=merge(ls,li,tc,lk,r)
            ref=rerank(ci,qr,representation,labels,cs)
            ids,score,extra=search(idx,q,tc,r,lk,details=True)
            actual=ids.cpu().numpy();rec=coverage(actual,gt);rr=coverage(ref,gt)
            hc=idx['originals'][extra['candidates'].long()].cpu().numpy()
            row=dict(top_c=tc,local_k=lk,recall=rec,torch_recall=rr,recall_delta=rec-rr,
                     final_id_set_equal_fraction=float((np.sort(actual,1)==np.sort(ref,1)).all(1).mean()),
                     shortlist_set_equal_fraction=float((np.sort(hc,1)==np.sort(ci,1)).all(1).mean()),
                     head_coverage=coverage(hc,gt))
            # Independent decoded full-vector FP32 scoring on the returned CUDA shortlist.
            out_ref=rerank(hc,qr,representation,labels,cs)
            row['same_shortlist_recall']=coverage(out_ref,gt)
            row['same_shortlist_id_equal_fraction']=float((np.sort(actual,1)==np.sort(out_ref,1)).all(1).mean())
            rows.append(row);print('quality',row,flush=True)
            # User's strict recall parity gate, allow ID substitutions only when Recall unchanged.
            ok &= abs(rec-rr)<1e-12
            del extra
    del ls,li,representation
    historical=[]
    job=ds if ds=='SIFT' else ds+'_ID'
    path=ROOT/'V100/stpq/decoupled_v2'/job/'ALL_POINTS.csv'
    if path.exists():
        for v in csv.DictReader(path.open()):
            # Field names inspected separately; v2 comparison recorded by matching fields below.
            if v.get('projection')=='residual_moment_v1' and int(v['D_head'])==dh and int(v['tail_bits'])==8 and int(v['R'])==r:
                historical.append(v)
                actual=next(row for row in rows if row['top_c']==int(v['top_c']) and row['local_k']==r)
                ok &= abs(actual['recall']-float(v['final_recall']))<1e-12
    dump(out/'QUALITY.json',dict(passed=bool(ok),rows=rows,historical=historical,
         gate='CUDA Recall equals independent PyTorch full-dimension reranking at same LOCAL_K; FP32 score order may change tied IDs'))
    if not ok:raise RuntimeError('CUDA/PyTorch recall parity gate failed; formal timing not started')

@torch.no_grad()
def timing(fn):
    for _ in range(2):fn()
    torch.cuda.synchronize();trials=[]
    for group in range(3):
        torch.cuda.synchronize();t=time.perf_counter()
        for _ in range(3):result=fn()
        torch.cuda.synchronize();trials.append((time.perf_counter()-t)/3)
    return trials

@torch.no_grad()
def run(a):
    out=OUT/a.dataset;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    sources=source_lock();progress(out,'loading')
    xn,qn,gt,cn,ln,manifest=data(a.dataset)
    x,q,c=[torch.from_numpy(np.array(v,copy=True)).cuda() for v in (xn,qn,cn)];labels=torch.from_numpy(np.array(ln,dtype=np.int64)).cuda()
    dh,r=CONFIG[a.dataset];manifest.update(base_sha256=sha(xn),query_sha256=sha(qn),centers_sha256=sha(cn),labels_sha256=sha(ln),gt_sha256=sha(gt),gpu=torch.cuda.get_device_name(),gpu_id=os.getenv('CUDA_VISIBLE_DEVICES'),sources=sources)
    dump(out/'MANIFEST.json',manifest)
    extension();progress(out,'building_decoupled')
    idx,prep=build(x,c,labels,dh)
    job=a.dataset if a.dataset=='SIFT' else a.dataset+'_ID'
    pca_ref=json.loads((ROOT/'V100/stpq/decoupled_v2'/job/'PCA_residual_moment_v1.json').read_text())
    rotation_sha=sha(idx['p'].cpu().numpy());assert rotation_sha==pca_ref['rotation_sha256'],'PCA must match v2'
    dump(out/'INDEX.json',dict(preparation=prep,resident_bytes=resident(idx),total_resident_bytes=sum(resident(idx).values()),rotation_sha256=rotation_sha,head_dim=dh,R=r))
    # Cache the new layout for continuation; no dataset or cache uploaded to git.
    cp=ROOT/'.cache/stpq/cuda_v1'/a.dataset;cp.mkdir(parents=True,exist_ok=True)
    torch.save({k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in idx.items()},cp/'decoupled.pt')
    quality(idx,q,gt,labels,a.dataset,out,r)
    progress(out,'building_controls')
    fp,fp_prep=baselines_cuda.build(x,c,labels,'fp16');fp['ds']=a.dataset
    rb,rb_prep=baselines_cuda.build(x,c,labels,'rabitq');rb['ds']=a.dataset
    dump(out/'CONTROL_INDEX.json',{name:dict(preparation_s=seconds,resident_bytes=resident(ii),total_resident_bytes=sum(resident(ii).values())) for name,ii,seconds in [('fp16',fp,fp_prep),('rabitq',rb,rb_prep)]})
    batches=[1000,10000] if a.dataset=='SIFT' else [len(q)]
    rows=[];stage=[]
    for batch in batches:
        qq=q[:batch];gg=gt[:batch];methods=['fp16','rabitq','decoupled16','decoupled32','decoupled'+str(r)]
        def call(method,tc):
            if method in ('fp16','rabitq'):return baselines_cuda.search(fp if method=='fp16' else rb,qq,tc)
            return search(idx,qq,tc,r,int(method.removeprefix('decoupled')))
        # Initialize all JIT/control paths before formal work.
        for method in methods:call(method,16)
        torch.cuda.synchronize();progress(out,'formal',batch=batch)
        for direction in ('forward','reverse'):
            for tc in (TCS if direction=='forward' else TCS[::-1]):
                for method in (methods if direction=='forward' else methods[::-1]):
                    trials=timing(lambda:call(method,tc));ids,_,_=call(method,tc)
                    rec=coverage(ids.cpu().numpy(),gg)
                    row=dict(dataset=a.dataset,batch=batch,method=method,top_c=tc,direction=direction,recall=rec,
                         time_s=float(np.mean(trials)),qps=batch/float(np.mean(trials)),trial0_s=trials[0],trial1_s=trials[1],trial2_s=trials[2])
                    rows.append(row);csv_write(out/'POINTS.csv',rows);print('timing',row,flush=True)
        # Instrumentation is separate from official wall time.
        for tc in (32,64,128):
            for lk in (16,32,r):
                _,_,ex=search(idx,qq,tc,r,lk,diagnose=True)
                stage.append(dict(batch=batch,top_c=tc,local_k=lk,**ex['ms']))
        csv_write(out/'STAGES.csv',stage)
    assert sources==source_lock(),'sources changed during run'
    progress(out,'complete',points=len(rows),quality_passed=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True,choices=list(CONFIG));a=ap.parse_args()
    try:run(a)
    except Exception as e:
        progress(OUT/a.dataset,'failed',error=repr(e));raise
