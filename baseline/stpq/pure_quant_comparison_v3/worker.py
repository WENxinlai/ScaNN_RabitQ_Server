import argparse
import os
import time
import numpy as np
import torch
from .common import *
from .build import build as build_v3
from baseline.stpq.pure_quant_comparison.codec import build as build_reference,Estimator
from baseline.stpq.fixed_cuvs_partition.native import Native
from baseline.stpq.equal_bit_p06.codec import pack,unpack

def gpu(a):return torch.from_numpy(np.array(a)).cuda()

class V3Estimator:
    def __init__(self,ds,idx,labels,n,bt):
        self.ds=ds;self.idx=idx;self.labels=labels;self.bt=bt
        self.rows=torch.full((n,),-1,device='cuda',dtype=torch.long)
        self.rows[idx['mapping'][idx['originals'].long()]]=torch.arange(len(idx['mapping']),device='cuda')
    def score(self,q,db):
        i=self.idx;rows=self.rows[db];valid=rows>=0;r=rows.clamp_min(0)
        center=(q*i['centers'][self.labels[db]]).sum(1)
        full=center.clone();deployed=center.clone();lo=0
        for j,(width,bits) in enumerate(zip(DIMS[self.ds],BITS[self.ds])):
            qr=q@i['p'][:,lo:lo+width]
            decoded=i['head'][r].float() if bits==16 else (unpack(i['code'+str(j)][r],bits,width).float()-(2**bits-1)/2)*i['scale'+str(j)][r,None]
            full+=(qr*decoded).sum(1)
            active=(j<2 if self.ds=='LAION' else j==0)
            if active and self.ds!='GIST':deployed+=(qr.half().float()*decoded.half().float()).sum(1)
            else:deployed+=(qr*decoded).sum(1)
            lo+=width
        beta=i['beta_aux'][r].float()
        if self.ds!='GIST':beta=beta+i['beta_head'][r].float()
        return {name:torch.where(valid,value,0) for name,value in dict(
            primary=full+beta,reference_beta_total=full+self.bt[r].float(),
            deployed_operand_diagnostic=deployed+beta).items()}

def quality(ds,method,trial,idx,mapping,zeros,c,l,x,q,bt,dest):
    path=PAIR_CACHE/ds/'pairs.npz';ref=json.loads((OLD_OUT/'ground_truth'/ds/'RESULT.json').read_text())
    assert file_sha(path)==ref['pairs_file_sha']
    pairs=np.load(path)
    for key,sha in ref['pair_hashes'].items():assert array_sha(pairs[key])==sha
    est=V3Estimator(ds,idx,l,len(x),bt) if method=='ours' else Estimator(idx,mapping,zeros,c,l,len(x),x.shape[1],method)
    blocks=[];metrics={}
    for kind,qi,di in [('random',pairs['random_query'],pairs['random_db']),('neighbor',np.repeat(np.arange(len(q)),100),pairs['gt'].reshape(-1))]:
        sums={};count=0
        for st in range(0,len(qi),2048):
            a=gpu(qi[st:st+2048]);b=gpu(di[st:st+2048]);truth=(q[a]*x[b]).sum(1)
            scores=est.score(q[a],b) if method=='ours' else {'primary':est.score(q[a],b)[0]}
            for mode,pred in scores.items():
                assert bool(torch.isfinite(pred).all())
                ss=float((pred.double()-truth.double()).square().sum())
                sums[mode]=sums.get(mode,0.)+ss
                blocks.append(dict(trial=trial,kind=kind,estimator=mode,start=st,count=len(a),squared_error_sum=ss))
            count+=len(a)
        for mode,ss in sums.items():metrics[kind+'_rmse'+('' if mode=='primary' else '_'+mode)]=(ss/count)**.5
    if len(zeros):
        testq=q[:1].expand(len(zeros),-1)
        scores=est.score(testq,zeros) if method=='ours' else {'primary':est.score(testq,zeros)[0]}
        assert all(bool((s==0).all()) for s in scores.values())
    csv_write(dest/f'ERROR_BLOCKS_{trial}.csv',blocks)
    return metrics

def inventory(idx,mapping,zeros):
    if isinstance(idx,Native):rows=idx.inventory()
    else:
        rows=[dict(name=k,pointer=int(v.untyped_storage().data_ptr()),bytes=v.untyped_storage().nbytes(),kind='index')
              for k,v in idx.items() if isinstance(v,torch.Tensor) and v.is_cuda]
    rows += [dict(name=k,pointer=int(v.untyped_storage().data_ptr()),bytes=v.untyped_storage().nbytes(),kind='index') for k,v in [('mapping',mapping),('zeros',zeros)]]
    seen=set();out=[]
    for row in rows:
        if row['bytes'] and row['pointer'] not in seen:out.append(row);seen.add(row['pointer'])
    return out

@torch.no_grad()
def smoke():
    configure();checks=[]
    for b in [4,7,8,10]:
        for d in [1,7,16,32,128,256,352]:
            u=torch.randint(2**b,(13,d),device='cuda',dtype=torch.int16)
            assert torch.equal(u,unpack(pack(u,b),b,d));checks.append(dict(bits=b,dimension=d,pass_pack=True))
    dump(OUT/'setup/CORRECTNESS.json',dict(status='pass',checks=checks,tf32=False,fp16_reduced_precision_reduction=False))

@torch.no_grad()
def run(ds,method):
    configure();calibration=constants();base,query,gt=inputs(ds);cc,ll,hashes=partition(ds)
    dest=OUT/'runs'/ds/method;dest.mkdir(parents=True,exist_ok=True)
    ih={k:array_sha(a) for k,a in zip(['base','query','gt'],[base,query,gt])}
    pairref=json.loads((OLD_OUT/'ground_truth'/ds/'RESULT.json').read_text())
    dump(dest/'INPUTS.json',dict(dataset=ds,method=NAMES[method],shape=list(base.shape),input_sha256=ih,**hashes,
         pairs_file_sha=pairref['pairs_file_sha'],pair_hashes=pairref['pair_hashes'],calibration_sha=file_sha(LOCK_PATH),
         gpu_name=torch.cuda.get_device_name(),pid=os.getpid(),source_sha256=own_sources()))
    x=gpu(base);c=gpu(cc);l=gpu(ll).long();trials=[];windows=[];invrows=[]
    for trial in [-1,0,1,2]:
        clean();torch.cuda.reset_peak_memory_stats();before=torch.cuda.memory_allocated()
        start=time.monotonic()
        if method=='ours':idx,mapping,zeros,times,extra=build_v3(x,c,l,ds,calibration)
        else:
            idx,mapping,zeros,times=build_reference(x,c,l,method,0);extra={}
        torch.cuda.synchronize();end=time.monotonic();peak=torch.cuda.max_memory_allocated()
        print('build',ds,method,trial,times,flush=True)
        window=dict(trial=trial,start_monotonic=start,end_monotonic=end,pid=os.getpid())
        if trial>=0:windows.append(window);dump(dest/'WINDOWS.json',windows)
        inv=inventory(idx,mapping,zeros);resident=sum(v['bytes'] for v in inv if v['kind']=='index')
        bt=None
        if method=='ours':
            assert resident==RESIDENT[ds],(resident,RESIDENT[ds])
            assert resident<=CAP[ds]*2**20
            orth=float((idx['p'].double().T@idx['p'].double()-torch.eye(x.shape[1],device='cuda')).abs().max())
            assert orth<1e-5,orth
            bt=extra.pop('reference_beta_total_unsorted')[idx['originals'].long()]
            bd=extra.pop('beta_delta_unsorted')[idx['originals'].long()]
            bias=idx['beta_head'].float()+bd.float()-bt.float()
            ev=extra.pop('pca_eigenvalues')
            audit=dict(**extra,orthogonality_max_error=orth,pstar_sha256=array_sha(idx['p'].cpu().numpy()),
                eigenvalues_sha256=array_sha(ev.cpu().numpy()),beta_delta_vs_direct_max_abs=float(bias.abs().max()),
                beta_delta_vs_direct_rmse=float(bias.double().square().mean().sqrt()),resident_bytes=resident,
                all_models_fresh=True,model_cache_reads=False,query_used_in_build=False)
            dump(dest/f'BUILD_AUDIT_{trial}.json',audit);del bd,bias,ev
        elif isinstance(idx,Native):assert torch.equal(idx.labels().long(),l[mapping])
        assert len(zeros)==(10 if ds=='GIST' else 0)
        if trial>=0:
            invrows.extend(dict(trial=trial,**v) for v in inv);csv_write(dest/'INVENTORY.csv',invrows)
            q=gpu(query);metrics=quality(ds,method,trial,idx,mapping,zeros,c,l,x,q,bt,dest)
            trials.append(dict(dataset=ds,method=NAMES[method],method_key=method,**window,**times,**metrics,
                resident_mib=resident/2**20,torch_active_peak_mib=peak/2**20,torch_active_before_mib=before/2**20,
                retained_workspace_mib=sum(v['bytes'] for v in inv if v['kind']!='index')/2**20,zero_rows=len(zeros)))
            csv_write(dest/'TRIALS.csv',trials);del q
            print('quality',ds,method,trial,metrics,flush=True)
        if isinstance(idx,Native):idx.close()
        del idx,mapping,zeros,extra,bt;clean()
    dump(dest/'RESULT.json',dict(status='complete',dataset=ds,method=method,formal_builds=3,warmups=1,**hashes))

if __name__=='__main__':
    os.sched_setaffinity(0,set(range(16,24)))
    p=argparse.ArgumentParser();p.add_argument('job',choices=['smoke','benchmark']);p.add_argument('ds',nargs='?');p.add_argument('method',nargs='?');a=p.parse_args()
    if a.job=='smoke':smoke()
    else:run(a.ds,a.method)
