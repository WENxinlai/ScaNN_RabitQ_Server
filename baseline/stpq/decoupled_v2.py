"""Targeted, offline-only follow-up. Reuses v1 scan/selection/GT conventions."""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from decoupled_feasibility import local_scan, merge, rerank, coverage, csv_write, select
from offline_feasibility import ROOT, load, dump, sha

OUT=ROOT/'V100/stpq/decoupled_v2'
CACHE=ROOT/'.cache/stpq/decoupled_v2'
TCS=[32,48,64]

def quantize(tail,bits):
    assert bits in (4,8)
    n,d=tail.shape;g=(d+31)//32;limit=2**(bits-1)-1
    z=F.pad(tail,(0,g*32-d)).reshape(n,g,32)
    maxabs=z.abs().amax(-1);scale=(maxabs/limit).half()
    scale=torch.where((scale==0)&(maxabs>0),torch.full_like(scale,2**-24),scale)
    code=(z/torch.where(scale>0,scale,torch.ones_like(scale)).float()[...,None]).round().clamp(-limit,limit).to(torch.int8)
    return (code.float()*scale.float()[...,None]).half().reshape(n,-1)[:,:d],code,scale

def storage(n,d,dh,bits,k):
    groups=(d-dh+31)//32
    payload=n*(2*dh+groups*(32*bits//8+2))
    common=n*4+(k+1)*8+k*d*4
    return dict(index_bytes=payload+common+4*d*d,fp16_index_bytes=n*d*2+common,
                index_compression_ratio=(n*d*2+common)/(payload+common+4*d*d))

def covariance(z,centered=True):
    z=z.double()
    if centered:z=z-z.mean(0)
    return z.T@z/len(z)

def normalized(a):
    a=np.array(a,dtype=np.float32,copy=True)
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)

def training_queries(ds,test):
    if ds=='T2I':
        path=ROOT/'Text2Image/query.public.100K.fbin'
        shape=tuple(np.fromfile(path,'<i4',count=2))
        raw=np.memmap(path,'<f4',mode='r',offset=8,shape=shape)
    else:
        path=ROOT/'LAION/text_emb_0.npy';raw=np.load(path,mmap_mode='r')
    ids=np.arange(10000,20000)
    train=normalized(raw[ids])
    # Exclude exact normalized duplicate rows, including source dtype roundoff.
    def fingerprints(a):return [hashlib.sha256(row.tobytes()).digest() for row in np.round(a,5)]
    forbidden=set(fingerprints(test))|set(fingerprints(normalized(raw[:10000])))
    keep=np.array([key not in forbidden for key in fingerprints(train)])
    train=train[keep];ids=ids[keep]
    assert len(train)>1000 and not set(ids).intersection(range(10000))
    return train,dict(path=str(path),training_source_ids=ids.tolist(),test_source_range=[0,10000],
                      excluded_duplicate_rows=int((~keep).sum()),dedup_round_decimals=5,
                      training_sha256=sha(train),test_sha256=sha(test))

@torch.no_grad()
def exact_gt(x,q,out):
    """Fresh cosine GT. FP32 dot products, TF32 disabled; FP64 spot audit."""
    ids=[]
    for st in range(0,len(q),128):
        qq=q[st:st+128];best_s=torch.empty((len(qq),0),device=q.device);best_i=torch.empty((len(qq),0),device=q.device,dtype=torch.long)
        for xs in range(0,len(x),65536):
            s=qq@x[xs:xs+65536].T
            val,idx=s.topk(10,dim=1);idx+=xs
            best_s,best_i=select(torch.cat([best_s,val],1),torch.cat([best_i,idx],1),10)
        ids.append(best_i.cpu().numpy())
    result=np.concatenate(ids)
    # Audit a deterministic small query subset in FP64.
    audit=[]
    for qi in np.linspace(0,len(q)-1,min(8,len(q)),dtype=int):
        s=q[qi].double()@x.double().T
        idx=select(s[None],torch.arange(len(x),device=x.device)[None],10)[1].cpu().numpy()[0]
        audit.append(dict(query_id=int(qi),overlap=float(np.isin(result[qi],idx).mean())))
    dump(out/'GT_AUDIT.json',dict(precision='FP32, TF32 off',fp64_checks=audit,neighbors_sha256=sha(result)))
    np.save(CACHE/(out.name+'_gt.npy'),result)
    return result

@torch.no_grad()
def run(a):
    torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    out=OUT/a.job;out.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    def progress(stage,**kw):
        dump(out/'PROGRESS.json',dict(status='running',stage=stage,elapsed_s=time.monotonic()-started,**kw))
        print(a.job,stage,kw,flush=True)
    ds=a.job.split('_')[0];is_ood=a.job.endswith('OOD');is_id=a.job.endswith('ID')
    if ds in ('GIST','DEEP'):
        z=np.load(CACHE/f'{ds}_partition.npz');cn,ln=z['centers'],z['labels']
        xn=np.load(CACHE/f'{ds}_base.npy',mmap_mode='r');qn=np.load(CACHE/f'{ds}_query.npy')
        manifest=json.loads((CACHE/f'{ds}_manifest.json').read_text());gn=None
    else:xn,qn,gn,cn,ln,manifest=load(ds,None)
    if a.job=='LAION_ID':
        qn=normalized(np.load(ROOT/'LAION/img_emb_0.npy',mmap_mode='r')[1000000:]);gn=None
        manifest.update(query='LAION/img_emb_0.npy rows [1000000,1000448)',test_source_range=[1000000,1000448],query_sha256=sha(qn))
    qn=qn[:10000];gn=gn[:len(qn),:10] if gn is not None else None
    x,q,c=[torch.from_numpy(np.array(v,copy=True)).cuda() for v in (xn,qn,cn)];labels=torch.from_numpy(ln.astype('int64')).cuda()
    n,d=x.shape;cs=q@c.T;cl=cs.topk(64,dim=1).indices.cpu().numpy()
    ranks=np.full((len(c),len(q)),64,np.int16)
    for j in range(64):ranks[cl[:,j],np.arange(len(q))]=j
    order=np.argsort(ln,kind='stable');offset=np.r_[0,np.bincount(ln,minlength=len(c)).cumsum()]
    if gn is None:
        progress('exact_gt');gn=exact_gt(x,q,out)
    sample=np.random.default_rng(100).choice(n,100000,replace=False)
    manifest.update(job=a.job,batch=len(q),dim=d,base_sha256=sha(xn),query_sha256=sha(qn),centers_sha256=sha(cn),labels_sha256=sha(ln),pca_sample_sha256=sha(sample),
                    source_hashes={f:hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest() for f in ['decoupled_v2.py','decoupled_feasibility.py','offline_feasibility.py']},
                    gpu_id=os.getenv('CUDA_VISIBLE_DEVICES'),torch=torch.__version__,gpu=torch.cuda.get_device_name())
    dump(out/'MANIFEST.json',manifest)
    xh=x.half();qh=q.half();progress('baseline')
    bs,bi=local_scan(xh,qh,order,offset,ranks,10)
    baseline={tc:coverage(merge(bs,bi,tc,10,10),gn) for tc in TCS};del bs,bi
    residual=x[sample]-c[labels[sample]]
    projections=[]
    if is_ood:
        tq,tm=training_queries(ds,qn);dump(out/'TRAIN_TEST_SPLIT.json',tm)
        cq=covariance(torch.from_numpy(tq).cuda());cr=covariance(residual)
        projections=[('residual_moment_v1',None,covariance(residual,False)),('residual_cov',1.,cr)]
        projections += [('query_aware_cov',beta,(1-beta)*cq+beta*cr) for beta in [0.,.25,.5,.75]]
        dump(out/'COVARIANCE.json',dict(trace_query=float(cq.trace()),trace_residual=float(cr.trace()),centered=True,trace_normalized=False,
             query_definition='normalized raw independent queries',residual_definition='base minus assigned IVF center',denominator='sample count'))
        dims=[32,48,64,80] if ds=='T2I' else [64,96,128,160]
    else:
        projections=[('residual_moment_v1',None,covariance(residual,False))]
        if is_id:projections.append(('original_moment_v1',None,covariance(x[sample],False)))
        dims=[64] if ds=='SIFT' else sorted(set(d//v for v in [2,3,4,6]),reverse=True)
    del residual
    rows=[]
    for name,beta,cov in projections:
        ev,p=torch.linalg.eigh(cov);p=p.flip(1).float();ev=ev.flip(0)
        original=name.startswith('original');correction=None if original else cs
        rot=torch.empty_like(x)
        for st in range(0,n,16384):
            z=x[st:st+16384] if original else x[st:st+16384]-c[labels[st:st+16384]]
            rot[st:st+16384]=z@p
        qr=(q@p).half();rh=rot.half()
        tag=name+(f'_{beta}' if beta is not None else '')
        dump(out/f'PCA_{tag}.json',dict(projection=name,beta=beta,eigenvalues=ev.cpu().tolist(),rotation_sha256=sha(p.cpu().numpy()),orthogonality_max=float((p.T@p-torch.eye(d,device='cuda')).abs().max())))
        for dh in dims:
            progress('coarse_scan',projection=name,beta=beta,D_head=dh)
            ls,li=local_scan(rh[:,:dh],qr[:,:dh],order,offset,ranks,128,correction)
            # Preserve all Stage1 candidates for independent follow-up without rescanning.
            shortlist={tc:merge(ls,li,tc,128,128) for tc in TCS};del ls,li
            for bits in ([0] if is_ood else [4,8] if ds=='SIFT' else [8]):
                recon=None
                if bits:
                    recon=rh.clone()
                    for st in range(0,n,16384):recon[st:st+16384,dh:]=quantize(rot[st:st+16384,dh:],bits)[0]
                for tc in TCS:
                    for R in ([128] if is_ood or ds=='SIFT' else [64,128]):
                        ids=shortlist[tc][:,:R]
                        row=dict(job=a.job,dataset=ds,batch=len(q),D=d,D_head=dh,dimension_speedup=d/dh,projection=name,beta=beta,
                                 top_c=tc,R=R,local_k=128,tail_bits=bits,group_size=32,baseline_recall=baseline[tc],
                                 stage1_recall_at10_R=coverage(ids,gn))
                        if bits:
                            fr=coverage(rerank(ids,qr,recon,labels,correction),gn)
                            row.update(final_recall=fr,delta_recall=baseline[tc]-fr,quality_pass_002=baseline[tc]-fr<=.002+1e-12,
                                       quality_pass_003=baseline[tc]-fr<=.003+1e-12,
                                       fp16_rerank_recall=coverage(rerank(ids,qh,xh),gn),**storage(n,d,dh,bits,len(c)))
                        rows.append(row)
                del recon
            dump(out/f'{tag}_d{dh}.json',rows[-(3 if is_ood else 6):]);csv_write(out/'ALL_POINTS.csv',rows)
            del shortlist
        del rot,rh,qr,p
    csv_write(out/'ALL_POINTS.csv',rows)
    dump(out/'PROGRESS.json',dict(status='complete',rows=len(rows),elapsed_s=time.monotonic()-started))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--job',required=True,choices=['SIFT','T2I_OOD','LAION_OOD','LAION_ID','GIST_ID','DEEP_ID']);run(ap.parse_args())
