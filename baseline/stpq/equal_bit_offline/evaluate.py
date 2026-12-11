"""Offline FP32 scoring of FP16 operands; no throughput/latency measurement."""
import gc
import hashlib
import json
import numpy as np
import torch
from .common import *
from .quantization import decode,decode_all
from baseline.stpq.fixed_cuvs_partition.ours import route

def gpu(a):return torch.from_numpy(np.array(a,copy=True)).cuda()

def route_layout(routes,nclusters):
    """Reuse union scans while preserving each independently computed route exactly."""
    nq=len(next(iter(routes.values())))
    ranks=np.full((nclusters,nq),32767,np.int16)
    slots={tc:np.empty_like(ids) for tc,ids in routes.items()};maximum=0
    for qi in range(nq):
        union=np.unique(np.concatenate([ids[qi] for ids in routes.values()]))
        ranks[union,qi]=np.arange(len(union));maximum=max(maximum,len(union))
        for tc,ids in routes.items():slots[tc][qi]=np.searchsorted(union,ids[qi])
    return ranks,slots,maximum

def topk(scores,ids,k):
    """Descending FP32 score / ascending original ID; detect boundary ties."""
    size=scores.shape[1];take=min(k,size)
    if not size:
        return (torch.full((len(scores),k),-torch.inf,device=scores.device),
                torch.full((len(scores),k),-1,device=scores.device,dtype=torch.long))
    ids=ids.expand_as(scores)
    values,at=scores.topk(min(k+1,size),dim=1,sorted=True)
    selected=ids.gather(1,at)
    if size>k:
        tied=torch.where(values[:,k-1]==values[:,k])[0]
        if len(tied):
            order=ids[tied].argsort(dim=1,stable=True)
            ordered_scores=scores[tied].gather(1,order)
            order=order.gather(1,ordered_scores.argsort(dim=1,descending=True,stable=True)[:,:k+1])
            values[tied]=scores[tied].gather(1,order);selected[tied]=ids[tied].gather(1,order)
    values=values[:,:take];selected=selected[:,:take]
    order=selected.argsort(dim=1,stable=True)
    values=values.gather(1,order);selected=selected.gather(1,order)
    order=values.argsort(dim=1,descending=True,stable=True)
    values=values.gather(1,order);selected=selected.gather(1,order)
    if take<k:
        values=torch.nn.functional.pad(values,(0,k-take),value=-torch.inf)
        selected=torch.nn.functional.pad(selected,(0,k-take),value=-1)
    return values,selected.masked_fill(~torch.isfinite(values),-1)

class Context:
    def __init__(self,ds):
        self.ds=ds;self.folder=OUT/ds;self.folder.mkdir(parents=True,exist_ok=True)
        self.cache=CACHE/ds;self.cache.mkdir(parents=True,exist_ok=True)
        arrays,cn,ln,self.pairs,self.hashes=verified_inputs(ds)
        self.x,self.q,self.c=map(gpu,(arrays[0],arrays[1],cn))
        self.labels=gpu(ln).long();self.gt=np.asarray(arrays[2])[:,:10].copy()
        assert self.x.shape==(990448 if ds=='LAION' else 1000000,prior.CONFIG[ds][0])
        assert len(self.q)==(1000 if ds=='GIST' else 10000)
        self.mapping=torch.where(self.x.square().sum(1)>0)[0]
        self.zeros=torch.where(self.x.square().sum(1)==0)[0]
        assert len(self.zeros)==(10 if ds=='GIST' else 0)
        self.xenc=self.x if len(self.zeros)==0 else self.x[self.mapping]
        self.lenc=self.labels if len(self.zeros)==0 else self.labels[self.mapping]
        self.inverse=torch.full((len(self.x),),-1,device='cuda',dtype=torch.long)
        self.inverse[self.mapping]=torch.arange(len(self.mapping),device='cuda')
        self.n,self.d=self.x.shape
        self.zero_queries=(self.q.square().sum(1)==0).cpu().numpy()
        self.order=torch.argsort(self.lenc,stable=True).cpu().numpy()
        self.counts=np.bincount(self.lenc.cpu().numpy(),minlength=len(self.c))
        self.offset=np.r_[0,self.counts.cumsum()]
        self.cs=self.q@self.c.T
        self.routes={}
        for tc in TCS[ds]:self.routes[tc]=route(self.c,self.c.square().sum(1),self.q,tc)[0].cpu().numpy()
        maxc=max(TCS[ds])
        self.ranks,self.route_slots,self.max_slots=route_layout(self.routes,len(self.c))
        self.route_prefix_mismatch={str(tc):int((self.routes[tc]!=self.routes[maxc][:,:tc]).any(1).sum()) for tc in TCS[ds]}
        dump(self.folder/'INPUTS.json',dict(**self.hashes,n=self.n,d=self.d,n_queries=len(self.q),
            zero_ids=self.zeros.cpu().tolist(),routing='ours.route: FP32 2*q*c - ||c||^2',
            route_hashes={str(tc):array_sha(r) for tc,r in self.routes.items()},
            route_prefix_mismatch_queries=self.route_prefix_mismatch,max_union_clusters=self.max_slots))
        self.p=self.pca();self.stage_cache={};self.current_transform=None;self.rot=None

    def progress(self,stage,**kw):
        row=dict(dataset=self.ds,stage=stage,**kw)
        dump(self.folder/'PROGRESS.json',row);print(json.dumps(row),flush=True)

    def pca(self):
        path=self.cache/'pca.npz'
        sample=np.random.default_rng(100).choice(len(self.xenc),100000,replace=False)
        if path.exists():
            a=np.load(path);assert np.array_equal(a['sample_ids'],sample)
            info=json.loads((self.cache/'pca_manifest.json').read_text())
            assert info['inputs']==self.hashes and file_sha(path)==info['file_sha256']
            return gpu(a['p'])
        self.progress('pca')
        z=(self.xenc[sample]-self.c[self.lenc[sample]]).double()
        cov=z.T@z/len(z);ev,p=torch.linalg.eigh(cov);p=p.flip(1).float()
        orth=float((p.double().T@p.double()-torch.eye(self.d,device='cuda',dtype=torch.double)).abs().max())
        assert orth<1e-5
        np.savez(path,p=p.cpu().numpy(),sample_ids=sample,eigenvalues=ev.flip(0).cpu().numpy())
        dump(self.cache/'pca_manifest.json',dict(inputs=self.hashes,file_sha256=file_sha(path),
            sample_ids_sha256=array_sha(sample),orthogonality_max_error=orth,base_only=True))
        return p

    def rotate(self,p):
        key=array_sha(p.cpu().numpy())
        if self.current_transform!=key:
            self.rot=None;gc.collect();torch.cuda.empty_cache()
            self.rot=torch.empty_like(self.xenc)
            for st in range(0,len(self.xenc),16384):
                self.rot[st:st+16384]=(self.xenc[st:st+16384]-self.c[self.lenc[st:st+16384]])@p
            self.current_transform=key
        return self.rot

    def scan(self,vectors,query,k,rs,center_correction=True,cache_key=None):
        """Exhaustively score each routed list; retain exactly local k, then global R."""
        if cache_key in self.stage_cache:return self.stage_cache[cache_key]
        maxc=self.max_slots;nq=len(query)
        ss=np.full((nq,maxc,k),-np.inf,np.float32);ii=np.full((nq,maxc,k),-1,np.int32)
        mapping=self.mapping
        for cid in range(len(self.c)):
            qis=np.flatnonzero(self.ranks[cid]<maxc)
            xis=self.order[self.offset[cid]:self.offset[cid+1]]
            if not len(qis) or not len(xis):continue
            for qs in range(0,len(qis),256):
                qi=qis[qs:qs+256];qt=torch.as_tensor(qi,device='cuda')
                best_s=torch.empty((len(qi),0),device='cuda')
                best_i=torch.empty((len(qi),0),device='cuda',dtype=torch.long)
                for xs in range(0,len(xis),2048):
                    physical=torch.as_tensor(xis[xs:xs+2048],device='cuda')
                    score=query[qt].float()@vectors[physical].float().T
                    if center_correction:score=score+self.cs[qt,cid,None]
                    ids=mapping[physical].expand(len(qi),-1)
                    best_s,best_i=topk(torch.cat((best_s,score),1),torch.cat((best_i,ids),1),k)
                ss[qi,self.ranks[cid,qi]]=best_s.cpu().numpy()
                ii[qi,self.ranks[cid,qi]]=best_i.cpu().numpy()
            if cid%500==0:self.progress('scan',key=str(cache_key),cluster=cid)
        results={}
        for tc in TCS[self.ds]:
            for r in rs:
                si=[];sv=[]
                for st in range(0,nq,128):
                    qi=np.arange(st,min(st+128,nq))[:,None];slots=self.route_slots[tc][st:st+128]
                    scores=gpu(ss[qi,slots].reshape(-1,tc*k));ids=gpu(ii[qi,slots].reshape(-1,tc*k)).long()
                    v,i=topk(scores,ids,r);sv.append(v.cpu().numpy());si.append(i.cpu().numpy())
                results[tc,r]=(np.concatenate(sv),np.concatenate(si))
        if cache_key is not None:self.stage_cache[cache_key]=results
        return results

    def add_zeros(self,scores,ids):
        if len(self.zeros):
            scores=torch.cat((scores,torch.zeros((len(scores),len(self.zeros)),device='cuda')),1)
            ids=torch.cat((ids,self.zeros[None].expand(len(ids),-1)),1)
        return topk(scores,ids,10)

    def fp16_baseline(self):
        path=self.folder/'FP16_BASELINE.json'
        candidates=self.scan(self.xenc.half(),self.q.half(),10,[10],False,'full_fp16')
        out={}
        for tc in TCS[self.ds]:
            s,i=candidates[tc,10];_,ids=self.add_zeros(gpu(s),gpu(i).long())
            ids=ids.cpu().numpy();rec=float((ids[:,:,None]==self.gt[:,None,:]).any(2).mean())
            ids[self.zero_queries]=np.arange(10)
            rec=float((ids[:,:,None]==self.gt[:,None,:]).any(2).mean())
            out[tc]=rec
        dump(path,dict(recall={str(k):v for k,v in out.items()},
                      scoring='FP16 operands -> FP32 matmul/accumulation; global ID tie-break'))
        self.stage_cache.pop('full_fp16',None)
        return out

    def quality(self,rep,p,cfg):
        h=cfg['dh'];totals={};blocks=[]
        groups=[('random',self.pairs['random_query'],self.pairs['random_db']),
                ('neighbor',np.repeat(np.arange(len(self.q)),100),self.pairs['gt'].reshape(-1))]
        for name,qids,dbids in groups:
            ss=hs=0.;count=0
            for st in range(0,len(qids),2048):
                a=gpu(qids[st:st+2048]).long();b=gpu(dbids[st:st+2048]).long()
                phy=self.inverse[b];valid=phy>=0;row=phy.clamp_min(0)
                q=self.q[a];qr=q@p
                head=(q*self.c[self.labels[b]]).sum(1)+(qr[:,:h]*decode(rep['head'],row).float()).sum(1)
                tail=(qr[:,h:]*decode(rep['tail'],row).float()).sum(1)
                if rep['alpha'] is not None:tail=tail*rep['alpha'][row].float()
                pred=torch.where(valid,head+tail,0);head=torch.where(valid,head,0)
                truth=(q*self.x[b]).sum(1)
                assert bool(torch.isfinite(pred).all())
                err=(pred.double()-truth.double()).square().sum().item()
                he=(head.double()-truth.double()).square().sum().item()
                blocks.append(dict(pair_kind=name,start=st,count=len(a),squared_error_sum=err,head_squared_error_sum=he))
                ss+=err;hs+=he;count+=len(a)
            totals[name+'_rmse']=(ss/count)**.5
            totals['head_only_'+name+'_rmse']=(hs/count)**.5
        return totals,blocks

    def retrieval(self,rep,p,cfg,baseline):
        h=cfg['dh'];rs=RS[self.ds]
        # Tail rotation preserves identical head operands; C variants share their decoded head.
        head_rotation='both' if cfg['rotation']=='both' else 'none'
        key=(h,head_rotation,cfg['head_kind'],cfg['head_group'])
        qr=(self.q@p).half()
        if key not in self.stage_cache:
            hd=decode_all(rep['head'])
            candidates=self.scan(hd,qr[:,:h],LK[self.ds],rs,True,key)
            del hd
        else:candidates=self.stage_cache[key]
        rows=[]
        for tc in TCS[self.ds]:
            for r in rs:
                hs,ci=candidates[tc,r];result=[]
                for st in range(0,len(self.q),64):
                    ids=gpu(ci[st:st+64]).long();head=gpu(hs[st:st+64]);safe=ids.clamp_min(0)
                    phy=self.inverse[safe].clamp_min(0)
                    tail=decode(rep['tail'],phy.flatten()).reshape(len(ids),r,-1).float()
                    ts=(tail*qr[st:st+len(ids),None,h:].float()).sum(2)
                    if rep['alpha'] is not None:ts=ts*rep['alpha'][phy].float()
                    score=(head+ts).masked_fill(ids<0,-torch.inf)
                    _,out=self.add_zeros(score,ids);result.append(out.cpu().numpy())
                final=np.concatenate(result)
                final[self.zero_queries]=np.arange(10)
                recall=float((final[:,:,None]==self.gt[:,None,:]).any(2).mean())
                cover=float((ci[:,:,None]==self.gt[:,None,:]).any(1).mean())
                rows.append(dict(top_c=tc,R=r,local_k=LK[self.ds],fp16_baseline_recall10=baseline[tc],
                    stage1_recall10_in_R=cover,final_recall10=recall,
                    delta_recall_pp=(baseline[tc]-recall)*100))
        return rows
