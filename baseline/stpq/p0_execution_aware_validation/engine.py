"""Reuse frozen codecs/scanner; all writes redirected to this experiment."""
import sys,gc
import torch
from .common import *
from V100.stpq.sec3_and_modeb_study.offline import Context as LegacyContext
from baseline.stpq.equal_bit_offline.common import verified_inputs
from baseline.stpq.equal_bit_offline.evaluate import gpu,topk
from baseline.stpq.equal_bit_p06.codec import decode,dot,coordinates
from baseline.stpq.equal_bit_p06b.scanner import Scanner,merge
from baseline.stpq.p2a_validation.allocator import resident

class Context(LegacyContext):
    def __init__(self,ds,study):
        self.protocol=lock();self.ds=ds;self.dest=OUT/study/ds;self.dest.mkdir(parents=True,exist_ok=True)
        self.started=time.time();self.access=[]
        def guard(event,args):
            if event!='open' or not isinstance(args[0],(str,bytes)):return
            p=Path(os.fsdecode(args[0])).resolve();mode=args[1];writing=any(c in mode for c in 'wax+') if isinstance(mode,str) else bool(args[2]&3)
            if str(p).startswith(str(ROOT)) and p.suffix in ('.npy','.npz'):
                self.access.append(dict(path=str(p),writing=writing,epoch=time.time(),after_lock=time.time()>self.protocol['created_epoch']))
            if writing and (p.is_relative_to(ROOT/'V100') or p.is_relative_to(ROOT/'.cache/stpq')):
                assert p.is_relative_to(OUT) or p.is_relative_to(CACHE),('Forbidden historical write',p)
        sys.addaudithook(guard)
        arrays,c,l,self.pairs,self.hashes=verified_inputs(ds)
        self.x,self.q,self.c=map(gpu,[arrays[0],arrays[1],c]);self.labels=gpu(l).long();self.n,self.d=self.x.shape
        self.gt=np.array(arrays[2])[:,:10];assert np.array_equal(np.sort(self.gt,1),np.sort(self.pairs['gt'][:,:10],1))
        self.mapping=torch.where(self.x.square().sum(1)>0)[0];self.zeros=torch.where(self.x.square().sum(1)==0)[0]
        self.lenc=self.labels[self.mapping];self.inverse=torch.full((self.n,),-1,device='cuda',dtype=torch.long);self.inverse[self.mapping]=torch.arange(len(self.mapping),device='cuda')
        assert len(self.zeros)==(10 if ds=='GIST' else 0)
        path=ROOT/'.cache/stpq/equal_bit_offline'/ds/'pca.npz';manifest=read(path.parent/'pca_manifest.json');assert sha(path)==manifest['file_sha256']
        a=np.load(path);self.p=gpu(a['p']);self.ev=np.array(a['eigenvalues']);assert ah(a['sample_ids'])==manifest['sample_ids_sha256']
        self.cr=torch.empty(len(self.mapping),device='cuda',dtype=torch.float64)
        for st in range(0,len(self.mapping),16384):
            ids=self.mapping[st:st+16384];cc=self.c[self.labels[ids]];self.cr[st:st+len(ids)]=(cc.double()*(self.x[ids]-cc).double()).sum(1)
        self.scanner=Scanner(self);self.scanner.r=BUDGET[ds][1];self.eval_ids=np.random.default_rng(100).choice(len(self.mapping),10000,replace=False)
        self.top1_similarity=(self.q*self.x[gpu(self.gt[:,0]).long()]).sum(1).cpu().numpy()
        self.exact_top1=(self.q.double()*self.x[gpu(self.gt[:,0]).long()].double()).sum(1).cpu().numpy()
        gt_labels=np.array(l)[self.gt];self.route_hits=(self.scanner.clusters[:,:,None]==gt_labels[:,None,:]).any(1)
        self.raw_route_hits=self.route_hits.copy();self.route_hits|=np.isin(self.gt,self.zeros.cpu().numpy())
        self.route_hits[self.scanner.zero_queries]=True
        self.cache=CACHE/study/ds;self.cache.mkdir(parents=True,exist_ok=True)
        self.baseline=self.protocol['full_fp16'][ds]
        self.meta=read(ROOT/'V100/stpq/p2a_validation/SPECTRA_ONLY.json')[ds]
        self.native=next(r for r in csv.DictReader((ROOT/'V100/stpq/pure_quant_comparison/SUMMARY.csv').open()) if r['dataset']==ds and r['method_key']=='rabitq_individual')
        self.native_recall=float(next(r for r in csv.DictReader((ROOT/'V100/stpq/p2a_validation/INTERLEAVED_MAIN_BENCH.csv').open()) if r['dataset']==ds and r['method']=='rabitq_individual')['recall'])
        dump(self.dest/'INPUTS.json',dict(**self.hashes,pca_sha256=sha(path),pca_sample_sha256=manifest['sample_ids_sha256'],
            route_sha256=ah(self.scanner.clusters),zero_rows=len(self.zeros),zero_queries=int(self.scanner.zero_queries.sum()),
            mapping_sha256=ah(self.mapping.cpu().numpy()),raw_route_coverage=float(self.raw_route_hits.mean()),effective_route_coverage=float(self.route_hits.mean()),
            first_query_read_after_lock=True,lock_sha256=sha(OUT/'EXPERIMENT_LOCK.json')))
    def complete(self):
        dump(self.dest/'FILE_ACCESS_AUDIT.json',dict(opened=self.access,lock_epoch=self.protocol['created_epoch'],all_after_lock=all(r['after_lock'] for r in self.access)))
        dump(self.dest/'COMPLETE.json',dict(status='PASS',started=self.started,ended=time.time(),gpu=torch.cuda.get_device_name(),pid=os.getpid()))

    @torch.no_grad()
    def width_head(self,rep,h,pca=False):
        cols=self.p[:,:h] if pca else torch.cat(rep['cols'],1)[:,:h]
        head=torch.empty((len(self.mapping),h),device='cuda',dtype=torch.float16)
        if pca:
            for st in range(0,len(head),16384):
                ids=self.mapping[st:st+16384];head[st:st+len(ids)]=((self.x[ids]-self.c[self.labels[ids]])@cols).half()
            qh=(self.q@cols).half()
        else:
            off=0
            for part,col in zip(rep['reps'],rep['cols']):
                take=min(col.shape[1],h-off)
                if take<=0:break
                for st in range(0,len(head),16384):head[st:st+16384,off:off+take]=decode(part,slice(st,st+16384))[:,:take].half()
                off+=take
            qh=torch.cat(rep['qr'],1)[:,:h].half()
        cp=self.c.double()@cols.double();bh=torch.empty(len(head),device='cuda',dtype=torch.float16)
        for st in range(0,len(head),8192):
            en=min(len(head),st+8192);bh[st:en]=(self.cr[st:en]-(cp[self.lenc[st:en]]*head[st:en].double()).sum(1)).half()
        return head,qh,bh,cols

    def select_candidates(self,head,qh,bh):
        _,r,k=BUDGET[self.ds];ss,ii=self.scanner.local_scan(head,qh,bh,k);scores,ids=merge(ss,ii,k,r)
        if len(self.zeros):
            for st in range(0,len(ids),128):
                s=gpu(scores[st:st+128]);i=gpu(ids[st:st+128]).long();n=len(s)
                s,i=topk(torch.cat([s,torch.zeros((n,len(self.zeros)),device='cuda')],1),torch.cat([i,self.zeros[None].expand(n,-1)],1),r)
                scores[st:st+n]=s.cpu().numpy();ids[st:st+n]=i.cpu().numpy()
        ids[self.scanner.zero_queries]=np.arange(r);scores[self.scanner.zero_queries]=0
        return scores,ids

    @torch.no_grad()
    def final_scores(self,rep,ids,bh,fp16_base=None,mode='delta'):
        outputs=[];values=[]
        bd=None if rep is None else (rep['bt'].float()-bh.float()).half()
        for st in range(0,len(ids),32):
            ii=gpu(ids[st:st+32]).long();safe=ii.clamp_min(0);physical=self.inverse[safe];valid=physical>=0;row=physical.clamp_min(0);n,r=ii.shape
            if fp16_base is not None:
                full=(self.q[st:st+n].half().float()[:,None,:]*fp16_base[safe].float()).sum(2)
            else:
                q=self.q[st:st+n,None,:];full=(q*self.c[self.labels[safe]]).sum(2)
                for qr,part in zip(rep['qr'],rep['reps']):
                    queries=qr[st:st+n,None,:].expand(-1,r,-1).reshape(n*r,-1);rows=row.flatten()
                    val=(queries*part[rows].float()).sum(1) if isinstance(part,torch.Tensor) else dot(queries,part,rows)
                    full+=val.reshape(n,r)
                full+=rep['bt'][row].float() if mode=='direct_total' else bh[row].float()+bd[row].float()
                full=torch.where(valid,full,0)
            sv,si=topk(full.masked_fill(ii<0,-torch.inf),ii,10)
            si[self.scanner.zero_queries[st:st+n]]=torch.arange(10,device='cuda');sv[self.scanner.zero_queries[st:st+n]]=0
            outputs.append(si.cpu().numpy());values.append(sv.cpu().numpy())
        return np.concatenate(outputs),np.concatenate(values)

    @torch.no_grad()
    def head_error(self,head,qh,bh):
        gt=self.pairs['gt'].reshape(-1);sse=0.
        for st in range(0,len(gt),2048):
            en=min(len(gt),st+2048);qi=gpu(np.arange(st,en)//100).long();db=gpu(gt[st:en]).long();row=self.inverse[db];safe=row.clamp_min(0)
            pred=(self.q[qi]*self.c[self.labels[db]]).sum(1)+(qh[qi].float()*head[safe].float()).sum(1)+bh[safe].float()
            pred=torch.where(row>=0,pred,0);true=(self.q[qi]*self.x[db]).sum(1);sse+=float((pred.double()-true.double()).square().sum())
        return (sse/len(gt))**.5

    def recall_metrics(self,ids,out,scores,path):
        cov=(ids[:,:,None]==self.gt[:,None,:]).any(1).sum(1);hits=(out[:,:,None]==self.gt[:,None,:]).any(2).sum(1)
        route=self.route_hits.sum(1);assert (hits<=cov).all() and (cov<=route).all(),(self.ds,'coverage nesting')
        a,b,c=route.mean()/10,cov.mean()/10,hits.mean()/10
        rows=[dict(query=i,hits=int(hits[i]),stage1_hits=int(cov[i]),route_hits=int(route[i]),top1_id=int(out[i,0]),approx_max_ip=float(scores[i,0]),exact_gt_max_ip=float(self.exact_top1[i])) for i in range(len(out))]
        csvwrite(path,rows)
        result=dict(route_GT_coverage=a,stage1_GT_coverage=b,final_recall=c,route_loss_pp=100*(1-a),stage1_pruning_loss_pp=100*(a-b),stage2_ranking_loss_pp=100*(b-c),
            recall_loss_vs_full_fp16_pp=100*(self.baseline-c),stage1_loss_pp=100*(self.baseline-b),stage2_loss_pp=100*(b-c),
            recall_delta_vs_cuvs_pp=100*(c-self.native_recall),candidate_count=ids.shape[1],quality_pass=c>=self.baseline-.002-1e-15,
            candidates_sha256=ah(ids),top10_sha256=ah(out),per_query_source=str(path.relative_to(ROOT)))
        assert abs(100*(1-c)-sum(result[k] for k in ['route_loss_pp','stage1_pruning_loss_pp','stage2_ranking_loss_pp']))<1e-10
        return result

    def spectrum(self,cols,h,pca):
        p=np.cumsum(self.ev);p2=np.cumsum(self.ev**2);w=(self.p.double().T@cols.double()).cpu().numpy()
        projected=w.T@(self.ev[:,None]*w)
        return dict(E1=float(p[h-1]/p[-1]),E2=float(p2[h-1]/p2[-1]),actual_projected_energy=float(np.trace(projected)/p[-1]),
            actual_projected_score_variance_proxy=float(np.square(projected).sum()/p2[-1]),stage1_dim_ratio=h/self.d)

def inventory(ctx,cfg):
    dims,bits=cfg['dims'],cfg['bits'];a=cfg['active_segments'];n=len(ctx.mapping);mem=resident(ctx.meta,dims,bits)
    c={int(k):v for k,v in read(OUT/'constrained_allocator/CALIBRATION.json')['constants'].items()};e=np.r_[0,ctx.ev.cumsum()];offset=0;dist=0
    for d,b in zip(dims,bits):dist+=(e[offset+d]-e[offset])*(0 if b==16 else c[b]*4.**-b);offset+=d
    return dict(bits=bits,dims=dims,average_bits_per_dim=sum(d*b for d,b in zip(dims,bits))/ctx.d,stage1_dim=cfg['stage1_dim'],
        stage1_code_bytes_per_vector=sum((d*b+7)//8 for d,b in zip(dims[:a],bits[:a])),stage2_code_bytes_per_vector=sum((d*b+7)//8 for d,b in zip(dims[a:],bits[a:])),
        scale_bytes_per_vector=4*sum(b!=16 for b in bits),resident_bytes=mem,resident_MiB=mem/2**20,resident_ratio_vs_cuvs=mem/ctx.meta['cap_bytes'],
        theoretical_distortion=dist,theoretical_distortion_vs_uniform8=dist/(c[8]*e[-1]*4.**-8))
