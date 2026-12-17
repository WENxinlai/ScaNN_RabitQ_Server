"""Frozen-partition offline quantization and FP16-operand retrieval, no QPS."""
import argparse
import gc
import os
import numpy as np
import torch
from .common import *
from .select import storage
from baseline.stpq.equal_bit_offline.common import verified_inputs
from baseline.stpq.equal_bit_offline.quantization import random_orthogonal
from baseline.stpq.equal_bit_offline.evaluate import gpu,topk
from baseline.stpq.equal_bit_p06.codec import encode,decode,dot,coordinates
from baseline.stpq.equal_bit_p06b.scanner import Scanner,merge

class Context:
    def __init__(self,ds):
        self.ds=ds;self.dest=OUT/'offline'/ds;self.dest.mkdir(parents=True,exist_ok=True)
        arrays,c,l,self.pairs,self.hashes=verified_inputs(ds)
        self.x,self.q,self.c=map(gpu,[arrays[0],arrays[1],c]);self.labels=gpu(l).long()
        self.n,self.d=self.x.shape;self.gt=np.array(arrays[2])[:,:10]
        self.mapping=torch.where(self.x.square().sum(1)>0)[0];self.zeros=torch.where(self.x.square().sum(1)==0)[0]
        self.lenc=self.labels[self.mapping];self.inverse=torch.full((self.n,),-1,device='cuda',dtype=torch.long)
        self.inverse[self.mapping]=torch.arange(len(self.mapping),device='cuda')
        assert len(self.zeros)==(10 if ds=='GIST' else 0)
        path=ROOT/'.cache/stpq/equal_bit_offline'/ds/'pca.npz';manifest=json.loads((path.parent/'pca_manifest.json').read_text())
        assert file_sha(path)==manifest['file_sha256'];a=np.load(path)
        self.p=gpu(a['p']);assert array_sha(a['sample_ids'])==manifest['sample_ids_sha256']
        self.cr=torch.empty(len(self.mapping),device='cuda',dtype=torch.float64)
        for st in range(0,len(self.mapping),16384):
            ids=self.mapping[st:st+16384];cc=self.c[self.labels[ids]]
            self.cr[st:st+len(ids)]=(cc.double()*(self.x[ids]-cc).double()).sum(1)
        self.scanner=Scanner(self);self.scanner.r=BUDGET[ds][1]
        self.cache=CACHE/'candidates'/ds;self.cache.mkdir(parents=True,exist_ok=True)
        self.eval_ids=np.random.default_rng(100).choice(len(self.mapping),10000,replace=False)
        top1=gpu(self.gt[:,0]);self.top1_similarity=(self.q*self.x[top1]).sum(1).cpu().numpy()
        dump(self.dest/'INPUTS.json',dict(**self.hashes,pca_file_sha256=file_sha(path),pca_sample_sha256=manifest['sample_ids_sha256'],
            eval_sample_sha256=array_sha(self.eval_ids),route_sha256=array_sha(self.scanner.clusters),budget=BUDGET[ds],queries=len(self.q),zero_rows=len(self.zeros)))
    def progress(self,stage,**kw):print(self.ds,stage,kw,flush=True)

    @torch.no_grad()
    def materialize(self,cfg):
        cols=[];reps=[];lo=0;n=len(self.mapping)
        for width,bits in zip(cfg['dims'],cfg['bits']):
            col=self.p[:,lo:lo+width].clone()
            if width and bits not in (0,16):col=col@random_orthogonal(width,'cuda')
            cols.append(col);lo+=width
            if width==0 or bits==0:reps.append(None);continue
            raw=torch.empty((n,width),device='cuda')
            for st in range(0,n,16384):
                ids=self.mapping[st:st+16384];raw[st:st+len(ids)]=(self.x[ids]-self.c[self.labels[ids]])@col
            rep=raw.half() if bits==16 else encode(raw,bits)[0];reps.append(rep);del raw
        pstar=torch.cat(cols,1);orth=float((pstar.double().T@pstar.double()-torch.eye(self.d,device='cuda')).abs().max());assert orth<1e-5
        active=cfg['active_segments'];h=cfg['stage1_dim'];head=torch.empty((n,h),device='cuda',dtype=torch.float16)
        pos=0
        for width,rep in zip(cfg['dims'][:active],reps[:active]):
            if width:
                assert rep is not None
                for st in range(0,n,16384):head[st:st+16384,pos:pos+width]=decode(rep,slice(st,st+16384)).half()
            pos+=width
        cp=[self.c.double()@col.double() for col in cols]
        ch=self.c.double()@torch.cat(cols[:active],1).double()
        bh=torch.empty(n,device='cuda',dtype=torch.float16);bt=torch.empty_like(bh)
        for st in range(0,n,8192):
            sl=slice(st,min(n,st+8192));ll=self.lenc[sl];value=self.cr[sl].clone()
            for j,rep in enumerate(reps):
                if rep is None:continue
                if isinstance(rep,torch.Tensor):value-=(cp[j][ll]*rep[sl].double()).sum(1)
                else:value-=(cp[j][ll]*coordinates(rep,sl).double()).sum(1)*rep['scale'][sl].double()
            bt[sl]=value.half();bh[sl]=(self.cr[sl]-(ch[ll]*head[sl].double()).sum(1)).half()
        bd=(bt.float()-bh.float()).half();qr=[self.q@col for col in cols]
        qh=torch.cat(qr[:active],1).half()
        return dict(cols=cols,reps=reps,head=head,qh=qh,qr=qr,bh=bh,bt=bt,bd=bd,
                    pstar_sha256=array_sha(pstar.cpu().numpy()),orthogonality_max_error=orth)

    def candidates(self,cfg,rep,beta_on):
        key='_'.join(f'{w}b{b}' for w,b in zip(cfg['dims'][:cfg['active_segments']],cfg['bits'][:cfg['active_segments']]))+f'_beta{int(beta_on)}'
        path=self.cache/(key+'.npz')
        if path.exists():
            z=np.load(path);return z['scores'],z['ids']
        tc,r,k=BUDGET[self.ds]
        ss,ii=self.scanner.local_scan(rep['head'],rep['qh'],rep['bh'] if beta_on else None,k)
        scores,ids=merge(ss,ii,k,r);np.savez(path,scores=scores,ids=ids.astype(np.int32));return scores,ids

    @torch.no_grad()
    def rerank(self,cfg,rep,scores,ids,beta_on):
        results={'delta':[],'direct_total':[]};active=cfg['active_segments']
        for st in range(0,len(self.q),32):
            ii=gpu(ids[st:st+32]).long();physical=self.inverse[ii.clamp_min(0)].clamp_min(0);nq,r=ii.shape
            # Same offline estimator as P0.6b: rescore the complete stored
            # representation using FP32 queries. Stage-1 FP16 rounding only
            # affects candidate selection, not the final representation score.
            q=self.q[st:st+nq,None,:]
            full=(q*self.c[self.labels[ii.clamp_min(0)]]).sum(2)
            for j in range(len(rep['reps'])):
                rr=rep['reps'][j]
                if rr is None:continue
                qr=rep['qr'][j][st:st+nq,None,:].expand(-1,r,-1).reshape(nq*r,-1);row=physical.flatten()
                value=(qr*rr[row].float()).sum(1) if isinstance(rr,torch.Tensor) else dot(qr,rr,row)
                full+=value.reshape(nq,r)
            variants=dict(delta=full+rep['bh'][physical].float()+rep['bd'][physical].float(),direct_total=full+rep['bt'][physical].float())
            for name,score in variants.items():results[name].append(self.scanner.finish(score.masked_fill(ii<0,-torch.inf),ii,st))
        rows=[];den=len(self.q)*10;coverage=int((ids[:,:,None]==self.gt[:,None,:]).any(1).sum())
        for name,arrays in results.items():
            output=np.concatenate(arrays);hits=(output[:,:,None]==self.gt[:,None,:]).any(2)
            for nq in ([1000] if self.ds=='GIST' else [1000,10000]):
                hit=int(hits[:nq].sum());cov=int((ids[:nq,:,None]==self.gt[:nq,None,:]).any(1).sum())
                rows.append(dict(query_count=nq,beta_head_enabled=beta_on,beta_mode=name,final_recall10=hit/(nq*10),
                    stage1_recall10_in_R=cov/(nq*10),stage2_net_loss_pp=100*(cov-hit)/(nq*10),final_hits=hit,stage1_hits=cov,
                    top10_sha256=array_sha(output[:nq])))
        return rows

    @torch.no_grad()
    def metrics(self,cfg,rep):
        ids=gpu(self.eval_ids).long();rr=(self.x[self.mapping[ids]]-self.c[self.lenc[ids]]).double()
        reconstructed=torch.zeros_like(rr)
        for col,part in zip(rep['cols'],rep['reps']):
            if part is not None:reconstructed+=decode(part,ids).double()@col.double().T
        mse=float((rr-reconstructed).square().sum()/rr.square().sum());del rr,reconstructed,ids
        blocks=[];ss={k:0. for k in ['ip','l2','direct_total','head_off','head_on']};stats=[]
        g=self.pairs['gt'];n_pairs=g.size
        bh_errors=np.empty(n_pairs,np.float64);off_errors=np.empty_like(bh_errors)
        for st in range(0,n_pairs,2048):
            end=min(n_pairs,st+2048);qi=gpu(np.arange(st,end)//100).long();db=gpu(g.reshape(-1)[st:end]).long()
            row=self.inverse[db];valid=row>=0;safe=row.clamp_min(0);q=self.q[qi]
            true=(q*self.x[db]).sum(1);center=(q*self.c[self.labels[db]]).sum(1);pred=center.clone()
            for qr,part in zip(rep['qr'],rep['reps']):
                if part is None:continue
                pred+=(qr[qi]*part[safe].float()).sum(1) if isinstance(part,torch.Tensor) else dot(qr[qi],part,safe)
            direct=torch.where(valid,pred+rep['bt'][safe].float(),0)
            pred=torch.where(valid,pred+rep['bh'][safe].float()+rep['bd'][safe].float(),0)
            head0=center+(rep['qh'][qi].float()*rep['head'][safe].float()).sum(1)
            head1=torch.where(valid,head0+rep['bh'][safe].float(),0);head0=torch.where(valid,head0,0)
            # Unit-normalized base convention; zero vectors have known norm zero.
            l2pred=q.square().sum(1)+valid.float()-2*pred;l2true=(q-self.x[db]).square().sum(1)
            errors=dict(ip=pred.double()-true.double(),l2=l2pred.double()-l2true.double(),direct_total=direct.double()-true.double(),
                        head_off=head0.double()-true.double(),head_on=head1.double()-true.double())
            off_errors[st:end]=errors['head_off'].cpu().numpy();bh_errors[st:end]=errors['head_on'].cpu().numpy()
            block=dict(start=st,count=end-st)
            for key,e in errors.items():
                assert bool(torch.isfinite(e).all());value=float(e.square().sum());ss[key]+=value;block[key+'_sse']=value
            blocks.append(block)
        for nq in ([1000] if self.ds=='GIST' else [1000,10000]):
            for group,mask in [('all',np.ones(nq,dtype=bool)),('top1_similarity_ge_0.90',self.top1_similarity[:nq]>=.9)]:
                pairmask=np.repeat(mask,100);e0=off_errors[:nq*100][pairmask];e1=bh_errors[:nq*100][pairmask]
                stats.append(dict(query_count=nq,group=group,selected_queries=int(mask.sum()),neighbor_pairs=len(e0),
                    head_rmse_off=None if not len(e0) else float(np.sqrt(np.mean(e0**2))),
                    head_rmse_on=None if not len(e1) else float(np.sqrt(np.mean(e1**2))),
                    sse_reduction_fraction=None if not len(e0) or not np.sum(e0**2) else float(1-np.sum(e1**2)/np.sum(e0**2))))
        result=dict(base_residual_normalized_mse=mse,neighbor_rmse=(ss['ip']/n_pairs)**.5,
                    neighbor_squared_l2_rmse=(ss['l2']/n_pairs)**.5,neighbor_rmse_direct_total=(ss['direct_total']/n_pairs)**.5,
                    head_neighbor_rmse_off=(ss['head_off']/n_pairs)**.5,head_neighbor_rmse_on=(ss['head_on']/n_pairs)**.5,
                    pair_count=n_pairs,bias_stats=stats)
        csv_write(self.dest/'configs'/cfg['config_id']/'ERROR_BLOCKS.csv',blocks)
        return result

@torch.no_grad()
def main(ds):
    configure();lockpath=OUT/'SELECTION_LOCK.json';locksha=file_sha(lockpath);assert locksha==(OUT/'SELECTION_LOCK.sha256').read_text().strip()
    locked=json.loads(lockpath.read_text());configs=[r for r in locked['unique_configs'] if r['dataset']==ds]
    deployed=next(r['config_id'] for r in locked['rows'] if r['dataset']==ds and r['scheme']=='deployed_v3')
    ctx=Context(ds)
    reference_path=ctx.dest/'FP16_REFERENCE.json'
    if not reference_path.exists():
        ss,ii=ctx.scanner.scan(ctx.x[ctx.mapping].half(),ctx.q.half(),10,10,False)
        output=ctx.scanner.finish(gpu(ss),gpu(ii).long(),0);rec=float((output[:,:,None]==ctx.gt[:,None,:]).any(2).mean())
        g=ctx.pairs['gt'].reshape(-1);ipss=l2ss=0.
        for st in range(0,len(g),2048):
            en=min(len(g),st+2048);qi=gpu(np.arange(st,en)//100).long();db=gpu(g[st:en]).long();q=ctx.q[qi];x=ctx.x[db]
            pred=(q*x.half().float()).sum(1);true=(q*x).sum(1)
            ipss+=float((pred.double()-true.double()).square().sum())
            est=q.square().sum(1)+(x.square().sum(1)>0).float()-2*pred
            l2ss+=float((est.double()-(q-x).square().sum(1).double()).square().sum())
        n=len(ctx.mapping);d=ctx.d;k=len(ctx.c)
        ids=gpu(ctx.eval_ids).long();xx=ctx.x[ctx.mapping[ids]];res=xx-ctx.c[ctx.lenc[ids]]
        mse=float((xx.double()-xx.half().double()).square().sum()/res.double().square().sum())
        dump(reference_path,dict(dataset=ds,scheme='Full_FP16',final_recall10=rec,neighbor_rmse=(ipss/len(g))**.5,
            neighbor_squared_l2_rmse=(l2ss/len(g))**.5,base_residual_normalized_mse=mse,code_bits_per_dim=16,
            resident_mib=(n*(2*d+12)+(ctx.n-n)*8+k*d*4+k*4+(k+1)*4)/2**20,source='measured_same_partition',
            reference_not_strict_upper_bound=True,top10_sha256=array_sha(output)))
        del ss,ii,output,xx,res,ids
    baseline=json.loads(reference_path.read_text())['final_recall10']
    for cfg in configs:
        dest=ctx.dest/'configs'/cfg['config_id'];dest.mkdir(parents=True,exist_ok=True)
        if (dest/'RESULT.json').exists():continue
        ctx.progress('config',id=cfg['config_id']);rep=ctx.materialize(cfg)
        payload=sum(p.numel()*p.element_size() if isinstance(p,torch.Tensor) else (0 if p is None else p['code'].numel()+p['scale'].numel()*4) for p in rep['reps'])
        predicted=len(ctx.mapping)*sum((w*b+7)//8+(4 if w and b not in (0,16) else 0) for w,b in zip(cfg['dims'],cfg['bits']))
        assert payload==predicted
        metrics=ctx.metrics(cfg,rep);scores,ids=ctx.candidates(cfg,rep,True);recalls=ctx.rerank(cfg,rep,scores,ids,True)
        if cfg['config_id']==deployed:
            off_s,off_i=ctx.candidates(cfg,rep,False);recalls+=ctx.rerank(cfg,rep,off_s,off_i,False);del off_s,off_i
        mainrow=next(r for r in recalls if r['query_count']==len(ctx.q) and r['beta_mode']=='delta' and r['beta_head_enabled'])
        result=dict(**cfg,**metrics,**mainrow,fp16_baseline_recall10=baseline,delta_recall_pp=100*(baseline-mainrow['final_recall10']),
            recalls=recalls,pstar_sha256=rep['pstar_sha256'],orthogonality_max_error=rep['orthogonality_max_error'],
            actual_packed_payload_bytes=payload,selection_lock_sha256=locksha,status='complete')
        dump(dest/'RESULT.json',result);print('complete',ds,cfg['config_id'],mainrow['final_recall10'],metrics['neighbor_rmse'],flush=True)
        del rep,scores,ids;gc.collect();torch.cuda.empty_cache()
    assert file_sha(lockpath)==locksha
    dump(ctx.dest/'COMPLETE.json',dict(status='complete',configs=len(configs),source_hashes={p.name:file_sha(p) for p in OUT.glob('*.py')},selection_lock_sha256=locksha))

if __name__=='__main__':
    os.sched_setaffinity(0,set(range(16,24)));p=argparse.ArgumentParser();p.add_argument('dataset');main(p.parse_args().dataset)
