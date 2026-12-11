import argparse
import gc
import json
import numpy as np
import torch
from .common import *
from .codec import encode,dot,coordinates
from baseline.stpq.equal_bit_offline.quantization import random_orthogonal

def gpu(a):return torch.from_numpy(np.array(a,copy=True)).cuda()

class Context:
    def __init__(self,ds):
        self.ds=ds;self.dest=OUT/ds;self.dest.mkdir(parents=True,exist_ok=True)
        arrays,cn,ln,self.pairs,hashes=p0.verified_inputs(ds)
        self.x,self.q,self.c=map(gpu,(arrays[0],arrays[1],cn));self.labels=gpu(ln).long()
        self.gt=np.asarray(arrays[2])[:,:10].copy()
        assert np.array_equal(np.sort(self.gt,axis=1),np.sort(self.pairs['gt'][:,:10],axis=1))
        self.n,self.d=self.x.shape;assert self.n==NS[ds] and self.d==DIMS[ds]
        self.mapping=torch.where(self.x.square().sum(1)>0)[0];self.zeros=torch.where(self.x.square().sum(1)==0)[0]
        assert len(self.zeros)==(10 if ds=='GIST' else 0)
        self.lenc=self.labels[self.mapping]
        self.inverse=torch.full((self.n,),-1,device='cuda',dtype=torch.long)
        self.inverse[self.mapping]=torch.arange(len(self.mapping),device='cuda')
        path=p0.CACHE/ds/'pca.npz';manifest=json.loads((path.parent/'pca_manifest.json').read_text())
        assert file_sha(path)==manifest['file_sha256'] and manifest['inputs']==hashes
        pca=np.load(path);sample=np.random.default_rng(100).choice(len(self.mapping),100000,replace=False)
        assert np.array_equal(sample,pca['sample_ids']) and array_sha(sample)==manifest['sample_ids_sha256']
        frozen=json.loads((p0.OUT/ds/'BASELINE_REPRODUCTION.json').read_text())
        assert frozen['status']=='pass' and array_sha(pca['p'])==frozen['p_sha256']
        self.p=gpu(pca['p']);self.parts={};self.results=[]
        self.qids=np.concatenate((self.pairs['random_query'],np.repeat(np.arange(len(self.q)),100)))
        self.dbids=np.concatenate((self.pairs['random_db'],self.pairs['gt'].reshape(-1)))
        self.pair_physical=self.inverse.cpu().numpy()[self.dbids]
        self.truth=np.empty(len(self.qids),np.float32);self.center=np.empty_like(self.truth)
        for st in range(0,len(self.qids),2048):
            qi=gpu(self.qids[st:st+2048]).long();db=gpu(self.dbids[st:st+2048]).long()
            self.truth[st:st+len(qi)]=(self.q[qi]*self.x[db]).sum(1).cpu().numpy()
            self.center[st:st+len(qi)]=torch.where(self.inverse[db]>=0,(self.q[qi]*self.c[self.labels[db]]).sum(1),0).cpu().numpy()
        self.cr=np.empty(len(self.mapping),np.float64)
        for st in range(0,len(self.mapping),16384):
            ids=self.mapping[st:st+16384];cc=self.c[self.labels[ids]]
            self.cr[st:st+len(ids)]=(cc.double()*(self.x[ids]-cc).double()).sum(1).cpu().numpy()
        dump(self.dest/'INPUTS.json',dict(**hashes,pca_file_sha256=file_sha(path),pca_sha256=frozen['p_sha256'],
            pca_sample_ids_sha256=array_sha(sample),n=self.n,d=self.d,n_queries=len(self.q),
            zero_ids=self.zeros.cpu().tolist(),gt_matches_exact_top100_prefix=True,center_residual_dot_sha256=array_sha(self.cr)))

    def progress(self,stage,**kw):
        row=dict(dataset=self.ds,stage=stage,**kw);dump(self.dest/'PROGRESS.json',row);print(json.dumps(row),flush=True)

    def build_rep(self,cols,bits):
        raw=torch.empty((len(self.mapping),cols.shape[1]),device='cuda')
        for st in range(0,len(raw),16384):
            ids=self.mapping[st:st+16384]
            raw[st:st+len(ids)]=(self.x[ids]-self.c[self.labels[ids]])@cols
        if bits==16:return raw.half(),{}
        return encode(raw,bits)

    def segment(self,lo,hi,bits,rotation):
        key=f'{lo}_{hi}_bits{bits}_rot{int(rotation)}'
        if key in self.parts:return self.parts[key]
        self.progress('segment',segment=key)
        cols=self.p[:,lo:hi].clone();width=hi-lo
        if width and rotation:cols=cols@random_orthogonal(width,'cuda')
        part=dict(key=key,lo=lo,hi=hi,bits=bits,rotation=rotation,columns=cols,
            contribution=np.zeros(len(self.qids),np.float32),center_hat=np.zeros(len(self.mapping),np.float64),
            code_bytes=0,scale_bytes=0)
        info={}
        if width:
            rep,info=self.build_rep(cols,bits)
            if bits==16:
                part['code_bytes']=rep.numel()*2;part['codes_sha256']=array_sha(rep.cpu().numpy())
            else:
                part['code_bytes']=rep['code'].numel();part['scale_bytes']=rep['scale'].numel()*4
                part['codes_sha256']=array_sha(rep['code'].cpu().numpy());part['scales_sha256']=array_sha(rep['scale'].cpu().numpy())
            cp=self.c.double()@cols.double()
            for st in range(0,len(self.mapping),8192):
                end=min(st+8192,len(self.mapping));cc=cp[self.lenc[st:end]]
                if bits==16:value=(cc*rep[st:end].double()).sum(1)
                else:value=(cc*coordinates(rep,slice(st,end)).double()).sum(1)*rep['scale'][st:end].double()
                part['center_hat'][st:end]=value.cpu().numpy()
            del cp
            qr=self.q@cols
            for st in range(0,len(self.qids),2048):
                qi=gpu(self.qids[st:st+2048]).long();physical=gpu(self.pair_physical[st:st+2048]).long();row=physical.clamp_min(0)
                score=(qr[qi]*rep[row].float()).sum(1) if bits==16 else dot(qr[qi],rep,row)
                score=torch.where(physical>=0,score,0);assert bool(torch.isfinite(score).all())
                part['contribution'][st:st+len(qi)]=score.cpu().numpy()
            del rep,qr;gc.collect();torch.cuda.empty_cache()
        part['columns_sha256']=array_sha(cols.cpu().numpy());part['contribution_sha256']=array_sha(part['contribution'])
        part['center_hat_sha256']=array_sha(part['center_hat'])
        self.parts[key]=part
        dump(self.dest/'segments'/f'{key}.json',dict(**{k:v for k,v in part.items() if k not in ('columns','contribution','center_hat')},quantizer=info))
        return part

    def beta(self,parts,bits):
        if not bits:return None
        b=self.cr.copy()
        for part in parts:b-=part['center_hat']
        out=b.astype(np.float32 if bits==32 else np.float16)
        assert np.isfinite(out).all();return out

    def evaluate(self,cfg):
        cid=cfg['config_id'];self.progress('configuration',config_id=cid,completed=len(self.results))
        pp=[self.segment(*s) for s in segments(cfg)];pstar=torch.cat([p['columns'] for p in pp],1)
        orth=float((pstar.double().T@pstar.double()-torch.eye(self.d,device='cuda',dtype=torch.float64)).abs().max());assert orth<1e-5
        beta=self.beta(pp,cfg['beta_bits']);inv,storage=inventory(self.ds,cfg)
        actual=sum(p['code_bytes']+p['scale_bytes'] for p in pp)+(0 if beta is None else beta.nbytes)
        expected=sum(r['bytes'] for r in inv if r['name'].startswith('segment_') or r['name']=='beta');assert actual==expected
        estimate=self.center.copy()
        for part in pp:estimate+=part['contribution']
        if beta is not None:estimate+=np.where(self.pair_physical>=0,beta[np.maximum(self.pair_physical,0)].astype(np.float32),0)
        assert np.isfinite(estimate).all() and (estimate[self.pair_physical<0]==0).all()
        head=self.center+pp[0]['contribution'];metrics={};blocks=[]
        for kind,start,end in [('random',0,100000),('neighbor',100000,len(estimate))]:
            e=estimate[start:end].astype(np.float64)-self.truth[start:end].astype(np.float64)
            h=head[start:end].astype(np.float64)-self.truth[start:end].astype(np.float64)
            sse=se=hsse=0.
            for st in range(0,len(e),2048):
                error=e[st:st+2048];he=h[st:st+2048];ss=float(np.dot(error,error));signed=float(error.sum());hh=float(np.dot(he,he))
                blocks.append(dict(pair_kind=kind,start=st,count=len(error),squared_error_sum=ss,signed_error_sum=signed,head_squared_error_sum=hh))
                sse+=ss;se+=signed;hsse+=hh
            metrics[kind+'_rmse']=(sse/len(e))**.5;metrics[kind+'_mean_error']=se/len(e)
            metrics['head_only_'+kind+'_rmse']=(hsse/len(e))**.5
        native=archived(self.ds,'rabitq_individual')
        ratios={kind+'_rmse_ratio_vs_rabitq':metrics[kind+'_rmse']/native[kind+'_rmse'] for kind in ('random','neighbor')}
        row=dict(**cfg,**metrics,**ratios,pass_memory=storage['mem_ratio_vs_rabitq']<=1,
            pass_error=ratios['neighbor_rmse_ratio_vs_rabitq']<1,
            passing=storage['mem_ratio_vs_rabitq']<=1 and ratios['neighbor_rmse_ratio_vs_rabitq']<1,
            orthogonality_max_error=orth,pstar_sha256=array_sha(pstar.cpu().numpy()),segment_ids=';'.join(p['key'] for p in pp),
            beta_sha256=None if beta is None else array_sha(beta),beta_maxabs=0 if beta is None else float(np.abs(beta).max()))
        folder=self.dest/'configs'/cid;dump(folder/'RESULT.json',row)
        write_csv(folder/'ERROR_BLOCKS.csv',blocks);write_csv(folder/'INVENTORY.csv',inv)
        self.results.append(row);write_csv(self.dest/'RESULTS.csv',self.results)
        return row

    def materialize(self,cfg):
        pp=[self.segment(*s) for s in segments(cfg)];reps=[]
        for p in pp:
            if p['hi']==p['lo']:reps.append(None);continue
            rep,_=self.build_rep(p['columns'],p['bits'])
            code=rep if p['bits']==16 else rep['code']
            assert array_sha(code.cpu().numpy())==p['codes_sha256']
            if p['bits']!=16:assert array_sha(rep['scale'].cpu().numpy())==p['scales_sha256']
            reps.append(rep)
        beta=self.beta(pp,cfg['beta_bits'])
        assert array_sha(beta)==cfg['beta_sha256']
        return pp,reps,gpu(beta)

def ranking(row):return row['neighbor_rmse'],row['resident_bytes'],row['config_id']

@torch.no_grad()
def run(ds):
    configure();ctx=Context(ds);accepted,excluded=grid(ds)
    main=[ctx.evaluate(cfg) for cfg in accepted]
    passed=[r for r in main if r['passing']]
    target=min(passed or main,key=ranking)
    ablation=[]
    for phase,rotation,beta in [('ablation_none',False,0),('ablation_beta',False,32),('ablation_beta_rot',True,32)]:
        ablation.append(ctx.evaluate(variant(ds,target,phase,rotation,beta)))
    half=ctx.evaluate(variant(ds,target,'beta16',beta_bits=16))
    selected={}
    for line in (['A','B'] if ds=='LAION' else ['A']):
        candidates=[r for r in passed if r['line']==line]
        selected[line]=min(candidates,key=ranking) if candidates else None
    dump(ctx.dest/'SELECTIONS.json',dict(best_core=target,core_target_passed=bool(passed),
        ablation_ids=[r['config_id'] for r in ablation],beta16_id=half['config_id'],recall_selected=selected))
    from .retrieval import check
    recall=check(ctx,[r for r in selected.values() if r is not None])
    write_csv(ctx.dest/'RECALL.csv',recall,fields=None if recall else ['dataset','config_id','eligible'])
    dump(ctx.dest/'COMPLETE.json',dict(status='pass',grid_configurations=len(main),total_records=len(ctx.results),
        excluded=len(excluded),unique_segments=len(ctx.parts),recall_checks=len(recall),source_hashes=sources()))
    ctx.progress('complete',grid_configurations=len(main),recall_checks=len(recall))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=DATASETS);args=ap.parse_args();run(args.dataset)
