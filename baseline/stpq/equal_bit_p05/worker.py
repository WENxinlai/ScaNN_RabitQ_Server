import argparse
import gc
import json
import numpy as np
import torch
from .common import *
from .codec import encode,dot
from baseline.stpq.equal_bit_offline.quantization import random_orthogonal

def gpu(a):return torch.from_numpy(np.array(a,copy=True)).cuda()

class Context:
    def __init__(self,ds):
        self.ds=ds;self.dest=OUT/ds;self.dest.mkdir(parents=True,exist_ok=True)
        arrays,cn,ln,self.pairs,hashes=p0.verified_inputs(ds)
        self.x,self.q,self.c=map(gpu,(arrays[0],arrays[1],cn));self.labels=gpu(ln).long()
        self.n,self.d=self.x.shape;assert self.n==NS[ds] and self.d==DIMS[ds]
        self.mapping=torch.where(self.x.square().sum(1)>0)[0];self.zeros=torch.where(self.x.square().sum(1)==0)[0]
        assert len(self.zeros)==(10 if ds=='GIST' else 0)
        self.inverse=torch.full((self.n,),-1,device='cuda',dtype=torch.long)
        self.inverse[self.mapping]=torch.arange(len(self.mapping),device='cuda')
        cache=p0.CACHE/ds/'pca.npz';manifest=json.loads((cache.parent/'pca_manifest.json').read_text())
        assert file_sha(cache)==manifest['file_sha256'] and manifest['inputs']==hashes
        pca=np.load(cache);sample=np.random.default_rng(100).choice(len(self.mapping),100000,replace=False)
        assert np.array_equal(pca['sample_ids'],sample) and array_sha(sample)==manifest['sample_ids_sha256']
        baseline=json.loads((p0.OUT/ds/'BASELINE_REPRODUCTION.json').read_text())
        assert baseline['status']=='pass' and array_sha(pca['p'])==baseline['p_sha256']
        self.p=gpu(pca['p']);self.parts={};self.results=[]
        self.qids=np.concatenate((self.pairs['random_query'],np.repeat(np.arange(len(self.q)),100)))
        self.dbids=np.concatenate((self.pairs['random_db'],self.pairs['gt'].reshape(-1)))
        self.truth=np.empty(len(self.qids),np.float32);self.center=np.empty_like(self.truth)
        for st in range(0,len(self.qids),2048):
            qi=gpu(self.qids[st:st+2048]).long();db=gpu(self.dbids[st:st+2048]).long()
            self.truth[st:st+len(qi)]=(self.q[qi]*self.x[db]).sum(1).cpu().numpy()
            correction=(self.q[qi]*self.c[self.labels[db]]).sum(1)
            self.center[st:st+len(qi)]=torch.where(self.inverse[db]>=0,correction,0).cpu().numpy()
        dump(self.dest/'INPUTS.json',dict(**hashes,pca_file_sha256=file_sha(cache),pca_sha256=baseline['p_sha256'],
            pca_sample_ids_sha256=array_sha(sample),n=self.n,d=self.d,n_queries=len(self.q),zero_ids=self.zeros.cpu().tolist()))

    def progress(self,stage,**kw):
        row=dict(dataset=self.ds,stage=stage,**kw);dump(self.dest/'PROGRESS.json',row);print(json.dumps(row),flush=True)

    def segment(self,lo,hi,bits,rounds):
        key=f'{lo}_{hi}_bits{bits}_caq{rounds}'
        if key in self.parts:return self.parts[key]
        self.progress('segment',segment=key)
        width=hi-lo
        cols=self.p[:,lo:hi].clone()
        if width and bits!=16:cols=cols@random_orthogonal(width,'cuda')
        part=dict(key=key,lo=lo,hi=hi,bits=bits,caq_rounds=rounds,columns=cols,
                  contribution=np.zeros(len(self.qids),np.float32),code_bytes=0,factor_bytes=0)
        info={}
        if width and bits:
            raw=torch.empty((len(self.mapping),width),device='cuda')
            for st in range(0,len(raw),16384):
                ids=self.mapping[st:st+16384]
                raw[st:st+len(ids)]=(self.x[ids]-self.c[self.labels[ids]])@cols
            if bits==16:
                rep=raw.half();part['code_bytes']=rep.numel()*rep.element_size()
                part['codes_sha256']=array_sha(rep.cpu().numpy())
            else:
                rep,info=encode(raw,bits,rounds)
                part['code_bytes']=rep['code'].numel();part['factor_bytes']=rep['factor'].numel()*4
                part['codes_sha256']=array_sha(rep['code'].cpu().numpy())
                part['factors_sha256']=array_sha(rep['factor'].cpu().numpy())
            del raw;gc.collect();torch.cuda.empty_cache()
            qr=self.q@cols
            for st in range(0,len(self.qids),2048):
                qi=gpu(self.qids[st:st+2048]).long();db=gpu(self.dbids[st:st+2048]).long()
                physical=self.inverse[db];row=physical.clamp_min(0)
                if bits==16:score=(qr[qi]*rep[row].float()).sum(1)
                else:score=dot(qr[qi],rep,row)
                score=torch.where(physical>=0,score,0)
                assert bool(torch.isfinite(score).all())
                part['contribution'][st:st+len(qi)]=score.cpu().numpy()
            del rep,qr;gc.collect();torch.cuda.empty_cache()
        part['columns_sha256']=array_sha(cols.cpu().numpy())
        part['contribution_sha256']=array_sha(part['contribution'])
        # Only score-cache reuse, never an index reused instead of a required fresh variant.
        self.parts[key]=part
        public={k:v for k,v in part.items() if k not in ('columns','contribution')}
        dump(self.dest/'segments'/f'{key}.json',dict(**public,quantizer=info))
        return part

    def evaluate(self,cfg):
        cid=cfg['config_id'];self.progress('configuration',config_id=cid,completed=len(self.results))
        pp=[self.segment(*s) for s in segments(cfg,self.d)]
        pstar=torch.cat([p['columns'] for p in pp],1)
        orth=float((pstar.double().T@pstar.double()-torch.eye(self.d,device='cuda',dtype=torch.float64)).abs().max())
        assert orth<1e-5
        inv,storage=inventory(self.ds,cfg)
        expected=sum(r['bytes'] for r in inv if r['name'].startswith('segment_'))
        actual=sum(p['code_bytes']+p['factor_bytes'] for p in pp);assert actual==expected,(actual,expected)
        estimate=self.center.copy()
        for part in pp:estimate+=part['contribution']
        head=self.center+pp[0]['contribution'];metrics={};blocks=[]
        for kind,start,end in [('random',0,100000),('neighbor',100000,len(estimate))]:
            error=estimate[start:end].astype(np.float64)-self.truth[start:end].astype(np.float64)
            herror=head[start:end].astype(np.float64)-self.truth[start:end].astype(np.float64)
            sse=se=hsse=0.
            for st in range(0,len(error),2048):
                e=error[st:st+2048];h=herror[st:st+2048]
                ss=float(np.dot(e,e));signed=float(e.sum());hh=float(np.dot(h,h))
                blocks.append(dict(pair_kind=kind,start=st,count=len(e),squared_error_sum=ss,
                    signed_error_sum=signed,head_squared_error_sum=hh))
                sse+=ss;se+=signed;hsse+=hh
            metrics[kind+'_rmse']=(sse/len(error))**.5;metrics[kind+'_mean_error']=se/len(error)
            metrics['head_only_'+kind+'_rmse']=(hsse/len(error))**.5
        native=archived(self.ds,'rabitq_individual')
        ratio=metrics['neighbor_rmse']/native['neighbor_rmse']
        row=dict(**cfg,**metrics,neighbor_rmse_ratio_vs_rabitq=ratio,
            pass_memory=storage['mem_ratio_vs_rabitq']<=1,pass_error=ratio<1,
            passing=storage['mem_ratio_vs_rabitq']<=1 and ratio<1,
            orthogonality_max_error=orth,pstar_sha256=array_sha(pstar.cpu().numpy()),
            segment_ids=';'.join(p['key'] for p in pp))
        dest=self.dest/'configs'/cid;dump(dest/'RESULT.json',row)
        write_csv(dest/'ERROR_BLOCKS.csv',blocks);write_csv(dest/'INVENTORY.csv',inv)
        self.results.append(row);write_csv(self.dest/'RESULTS.csv',self.results)

@torch.no_grad()
def run(ds):
    configure();ctx=Context(ds);accepted,excluded=grid(ds)
    for row in accepted:ctx.evaluate(row)
    dump(ctx.dest/'COMPLETE.json',dict(status='pass',configurations=len(accepted),excluded=len(excluded),
        unique_segments=len(ctx.parts),source_hashes=sources()))
    ctx.progress('complete',configurations=len(accepted))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=DATASETS);args=ap.parse_args();run(args.dataset)
