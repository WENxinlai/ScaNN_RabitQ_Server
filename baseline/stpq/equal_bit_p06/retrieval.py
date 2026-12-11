"""One confirmed-budget check, no timing or parameter sweep."""
import gc
import json
import numpy as np
import torch
from .common import *
from .codec import decode,dot
from .worker import gpu
from baseline.stpq.equal_bit_offline.evaluate import topk
from baseline.stpq.fixed_cuvs_partition.ours import route

class Scanner:
    def __init__(self,ctx):
        self.ctx=ctx;self.tc,self.r,self.lk=RETRIEVAL[ctx.ds]
        cl,_=route(ctx.c,ctx.c.square().sum(1),ctx.q,self.tc)
        self.clusters=cl.cpu().numpy();self.cs=ctx.q@ctx.c.T
        self.ranks=np.full((len(ctx.c),len(ctx.q)),-1,np.int16)
        for j in range(self.tc):self.ranks[self.clusters[:,j],np.arange(len(ctx.q))]=j
        self.order=torch.argsort(ctx.lenc,stable=True).cpu().numpy()
        counts=np.bincount(ctx.lenc.cpu().numpy(),minlength=len(ctx.c));self.offset=np.r_[0,counts.cumsum()]
        self.zero_queries=(ctx.q.square().sum(1)==0).cpu().numpy()

    def scan(self,vectors,query,k,r,center):
        ctx=self.ctx;nq=len(query);tc=self.tc
        ss=np.full((nq,tc,k),-np.inf,np.float32);ii=np.full((nq,tc,k),-1,np.int32)
        for cid in range(len(ctx.c)):
            qis=np.flatnonzero(self.ranks[cid]>=0);xis=self.order[self.offset[cid]:self.offset[cid+1]]
            if not len(qis) or not len(xis):continue
            for start in range(0,len(qis),256):
                qi=qis[start:start+256];qt=torch.as_tensor(qi,device='cuda')
                best_s=torch.empty((len(qi),0),device='cuda');best_i=torch.empty((len(qi),0),device='cuda',dtype=torch.long)
                for xs in range(0,len(xis),2048):
                    physical=torch.as_tensor(xis[xs:xs+2048],device='cuda')
                    score=query[qt].float()@vectors[physical].float().T
                    if center:score+=self.cs[qt,cid,None]
                    ids=ctx.mapping[physical].expand(len(qi),-1)
                    best_s,best_i=topk(torch.cat((best_s,score),1),torch.cat((best_i,ids),1),k)
                ss[qi,self.ranks[cid,qi]]=best_s.cpu().numpy();ii[qi,self.ranks[cid,qi]]=best_i.cpu().numpy()
            if cid%500==0:ctx.progress('recall_scan',cluster=cid,full_fp16=not center)
        selected=[];scores=[]
        for start in range(0,nq,128):
            s=gpu(ss[start:start+128].reshape(-1,tc*k));i=gpu(ii[start:start+128].reshape(-1,tc*k)).long()
            sv,si=topk(s,i,r);scores.append(sv.cpu().numpy());selected.append(si.cpu().numpy())
        return np.concatenate(scores),np.concatenate(selected)

    def finish(self,scores,ids,start):
        if len(self.ctx.zeros):
            scores=torch.cat((scores,torch.zeros((len(ids),len(self.ctx.zeros)),device='cuda')),1)
            ids=torch.cat((ids,self.ctx.zeros[None].expand(len(ids),-1)),1)
        _,out=topk(scores,ids,10);out=out.cpu().numpy()
        out[self.zero_queries[start:start+len(out)]]=np.arange(10)
        return out

    def full_fp16(self):
        s,i=self.scan(self.ctx.x[self.ctx.mapping].half(),self.ctx.q.half(),10,10,False)
        out=self.finish(gpu(s),gpu(i).long(),0)
        return float((out[:,:,None]==self.ctx.gt[:,None,:]).any(2).mean())

    def selected(self,cfg,baseline):
        ctx=self.ctx;parts,reps,beta=ctx.materialize(cfg);h=cfg['dims'][0]
        head=torch.empty((len(ctx.mapping),h),device='cuda',dtype=torch.half)
        for st in range(0,len(head),16384):head[st:st+16384]=decode(reps[0],slice(st,st+16384)).half()
        _,ci=self.scan(head,(ctx.q@parts[0]['columns']).half(),self.lk,self.r,True)
        del head;gc.collect();torch.cuda.empty_cache()
        qp=[ctx.q@part['columns'] for part in parts];outputs=[]
        for start in range(0,len(ctx.q),32):
            ids=gpu(ci[start:start+32]).long();safe=ids.clamp_min(0);physical=ctx.inverse[safe].clamp_min(0)
            nq=len(ids);q=ctx.q[start:start+nq,None,:].expand(-1,self.r,-1).reshape(-1,ctx.d)
            cc=ctx.c[ctx.labels[safe.flatten()]]
            score=(q*cc).sum(1)
            for part,rep,qr in zip(parts,reps,qp):
                if rep is None:continue
                queries=qr[start:start+nq,None,:].expand(-1,self.r,-1).reshape(-1,part['hi']-part['lo'])
                rows=physical.flatten()
                if part['bits']==16:score+=(queries*rep[rows].float()).sum(1)
                else:score+=dot(queries,rep,rows)
            score=score.reshape(nq,self.r)+beta[physical].float()
            score=score.masked_fill(ids<0,-torch.inf)
            outputs.append(self.finish(score,ids,start))
        out=np.concatenate(outputs);coverage=float((ci[:,:,None]==ctx.gt[:,None,:]).any(1).mean())
        recall=float((out[:,:,None]==ctx.gt[:,None,:]).any(2).mean());loss=(baseline-recall)*100
        result=dict(dataset=ctx.ds,config_id=cfg['config_id'],line=cfg['line'],top_c=self.tc,R=self.r,local_k=self.lk,
            n_queries=len(ctx.q),stage1_recall10_in_R=coverage,final_recall10=recall,fp16_baseline_recall10=baseline,
            delta_recall_pp=loss,p1_candidate=cfg['passing'] and loss<=.20,
            candidates_sha256=array_sha(ci),top10_sha256=array_sha(out),route_sha256=array_sha(self.clusters),
            stage1_beta_used=False,stage1_operand_dtype='FP16',stage2_estimator_dtype='FP32')
        dump(ctx.dest/'recall'/f'{cfg["config_id"]}.json',result)
        del reps,beta,parts,qp;gc.collect();torch.cuda.empty_cache();return result

@torch.no_grad()
def check(ctx,selected):
    if not selected:
        dump(ctx.dest/'RECALL_STATUS.json',dict(status='not_eligible',reason='No core-passing configuration in eligible line'))
        return []
    scanner=Scanner(ctx);baseline=scanner.full_fp16()
    prior=json.loads((p0.OUT/ctx.ds/'FP16_BASELINE.json').read_text())['recall'][str(scanner.tc)]
    dump(ctx.dest/'FP16_BASELINE.json',dict(recall=baseline,top_c=scanner.tc,prior_p0_recall=prior,
        difference_pp=(baseline-prior)*100,route_sha256=array_sha(scanner.clusters)))
    results=[scanner.selected(cfg,baseline) for cfg in selected]
    dump(ctx.dest/'RECALL_STATUS.json',dict(status='complete',checks=len(results)))
    return results
