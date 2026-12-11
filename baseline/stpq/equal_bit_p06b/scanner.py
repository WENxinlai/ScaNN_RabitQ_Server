"""FP16-operand offline scans; no CUDA changes and no timing."""
import numpy as np
import torch
from .common import array_sha
from .context import gpu
from baseline.stpq.equal_bit_p06.retrieval import Scanner as OriginalScanner
from baseline.stpq.equal_bit_offline.evaluate import topk
from baseline.stpq.equal_bit_p06.codec import dot

def merge(local_scores,local_ids,k,r,device='cuda'):
    scores=[];ids=[]
    for start in range(0,len(local_scores),128):
        ss=torch.from_numpy(local_scores[start:start+128,:,:k].copy()).to(device).flatten(1)
        ii=torch.from_numpy(local_ids[start:start+128,:,:k].copy()).to(device).long().flatten(1)
        s,i=topk(ss,ii,r);scores.append(s.cpu().numpy());ids.append(i.cpu().numpy())
    return np.concatenate(scores),np.concatenate(ids)

class Scanner(OriginalScanner):
    def local_scan(self,head,query,beta_head,k):
        ctx=self.ctx;nq=len(query)
        ss=np.full((nq,self.tc,k),-np.inf,np.float32);ii=np.full((nq,self.tc,k),-1,np.int32)
        for cid in range(len(ctx.c)):
            qis=np.flatnonzero(self.ranks[cid]>=0);xis=self.order[self.offset[cid]:self.offset[cid+1]]
            if not len(qis) or not len(xis):continue
            for start in range(0,len(qis),256):
                qi=qis[start:start+256];qt=torch.as_tensor(qi,device='cuda')
                best_s=torch.empty((len(qi),0),device='cuda');best_i=torch.empty((len(qi),0),device='cuda',dtype=torch.long)
                for xs in range(0,len(xis),2048):
                    physical=torch.as_tensor(xis[xs:xs+2048],device='cuda')
                    score=query[qt].float()@head[physical].float().T
                    score+=self.cs[qt,cid,None]
                    if beta_head is not None:score+=beta_head[physical].float()[None,:]
                    ids=ctx.mapping[physical].expand(len(qi),-1)
                    best_s,best_i=topk(torch.cat((best_s,score),1),torch.cat((best_i,ids),1),k)
                ss[qi,self.ranks[cid,qi]]=best_s.cpu().numpy();ii[qi,self.ranks[cid,qi]]=best_i.cpu().numpy()
            if cid%500==0:ctx.progress('stage1_scan',cluster=cid,beta_head=beta_head is not None,k=k)
        return ss,ii

    def rerank(self,parts,reps,beta_total,ci):
        ctx=self.ctx;r=ci.shape[1];qp=[ctx.q@p['columns'] for p in parts];outputs=[]
        for start in range(0,len(ctx.q),32):
            ids=gpu(ci[start:start+32]).long();safe=ids.clamp_min(0);physical=ctx.inverse[safe].clamp_min(0)
            nq=len(ids);q=ctx.q[start:start+nq,None,:].expand(-1,r,-1).reshape(-1,ctx.d)
            cc=ctx.c[ctx.labels[safe.flatten()]];score=(q*cc).sum(1)
            for part,rep,qr in zip(parts,reps,qp):
                if rep is None:continue
                queries=qr[start:start+nq,None,:].expand(-1,r,-1).reshape(-1,part['hi']-part['lo'])
                rows=physical.flatten()
                if part['bits']==16:score+=(queries*rep[rows].float()).sum(1)
                else:score+=dot(queries,rep,rows)
            score=score.reshape(nq,r)+beta_total[physical].float()
            score=score.masked_fill(ids<0,-torch.inf)
            outputs.append(self.finish(score,ids,start))
        out=np.concatenate(outputs)
        stage1_hits=int((ci[:,:,None]==ctx.gt[:,None,:]).any(1).sum())
        final_hits=int((out[:,:,None]==ctx.gt[:,None,:]).any(2).sum())
        denominator=len(ctx.q)*10;coverage=stage1_hits/denominator;recall=final_hits/denominator
        return dict(stage1_recall10_in_R=coverage,final_recall10=recall,stage2_net_loss_pp=(coverage-recall)*100,
                    stage1_gt_hits=stage1_hits,final_gt_hits=final_hits,gt_denominator=denominator,
                    candidates_sha256=array_sha(ci),top10_sha256=array_sha(out))
