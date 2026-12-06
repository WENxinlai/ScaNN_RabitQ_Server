"""Small interface/precision gate, independent of formal performance records."""
import torch
from .common import *
from .query import quality, search, parameters
from baseline.stpq import cuda_v2, baselines_cuda as controls
from baseline.stpq.build_decoupled import build

@torch.no_grad()
def main():
    configure();cuda_v2.extension();rows=[]
    for ds,d in [('SIFT',128),('LAION',512),('GIST',960)]:
        # Enough base-only rows for the existing 100K PCA training convention.
        x=torch.nn.functional.normalize(torch.randn(100032,d,device='cuda'),dim=1)
        c=x[:64].clone();labels=(x@c.T).argmax(1);q=x[64:1064].clone()
        if ds!='SIFT':
            idx,_=build(x,c,labels,parameters(ds)[0]);r=quality(idx,q,ds,'ours')
            rows.append(dict(dataset=ds,method='stpq',**r));del idx;clean()
        idx,_=controls.build(x,c,labels,'fp16');idx['ds']=ds
        ids,s,_=search(idx,q[:1000],64,ds,'fp16')
        ref=q.half().float()@x.half().float().T;v,i=ref.topk(10,1)
        same=torch.equal(i.sort(1).values,ids.sort(1).values)
        # Near-ties may swap; selected-score excess establishes precision.
        scoreerr=float((s-ref.gather(1,ids.long())).abs().max())
        cutofferr=float((v[:,-1]-ref.gather(1,ids.long()).min(1).values).clamp_min(0).max())
        assert scoreerr<3e-5 and cutofferr<3e-5,(ds,scoreerr,cutofferr)
        rows.append(dict(dataset=ds,method='fp16',ids_equal=same,score_error=scoreerr,cutoff_error=cutofferr))
        del idx,ref,v,i,ids,s;clean()
        idx,_=controls.build(x,c,labels,'rabitq');idx['ds']=ds
        ids,s,_=controls.search(idx,q[:1000],64);check_ids(ids.cpu().numpy(),len(x))
        assert torch.isfinite(s).all()
        # Independent dense arithmetic with the same half query rotation and metadata.
        qr=q.half()@idx['p'];bias=(qr.sum(1,keepdim=True)*127.5).half()
        code_ip=qr.float()@idx['codes'].float().T
        lc=labels[idx['originals'].long()]
        ref=(code_ip-bias.float())*idx['scales'].float()[None]*idx['norms'].float()[None]+(q@c.T)[:,lc]
        refids=idx['originals'][ref.topk(10,1).indices]
        overlap=recall(ids.cpu().numpy(),refids.cpu().numpy())
        assert overlap>.995,(ds,overlap)
        rows.append(dict(dataset=ds,method='rabitq',dense_reference_overlap=overlap))
        del x,c,labels,q,idx,ids,s,qr,bias,code_ip,ref,refids;clean()
        dump(OUT/'setup/QUERY_CORRECTNESS.json',dict(status='in_progress',checks=rows))
    dump(OUT/'setup/QUERY_CORRECTNESS.json',dict(status='passed',checks=rows))

if __name__=='__main__':main()
