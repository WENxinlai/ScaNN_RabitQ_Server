"""Independent end-to-end PyTorch audit on held-out LAION real queries."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'baseline/stpq')]
import numpy as np
import torch
import bench_cuda_v2 as bench
from decoupled_feasibility import local_scan,merge,rerank,coverage
from offline_feasibility import dump

@torch.no_grad()
def run():
    torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
    xn,qn,gt,cn,ln,_=bench.load_data('LAION')
    # Fixed spread through test queries; independent of outcomes.
    sample=np.linspace(0,9999,128,dtype=int);q=torch.from_numpy(qn[sample].copy()).cuda();gt=gt[sample]
    idx=torch.load(bench.CACHE/'LAION_decoupled.pt',map_location='cuda',weights_only=False)
    labels=torch.from_numpy(ln.astype(np.int64)).cuda();order=idx['originals'].long();on=order.cpu().numpy()
    qr=(q@idx['p']).half();cs=q@idx['centers'].T;cl=cs.topk(128,dim=1).indices.cpu().numpy()
    ranks=np.full((len(cn),len(q)),128,np.int16)
    for j in range(128):ranks[cl[:,j],np.arange(len(q))]=j
    head=torch.empty_like(idx['head']);head[order]=idx['head']
    ss,ii=local_scan(head,qr[:,:idx['dh']],on,idx['offsets'].cpu().numpy(),ranks,128,cs)
    representation=torch.empty((len(xn),512),device='cuda',dtype=torch.half)
    for st in range(0,len(xn),16384):
        end=st+16384;tail=(idx['tail'][st:end].float()*idx['scales'][st:end].float().repeat_interleave(32,-1)).half()
        representation[order[st:end]]=torch.cat([idx['head'][st:end],tail],1)
    rows=[]
    for tc in (32,64,128):
        for lk in (16,32,128):
            candidates=merge(ss,ii,tc,lk,128);reference=rerank(candidates,qr,representation,labels,cs)
            ids,s,ex=bench.v2.search(idx,q,tc,128,lk,details=True)
            actual=ids.cpu().numpy();short=idx['originals'][ex['candidates'].long()].cpu().numpy()
            row=dict(top_c=tc,local_k=lk,candidate_equal_fraction=float(np.all(np.sort(short,1)==np.sort(candidates,1),1).mean()),
                     final_id_equal_fraction=float(np.all(np.sort(actual,1)==np.sort(reference,1),1).mean()),recall=coverage(actual,gt),torch_recall=coverage(reference,gt))
            rows.append(row);print(row,flush=True)
            dump(bench.OUT/'LAION/PYTORCH_FULL_AUDIT.json',dict(query_ids=sample.tolist(),rows=rows,passed=all(r['final_id_equal_fraction']==1 and r['recall']==r['torch_recall'] for r in rows)))
            assert row['final_id_equal_fraction']==1 and row['recall']==row['torch_recall'],row

if __name__=='__main__':run()
