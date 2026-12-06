"""Small GPU checks for selection, grouping, tail quantization and fresh GT."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from final_stage1 import select, local_scan, merge, rerank, quantize, exact_gt, choose, fit, Config


@torch.no_grad()
def main():
    import prepare_text_stage1 as prep
    from unittest.mock import patch
    # Exercise the actual split implementation with a forced cross-split duplicate.
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp); folder=root/'cache/COHERE';folder.mkdir(parents=True)
        raw=np.random.default_rng(3).normal(size=(100,8)).astype('float32')
        perm=np.random.default_rng(100).permutation(100)
        raw[perm[50]]=raw[perm[0]]
        path=folder/'source_prefix.fbin'
        with path.open('wb') as f:
            f.write(np.array([100,8],dtype='<u4').tobytes());f.write(raw.tobytes())
        with patch.object(prep,'CACHE',root/'cache'),patch.object(prep,'OUT',root/'out'),patch.object(prep,'download',return_value=(path,100,8)):
            prep.prepare('COHERE',nbase=50,nq=10,rows=100)
        import json
        manifest=json.loads((folder/'SPLIT.json').read_text())
        assert manifest['excluded_query_duplicates']>=1
        arrays=[np.load(folder/name) for name in ['base.npy','validation.npy','test.npy']]
        keys=[set(row.tobytes() for row in arr) for arr in arrays]
        assert not keys[0]&keys[1] and not keys[0]&keys[2] and not keys[1]&keys[2]
    torch.manual_seed(100); torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    device='cuda'; n,d,nq,k=513,64,13,8
    x=torch.nn.functional.normalize(torch.randn(n,d,device=device),dim=1)
    q=torch.nn.functional.normalize(torch.randn(nq,d,device=device),dim=1)
    z=fit(x,Config(method='spherical',k=k,max_iters=3,reference_tol=0.))
    assert len(z['metadata']['history'])==3
    assert torch.equal(z['labels'],(x@z['centers'].T).argmax(1))
    order=z['order'].cpu().numpy(); offset=z['offsets'].cpu().numpy()
    cs=q@z['centers'].T; cl=cs.topk(4,dim=1).indices.cpu().numpy()
    ranks=np.full((k,nq),4,np.int16)
    for rank in range(4):ranks[cl[:,rank],np.arange(nq)]=rank
    xh=x.half();qh=q.half()
    ss,ii=local_scan(xh,qh,order,offset,ranks,16)
    got=merge(ss,ii,4,16,10)
    scores=qh.float()@xh.float().T
    labels=z['labels'].cpu().numpy()
    mask=np.stack([np.isin(labels,cc) for cc in cl])
    scores.masked_fill_(~torch.as_tensor(mask,device=device),-torch.inf)
    ref=select(scores,torch.arange(n,device=device).expand(nq,-1),10)[1].cpu().numpy()
    assert np.array_equal(got,ref)
    result=rerank(merge(ss,ii,4,16,32),qh,xh)
    assert np.array_equal(result,ref)
    decoded,code,scale=quantize(torch.cat((torch.zeros(3,35,device=device),torch.randn(4,35,device=device))),8)
    assert decoded.shape==(7,35) and code.shape==(7,2,32) and scale.shape==(7,2)
    assert torch.isfinite(decoded).all() and decoded[:3].abs().max()==0
    assert code.min()>=-127 and code.max()<=127
    with tempfile.TemporaryDirectory() as temp:
        gt=exact_gt(x,q,Path(temp),'test',lambda *args,**kw:None)
        dense=select(q@x.T,torch.arange(n,device=device).expand(nq,-1),10)[1].cpu().numpy()
        assert np.array_equal(gt,dense)
    # Deterministic ID tie rule including GT chunk boundary.
    from final_stage1 import block_top10
    s=torch.ones(1,30,device=device)
    assert torch.equal(block_top10(s,100)[1],torch.arange(100,110,device=device)[None])
    rows=[dict(D_head=32,R=64,local_k=16,delta_recall=.002,dimension_speedup=2) for _ in range(8)]
    assert choose(rows)['D_head']==32
    rows[0]['delta_recall']=.004;assert choose(rows) is None
    print('PASS: spherical final assignment, grouped scan/merge/rerank, 8-bit zero/padded groups, exact GT/FP64 audit, ties, selection gates',flush=True)


if __name__=='__main__':main()
