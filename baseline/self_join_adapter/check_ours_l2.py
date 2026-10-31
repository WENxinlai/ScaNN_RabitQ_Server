"""Small, untimed correctness gates; no performance sweep is run here."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from . import l2_scan, ours_l2
from .runner import load_sift, quality, write, Monitor
import os


@torch.no_grad()
def local_scan_checks():
    from baseline.query_kernels import routing
    torch.manual_seed(320)
    lengths = [0,1,9,10,11,17,33]
    n, nq, nc = sum(lengths), 65, len(lengths)
    offsets = torch.tensor([0]+list(np.cumsum(lengths)),device='cuda',dtype=torch.int32)
    original = torch.randperm(n,device='cuda').int()
    codes = torch.randint(0,16,(n,128),device='cuda',dtype=torch.uint8)
    qr = (torch.randint(0,8,(nq,128),device='cuda').float()/16).half()
    scales = torch.full((n,),1/64,device='cuda',dtype=torch.float16)
    norms = torch.ones(n,device='cuda',dtype=torch.float16)
    bias = torch.zeros((nq,1),device='cuda',dtype=torch.float16)
    # Deliberately nonconstant penalties: dropping this term changes ranking.
    penalty = torch.arange(n,device='cuda',dtype=torch.float32)/4
    self_ids = torch.arange(nq,device='cuda',dtype=torch.int32)
    selected = torch.arange(nc,device='cuda',dtype=torch.int32).expand(nq,-1).contiguous()
    coarse = torch.zeros((nq,nc),device='cuda')
    qids,ranks,ptrs,clusters,sorted_scores = routing.prepare(selected,coarse,nc)
    expected_scores = np.full((nq,nc*10),-1e9,dtype=np.float32)
    expected_ids = np.full((nq,nc*10),-1,dtype=np.int32)
    dot = qr.cpu().double().numpy() @ codes.cpu().double().numpy().T / 64
    scored = dot-penalty.cpu().numpy()[None,:]
    oi = original.cpu().numpy()
    for row in range(nq):
        for c,(lo,hi) in enumerate(zip(offsets.cpu().tolist()[:-1],offsets.cpu().tolist()[1:])):
            valid = np.arange(lo,hi)[oi[lo:hi] != row]
            take = valid[np.argsort(-scored[row,valid],kind='stable')[:10]]
            expected_scores[row,c*10:c*10+len(take)] = scored[row,take]
            expected_ids[row,c*10:c*10+len(take)] = oi[take]
    results = []
    for tile in (32,64):
        scores,ids = l2_scan.launch(tile,codes,offsets,qr,qids,ranks,ptrs,clusters,
            scales,norms,bias,sorted_scores,original,penalty,self_ids,nc)
        np.testing.assert_array_equal(ids.cpu(),expected_ids)
        np.testing.assert_array_equal(scores.cpu(),expected_scores)
        results.append(dict(tile=tile,queries=nq,candidate_count=n,clusters=nc,
            local_ids_exact=True,local_scores_exact=True,empty_small_partial_clusters=True,
            self_excluded_before_local_selection=True))
    # Invalid, self, duplicates, equal distance with original-ID tie breaking.
    raw = torch.zeros((20,128),device='cuda')
    raw[:,0] = torch.arange(20,device='cuda')
    raw[2] = raw[1]  # distinct duplicate ID remains a valid neighbor
    rows = torch.tensor([1],device='cuda',dtype=torch.int32)
    candidates = torch.tensor([[1,2,2,-1,40,3,0,4,5,6,7,8,9,10,11]],device='cuda')
    ids,dist = ours_l2.rerank(raw,rows,candidates)
    np.testing.assert_array_equal(ids.cpu(),[[2,0,3,4,5,6,7,8,9,10]])
    np.testing.assert_array_equal(dist.cpu(),[[0,1,4,9,16,25,36,49,64,81]])
    # L2 and IP ranking differ when norm varies; global scaling preserves L2.
    q = np.array([1.,0.]); x = np.array([[2.,0.],[100.,0.]])
    assert np.argmax(x@q)==1
    assert np.argmax(x@q-0.5*(x*x).sum(1))==0
    assert np.argmax((x/512)@(q/512)-0.5*((x/512)**2).sum(1))==0
    return results


@torch.no_grad()
def sift_check():
    x = load_sift(4096)
    x[-16:] = x[:16]  # exclude self IDs, retain identical vectors at other IDs
    raw = torch.from_numpy(x).cuda()
    index, _ = ours_l2.build(raw,clusters=32,iterations=10)
    base = x.astype(np.float64)
    norm = (base*base).sum(1)
    d = norm[:,None]+norm[None,:]-2*(base@base.T)
    np.fill_diagonal(d,np.inf)
    gt = np.argsort(d,axis=1,kind='stable')[:,:10]
    all_results = []
    outputs = []
    for tile,batch in ((32,257),(64,1025)):
        result_ids=[]; result_dist=[]
        score_error=0.
        for start in range(0,len(x),batch):
            rows = torch.arange(start,min(start+batch,len(x)),device='cuda',dtype=torch.int32)
            ids,dist,debug = ours_l2.query(index,rows,32,tile,return_debug=True)
            if start==0:
                # Recompute actual quantized scores independently in FP64.
                # This also catches a double-subtracted coarse-center penalty.
                inv=torch.argsort(index['context'].ids_i32.long())
                local_ids=debug['local_ids'][:37]
                pos=inv[local_ids.clamp_min(0).long()]
                dots=(debug['qr'][:37,None,:].double()*index['codes'][pos].double()).sum(2)
                coarse=debug['pure_coarse'][:37].repeat_interleave(10,dim=1).double()
                expected=coarse+index['scales'][pos].double()*(dots-debug['bias'][:37].double())*index['norms'][pos].double()-index['db_half_normsq'][pos].double()
                valid=local_ids>=0
                score_error=float((expected-debug['local_scores'][:37])[valid].abs().max())
                assert score_error<2e-5,score_error
            # Independently verify exact top-10 of the actually retained candidates.
            candidates = debug['candidates'].cpu().numpy()
            for j,row in enumerate(rows.cpu().numpy()):
                choices = np.unique(candidates[j])
                choices = choices[(choices>=0)&(choices<len(x))&(choices!=row)]
                take = choices[np.lexsort((choices,d[row,choices]))[:10]]
                np.testing.assert_array_equal(ids[j].cpu(),take)
                np.testing.assert_array_equal(dist[j].cpu(),d[row,take])
            result_ids.append(ids.cpu().numpy()); result_dist.append(dist.cpu().numpy())
        ids=np.concatenate(result_ids); distances=np.concatenate(result_dist)
        audit=quality(x,ids,distances)
        assert audit['valid'],audit
        # Every returned score independently recomputed in FP64, all 40960 edges.
        exact=((base[ids]-base[:,None,:])**2).sum(2)
        np.testing.assert_array_equal(distances,exact)
        recall=float((ids[:,:,None]==gt[:,None,:]).any(2).mean())
        assert recall>.95,recall
        all_results.append(dict(tile=tile,batch=batch,quality=audit,recall_at10=recall,
            all_returned_distances_fp64_exact=True,candidate_rerank_exact=True,
            local_score_fp64_max_error=score_error))
        outputs.append(ids)
    np.testing.assert_array_equal(*outputs)
    return dict(n=4096,clusters=32,max_iterations=10,top_c=32,
        duplicate_vector_pairs=16,cases=all_results,tiles_same_output=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--local-only',action='store_true'); a=p.parse_args()
    monitor=Monitor(os.environ.get('SELF_JOIN_GPU','0')); monitor.start()
    try:
        torch.set_num_threads(8)
        torch.backends.cuda.matmul.allow_tf32=False
        local=local_scan_checks()
        result=dict(status='passed',local_scan=local)
        if not a.local_only:
            ours_l2.prepare_modules()
            result['sift']=sift_check()
        result['source_sha256']={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in Path(__file__).parent.glob('*l2.py')}
        monitor.check()
        write(a.out/'CORRECTNESS.json',result)
    finally:
        monitor.finish(); write(a.out/'GPU_MONITOR.json',monitor.rows)


if __name__=='__main__':
    main()
