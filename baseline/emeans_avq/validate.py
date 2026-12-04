"""Correctness gates, not a performance benchmark. CPU first, CUDA optional."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .codec import train_codebooks, encode, decode, objective, threshold_eta
from .query import generated_source


def scalar_codes(x, residuals, books, eta, rounds=10):
    """Independent NumPy scalar oracle, explicitly evaluates every replacement."""
    x, r, b = [t.double().cpu().numpy() for t in (x, residuals, books)]
    m, words, s = b.shape
    out = []
    for i in range(len(x)):
        error = r[i].reshape(m, s)[:, None, :] - b
        norms = (error**2).sum(-1)
        projs = (error * (x[i]/np.linalg.norm(x[i])).reshape(m, 1, s)).sum(-1)
        code = norms.argmin(1)
        order = np.argsort(-norms[np.arange(m), code], kind='stable')
        parallel = sum(projs[j, code[j]] for j in range(m))
        for _ in range(rounds):
            changed = False
            for j in order:
                old, best, best_delta, best_proj = code[j], code[j], 0., parallel
                for k in range(words):
                    if k == old:
                        continue
                    newp = parallel-projs[j, old]+projs[j, k]
                    pd = newp**2-parallel**2
                    delta = norms[j, k]-norms[j, old]+(float(eta[i])-1)*pd
                    if pd <= 0 and delta < best_delta:
                        best, best_delta, best_proj = k, delta, newp
                changed |= best != old
                code[j], parallel = best, best_proj
            if not changed:
                break
        out.append(code)
    return torch.tensor(np.stack(out), dtype=torch.uint8)


def run(device='cpu', check_emeans=False):
    torch.set_num_threads(4)
    torch.manual_seed(100)
    result = {'device': device, 'cuda_available': torch.cuda.is_available(), 'tests': []}
    for d in (8, 128):
        x = torch.nn.functional.normalize(torch.randn(80, d, device=device), dim=1)
        centers = x[:4].half().float()
        labels = torch.arange(len(x), device=device) % 4
        r = x-centers[labels]
        books = train_codebooks(r, words=8, rounds=3, train_size=80)
        pq, _ = encode(x, r, books, avq=False)
        avq, info = encode(x, r, books, eta_override=5., row_chunk=19)
        eta = torch.full((len(x),), 5., device=device, dtype=torch.float64)
        assert torch.equal(avq.cpu(), scalar_codes(x, r, books, eta))
        assert torch.equal(pq, encode(x, r, books, eta_override=1.)[0])
        before, after = [objective(x, r, t, books, eta) for t in (pq, avq)]
        assert bool((after <= before+1e-12).all())
        unit = x.double()/x.double().norm(dim=1, keepdim=True)
        par = [((r.double()-decode(t, books).double())*unit).sum(1).square() for t in (pq, avq)]
        assert bool((par[1] <= par[0]+1e-12).all())
        assert info['changed_vectors'] > 0  # The test actually exercises AVQ.
        result['tests'].append(dict(d=d, oracle_codes_equal=True, objective_monotone=True,
            parallel_error_monotone=True, eta1_equals_pq=True, **info))
    source, sha = generated_source()
    assert 'cluster_codes[(c_start+c_base+row)*(dim/2)+sub]' in source
    result['query_source_derivation'] = {'base_sha256': sha, 'generated': True,
                                       'compiled': False}
    if check_emeans:
        from .partition import fit
        c, l, meta = fit(x, k=4, epochs=1)
        truth = (x[:, None]-c[None]).square().sum(-1).argmin(1)
        assert torch.equal(l, truth)
        result['emeans_smoke'] = {'final_labels_match_l2': True, 'metadata': meta}
    if device == 'cuda':
        from .query import prepare_index, search
        # More than 10 candidates/cluster, tail query count, all clusters selected.
        x = torch.nn.functional.normalize(torch.randn(1024,128,device=device), dim=1)
        c = x[:8].clone(); l = torch.arange(len(x),device=device)%8
        r = x-c.half().float()[l]
        books = train_codebooks(r, words=256, rounds=2, train_size=1024)
        q = torch.nn.functional.normalize(torch.randn(37,128,device=device),dim=1)
        for avq in (False, True):
            codes,_ = encode(x,r,books,avq=avq)
            from .cuda_codec import encode as cuda_encode
            native = cuda_encode(x,r,books,avq=avq)
            assert torch.equal(native, codes), f'CUDA encoding differs, AVQ={avq}'
            packed=prepare_index(x,c,l,codes=codes,books=books)
            dense=prepare_index(x,c,l,codes=codes,books=books,predecode=True)
            ai,ad=search(packed,q,8);bi,bd=search(dense,q,8)
            assert torch.equal(ai,bi) and torch.equal(ad,bd)
            # Independent dense inner-product oracle for reconstructed FP16 rows.
            oracle=q.half().float()@dense.raw.float().T
            score,idx=oracle.topk(10,dim=1)
            assert torch.equal(ai,dense.ids[idx])
            assert torch.allclose(ad,score,atol=2e-6,rtol=2e-6)
        result['query_source_derivation'].update(compiled=True, pq_avq_decode_matches_fp16=True,
                                                cuda_encoder_matches_reference=True)
    result['status']='correctness_passed'
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--emeans',action='store_true');p.add_argument('--output',type=Path)
    a=p.parse_args();r=run(a.device,a.emeans);text=json.dumps(r,indent=2,default=str)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(text+'\n')
    print(text)
