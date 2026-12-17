"""CPU-only deterministic tests before any query validation."""
import ast
import torch
from .common import *
from .select import storage
from baseline.stpq.equal_bit_p06.codec import pack,unpack,encode,decode

def main():
    torch.set_num_threads(4);torch.manual_seed(100);checks={}
    for bits in [2,4,7,8,10]:
        for d in [1,7,8,31,32,128]:
            u=torch.randint(0,1<<bits,(19,d),dtype=torch.int32)
            assert torch.equal(u,unpack(pack(u,bits),bits,d).int())
        x=torch.randn(31,32);x[0]=0;rep,_=encode(x,bits);z=decode(rep,slice(None))
        assert torch.isfinite(z).all() and torch.equal(z[0],torch.zeros(32))
        assert rep['code'].numel()==31*32*bits//8
    checks['packing_2_4_7_8_10_bit_and_zero_quantizer']='pass'
    # Center compensation identity, including an entirely omitted tail.
    c=torch.randn(19,32,dtype=torch.float64);r=torch.randn_like(c);q=torch.randn_like(c)
    reconstructed=r.clone();reconstructed[:,16:]=0
    beta=(c*(r-reconstructed)).sum(1)
    error=(q*(c+reconstructed)).sum(1)+beta-(q*(c+r)).sum(1)
    expected=((q-c)*(reconstructed-r)).sum(1)
    assert torch.max(torch.abs(error-expected))<1e-12
    bh=(c*(r-torch.cat([reconstructed[:,:8],torch.zeros_like(reconstructed[:,8:])],1))).sum(1).half()
    bt=beta.half();bd=(bt.float()-bh.float()).half()
    assert torch.isfinite(bd).all()
    checks['center_beta_error_identity_with_omitted_tail']='pass'
    lock=OUT/'SELECTION_LOCK.json';assert file_sha(lock)==(OUT/'SELECTION_LOCK.sha256').read_text().strip()
    locked=json.loads(lock.read_text());spectra=json.loads((ROOT/'V100/stpq/p2a_validation/SPECTRA_ONLY.json').read_text())
    deployed={'LAION':540002500,'COHERE':800519300,'GIST':979372804}
    for r in locked['rows']:
        if r['status']=='infeasible':continue
        assert sum(r['dims'])==len(spectra[r['dataset']]['eigenvalues'])
        assert all(w%32==0 for w in r['dims'])
        assert storage(spectra[r['dataset']],r['dims'],r['bits'])['resident_bytes']==r['resident_bytes']
        if r.get('budget') is not None:assert r['code_bits_per_dim']<=r['budget']+1e-12
        if r.get('eta') is not None:assert r['stage1_energy_fraction']+1e-15>=r['eta']
        if r['scheme']=='deployed_v3':assert r['resident_bytes']==deployed[r['dataset']]
    checks['code_budget_alignment_eta_and_frozen_storage']='pass'
    for p in OUT.glob('*.py'):ast.parse(p.read_text())
    checks['python_syntax']='pass'
    dump(OUT/'UNIT_TESTS.json',dict(status='pass',checks=checks,selection_lock_sha256=file_sha(lock),device='CPU'))
    print(checks)

if __name__=='__main__':main()
