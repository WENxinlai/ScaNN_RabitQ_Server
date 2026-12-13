"""Small pipeline correctness and instrumentation check, excluded from performance."""
import gc
import torch
from .common import OUT,configure,dump,array_sha
from .api import extension
from .trainer import fit


@torch.no_grad()
def main():
    configure();extension();torch.manual_seed(100)
    x=torch.nn.functional.normalize(torch.randn(8192,64,device='cuda'),dim=1);x[:10]=0
    rows=[]
    for frac in [1.,.5]:
        initial=None
        for variant in ['pytorch_fp32','fp32_async','v1_cublas_fp16_async','v2_wmma_fused_argmax','v3_full_cuda']:
            z=fit(x,variant,frac,profile=True);c=z['centers'];l=z['labels'];m=z['metadata']
            assert len(m['history'])==20 and int(z['offsets'][-1])==len(x)
            assert torch.isfinite(c).all() and float((c.norm(dim=1)-1).abs().max())<1e-5
            assert bool((l[:10]==0).all())
            ids=m['initial_ids']
            if initial is None:initial=ids
            assert ids==initial
            assert 'final_assign_and_layout_s' in z['profile']
            assert all(v>=0 for k,v in z['profile'].items() if k.endswith('_s'))
            rows.append(dict(frac=frac,variant=variant,finite=True,iterations=20,initial_ids=ids[:8],zero_labels_correct=True))
            del z,c,l;gc.collect();torch.cuda.empty_cache()
    dump(OUT/'setup/TRAINER_TESTS.json',dict(status='pass',records=rows))
    print('Trainer integration tests: pass')


if __name__=='__main__':main()
