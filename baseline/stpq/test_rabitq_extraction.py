"""Ensure the isolated copy exactly preserves the locally installed scorer."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from baseline.index_build_kernels.quantize import FusedRaBitQQuantizer as Old
from baseline.stpq.rabitq_quantization import FusedRaBitQQuantizer as New
from baseline.index_build_kernels.optimized import load_extension as oldext
from baseline.stpq.rabitq_quantization import load_extension as newext
rows=[]
for d in (128,512,960):
 torch.manual_seed(42);x=torch.randn(1024,d,device='cuda');x=x/x.norm(dim=1,keepdim=True)
 centers=x[:16].clone();labels=torch.arange(len(x),device='cuda')%16
 a,b=Old(d),New(d)
 aa=a.quantize_batch(x,centers,labels,chunk_size=1000,verbose=False);bb=b.quantize_batch(x,centers,labels,chunk_size=1000,verbose=False)
 assert torch.equal(a.P,b.P)
 checks=[torch.allclose(x,y,rtol=0,atol=0,equal_nan=True) for x,y in zip(aa,bb)];assert all(checks)
 v=x.abs().contiguous();ts=torch.linspace(1,150,128,device='cuda')[None].expand(len(x),-1).contiguous()
 assert torch.equal(oldext().quantization_scores(v,ts,127.),newext().quantization_scores(v,ts,127.))
 rows.append(dict(dim=d,codes_scales_norms_exact=checks,candidate_scores_exact=True))
(ROOT/'V100/stpq/cuda_v1/QUANTIZER_EXTRACTION_AUDIT.json').write_text(json.dumps(rows,indent=2));print(rows)
