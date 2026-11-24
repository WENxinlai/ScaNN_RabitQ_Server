"""One fresh TCR build; output auditing occurs strictly after the timer."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from .common import dump
from gemini_quantize import ExtendedRaBitQQuantizer
from baseline.index_build_kernels.quantize import FusedRaBitQQuantizer
from baseline.index_build_kernels.optimized import load_extension


def main():
    p=argparse.ArgumentParser()
    for key in ('base','centers','labels','samples','output'): p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--method',choices=['torch','fused'],required=True)
    a=p.parse_args(); torch.set_num_threads(8); torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    n,d=map(int,np.fromfile(a.base,'<i4',count=2)); D=(d+63)//64*64
    x=torch.from_numpy(np.fromfile(a.base,'<f4',offset=8).reshape(n,d)).cuda()
    c=torch.from_numpy(np.fromfile(a.centers,'<f4').reshape(-1,d)).cuda()
    labels=torch.from_numpy(np.fromfile(a.labels,'<u4').astype(np.int64)).cuda()
    sample=torch.from_numpy(np.fromfile(a.samples,'<u4').astype(np.int64)).cuda()
    assert len(labels)==n and labels.min()>=0 and labels.max()<len(c)
    warm=ExtendedRaBitQQuantizer(d); del warm
    cls=ExtendedRaBitQQuantizer
    if a.method=='fused':
        cls=FusedRaBitQQuantizer
        load_extension().quantization_scores(torch.ones(2,D,device='cuda'),torch.ones(2,128,device='cuda'),127.)
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    before=torch.cuda.memory_allocated()
    start_epoch=time.time(); start=time.perf_counter()
    quantizer=cls(d,ex_bits=8,device='cuda',rounding_mode='floor')
    torch.cuda.synchronize(); init_s=time.perf_counter()-start
    core_start=time.perf_counter()
    codes,scales,norms=quantizer.quantize_batch(x,c,labels,chunk_size=1000,num_candidates=128,verbose=False)
    torch.cuda.synchronize(); encode_s=time.perf_counter()-core_start
    layout_start=time.perf_counter()
    perm=torch.argsort(labels)
    rotation_half=quantizer.P.half()
    centers_rotated=torch.nn.functional.pad(c.half(),(0,D-d))@rotation_half
    ordered_codes=codes[perm]; ordered_scales=scales[perm].half(); ordered_norms=norms[perm].half()
    torch.cuda.synchronize(); layout_s=time.perf_counter()-layout_start
    total_s=time.perf_counter()-start; end_epoch=time.time()
    result=dict(status='complete',method=a.method,total_s=total_s,init_s=init_s,encode_s=encode_s,layout_s=layout_s,
        build_start_epoch=start_epoch,build_end_epoch=end_epoch,n=n,d=d,D=D,k=len(c),sample_count=len(sample),
        torch_allocated_before=before,torch_allocated_after=torch.cuda.memory_allocated(),
        torch_allocated_peak=torch.cuda.max_memory_allocated(),torch_reserved_peak=torch.cuda.max_memory_reserved())
    # Strictly untimed validation, including the actual ready-layout representation.
    assert torch.isfinite(scales).all() and torch.isfinite(norms).all(), 'Nonfinite quantization factors'
    assert torch.isfinite(ordered_scales).all() and torch.isfinite(ordered_norms).all()
    assert torch.isfinite(centers_rotated).all()
    inv=torch.empty_like(perm); inv[perm]=torch.arange(n,device='cuda')
    positions=inv[sample]
    assert torch.equal(ordered_codes[positions],codes[sample])
    prefix=str(a.output)
    ordered_codes[positions].cpu().numpy().tofile(prefix+'.codes.u8')
    # Native scale/norm before layout and the actual FP16 query representation.
    torch.stack([scales[sample],norms[sample]],1).cpu().numpy().tofile(prefix+'.raw_factors.f32')
    torch.stack([ordered_scales[positions].float(),ordered_norms[positions].float()],1).cpu().numpy().tofile(prefix+'.factors.f32')
    quantizer.P.cpu().numpy().tofile(prefix+'.rotation.f32')
    (torch.nn.functional.pad(x[sample],(0,D-d))@quantizer.P).cpu().numpy().tofile(prefix+'.rotated.f32')
    result.update(all_factors_finite=True,id_mapping_valid=True)
    dump(prefix+'.json',result)


if __name__=='__main__': main()
