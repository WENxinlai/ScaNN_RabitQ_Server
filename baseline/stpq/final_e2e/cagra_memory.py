"""CAGRA resident buffer inventory, including externally owned dataset storage."""
def inventory(index, x, allocator_bytes):
    import numpy as np
    # cuVS 26.2 DeviceTensorView.strides exposes DLPack element strides.
    # Do not interpret these as CAI byte strides via cp.asarray(view).
    views={'dataset':index.dataset,'graph':index.graph}
    buffers={};intervals=[]
    for name,v in views.items():
        ptr=int(v.__cuda_array_interface__['data'][0]);item=np.dtype(v.dtype).itemsize
        shape=tuple(v.shape);raw=v.strides
        logical=int(np.prod(shape))*item
        strides=tuple(int(s)*item for s in raw) if raw is not None else None
        span=int(item+sum((n-1)*s for n,s in zip(shape,strides))) if strides else logical
        buffers[name]=dict(shape=list(shape),dtype=str(v.dtype),dlpack_element_strides=raw,logical_bytes=logical,storage_span_bytes=span,pointer=ptr)
        intervals.append((ptr,ptr+span))
    intervals.sort();total=0;end=-1
    for lo,hi in intervals:
        total+=max(0,hi-max(lo,end));end=max(end,hi)
    alias=buffers['dataset']['pointer']==int(x.data.ptr)
    return dict(total_resident_bytes=total,resident_kind='CAGRA public dataset+graph storage spans, pointer-deduplicated; allocator-only metadata separately reported',resident_buffers=buffers,dataset_aliases_input=alias,external_raw_vector_bytes=int(x.nbytes) if alias else 0,resident_allocator_bytes=int(allocator_bytes),allocator_plus_external_bytes=int(allocator_bytes)+(int(x.nbytes) if alias else 0))

if __name__=='__main__':
    import json,gc
    from pathlib import Path
    import cupy as cp
    import rmm
    from rmm import statistics
    from rmm.allocators.cupy import rmm_cupy_allocator
    from cuvs.neighbors import cagra
    statistics.enable_statistics();cp.cuda.set_allocator(rmm_cupy_allocator);rows=[]
    for d in [128,512,768,960,1536]:
        x=cp.random.RandomState(100).standard_normal((8192,d),dtype=cp.float32)
        x/=cp.linalg.norm(x,axis=1,keepdims=True)
        cp.cuda.runtime.deviceSynchronize();base=statistics.get_statistics().current_bytes
        idx=cagra.build(cagra.IndexParams(metric='inner_product',graph_degree=32,intermediate_graph_degree=64,build_algo='nn_descent',nn_descent_niter=20),x)
        cp.cuda.runtime.deviceSynchronize();used=statistics.get_statistics().current_bytes-base
        m=inventory(idx,x,used);assert m['dataset_aliases_input'],m
        assert m['total_resident_bytes']==8192*(d*4+32*4),m
        rows.append(dict(d=d,**m));del idx,x;gc.collect()
    out=Path('V100/e2e_final/stage2_local/setup/CAGRA_MEMORY_AUDIT.json')
    out.write_text(json.dumps(dict(status='passed',checks=rows,note='small correctness audit; historical million-row accounting corrected separately, no new QPS'),indent=2)+'\n')
    print('PASS CAGRA dataset+graph audit',flush=True)
