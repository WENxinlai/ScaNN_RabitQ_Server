"""W3-specific host-to-host adapters; existing production files stay unchanged."""
import time
import types
import os
from pathlib import Path
import numpy as np
from .common import exact_witness_scores


class GPUQuery:
    def __init__(self,base,ds,method,smoke=False):
        import torch
        from baseline.stpq import cuda_v2, baselines_cuda as controls
        from baseline.stpq.rabitq_quantization import load_extension
        from baseline.index_build_kernels.optimized import load_extension as load_partition
        from baseline.stpq.final_e2e.query import build,search,parameters
        from baseline.stpq.final_e2e.common import resident
        def bounded_search(idx,q,tc,dataset,kind):
            if kind=='ours' and dataset!='SIFT':
                _,r,local=parameters(dataset)
                return cuda_v2.search(idx,q,tc,min(r,tc*local),local)
            return search(idx,q,tc,dataset,kind)
        self.ds,self.method,self.search=ds,method,bounded_search
        cuda_v2.extension();load_extension();load_partition()
        if method=='original' and base.shape[1]>512:controls.large('rabitq')
        # Compile the remaining routing/reference paths before the build clock.
        tiny=torch.as_tensor(np.array(base[:256]),device='cuda')
        idx,c,labels,_=self._small_build(tiny,ds,method)
        self.search(idx,tiny[:16],2,ds,method)
        del idx,tiny,c,labels
        torch.cuda.synchronize();torch.cuda.empty_cache()
        start=time.perf_counter()
        self.base=torch.as_tensor(np.array(base),device='cuda')
        torch.cuda.synchronize();transfer=time.perf_counter()-start
        self.idx,c,l,meta=build(self.base,ds,method) if not smoke else self._small_build(self.base,ds,method)
        # Exact cosine verification retains original FP32 vectors.
        self.preparation=dict(**meta,host_to_gpu_s=transfer,
            build_s=meta['total_build_s']+transfer,
            exact_base_bytes=self.base.numel()*self.base.element_size(),
            resident_gpu_bytes=sum(resident(self.idx).values())+self.base.numel()*4)

    @staticmethod
    def _small_build(x,ds,method):
        import torch
        from baseline.stpq import baselines_cuda as controls
        start=time.perf_counter();c=x[:8].clone();l=(x@c.T).argmax(1)
        if method=='original' or ds=='SIFT':
            idx,_=controls.build(x,c,l,'rabitq' if method=='original' else 'fp16');idx['ds']=ds
        else:
            from baseline.stpq.decoupled_v2 import quantize
            dh=256 if ds=='LAION' else 160;d=x.shape[1]
            order=l.argsort(stable=True);counts=torch.bincount(l,minlength=8)
            residual=x-c[l];_,code,scale=quantize(residual[:,dh:],8)
            idx=dict(head=residual[order,:dh].half(),tail=code.reshape(len(x),-1)[order],scales=scale[order],
                     p=torch.eye(d,device=x.device),centers=c,offsets=torch.cat([counts.new_zeros(1),counts.cumsum(0)]).int(),
                     originals=order.int(),dh=dh)
        torch.cuda.synchronize()
        return idx,c,l,dict(total_build_s=time.perf_counter()-start)

    def query(self,q,tau,tc):
        import torch
        torch.cuda.synchronize();start=time.perf_counter()
        qq=torch.from_numpy(q).to('cuda')
        ids,_,_=self.search(self.idx,qq,tc,self.ds,self.method)
        valid=(ids>=0)&(ids<len(self.base));safe=ids.clamp(0,len(self.base)-1).long()
        # Only 10 witnesses per query: FP64 cosine avoids threshold ambiguity.
        x=self.base[safe].double();qd=qq.double()
        den=x.norm(dim=-1)*qd.norm(dim=-1)[:,None]
        ss=(x*qd[:,None]).sum(-1)/den.clamp_min(1e-300)
        ss.masked_fill_(~valid,-torch.inf)
        score,best=ss.max(1);wi=ids.gather(1,best[:,None]).squeeze(1)
        flags=(score>=tau).cpu().numpy();witness=wi.cpu().numpy();scores=score.cpu().numpy()
        retained=np.flatnonzero(~flags)
        torch.cuda.synchronize()
        return flags,time.perf_counter()-start,dict(witness=witness,scores=scores,retained=retained)


class SemHashQuery:
    def __init__(self,base):
        from baseline.dedup_extensions.semhash_adapter import SemHashRunner
        self.native=SemHashRunner(base);self.base=base
        adapter_start=time.perf_counter()
        # This benchmark supplies disjoint S:i/Q:i record IDs and precomputed
        # embeddings. Reuse the historical skip-exact policy without changing
        # the graph, package globals, candidate expansion or cosine rescoring.
        original_deduplicate=self.native.instance.deduplicate.__func__
        assert 'remove_exact_duplicates' in original_deduplicate.__code__.co_names
        self.native_deduplicate=types.MethodType(original_deduplicate,self.native.instance)
        private_globals=dict(original_deduplicate.__globals__)
        self.original_exact_function=private_globals['remove_exact_duplicates']
        private_globals['remove_exact_duplicates']=lambda records,columns,reference_records=None:(records,[])
        modified=types.FunctionType(original_deduplicate.__code__,private_globals,
            original_deduplicate.__name__,original_deduplicate.__defaults__,original_deduplicate.__closure__)
        modified.__kwdefaults__=original_deduplicate.__kwdefaults__
        self.skip_deduplicate=types.MethodType(modified,self.native.instance)
        self.native.instance.deduplicate=self.skip_deduplicate
        self.preparation=self.native.preparation
        self.preparation.update(variant='skip_record_exact_matching',record_exact_matching=False,
            native_candidate_expansion_retained=True,native_cosine_rescore_retained=True)
        self.preparation['resident_gpu_bytes']=0
        self.preparation['usearch_native_memory_bytes']=int(self.native.instance.index.backend.index.memory_usage)
        self.preparation['cpu_vector_bytes']=int(self.native.instance.index.vectors.nbytes)
        original=self.native.instance.index.query_threshold.__func__
        self.original=original
        self.preparation['k_init_adapter']='instance-private NEIGHBORS_PER_QUERY; native MAX_NEIGHBORS retained'
        self.query_calls=[]
        original_query=self.native.instance.index.backend.query
        def counted_query(vectors,k):
            result=original_query(vectors,k)
            self.query_calls.append(dict(queries=len(vectors),requested_k=int(k),returned_candidates=sum(len(row[0]) for row in result)))
            return result
        self.native.instance.index.backend.query=counted_query
        self.preparation['adapter_static_s']=time.perf_counter()-adapter_start
        self.preparation['build_s']+=self.preparation['adapter_static_s']

    def audit_skip_exact(self,q,tau,ef,k_init):
        """Same graph/output equivalence; outside all formal timing."""
        flags,_,diag=self.query(q,tau,ef,k_init)
        self.native.instance.deduplicate=self.native_deduplicate
        try:ref,_,rd=self.query(q,tau,ef,k_init)
        finally:self.native.instance.deduplicate=self.skip_deduplicate
        assert np.array_equal(flags,ref)
        for key in ['witness','scores','retained']:
            assert np.array_equal(diag[key],rd[key]),key
        assert diag['query_calls']==rd['query_calls']
        assert self.native_deduplicate.__func__.__globals__['remove_exact_duplicates'] is self.original_exact_function
        return dict(same_graph_flags_witness_scores_equal=True,candidate_calls_equal=True,
                    package_globals_unchanged=True,record_exact_matching=False)

    def query(self,q,tau,ef,k_init):
        start=time.perf_counter()
        self.query_calls=[]
        context=dict(self.original.__globals__);context['NEIGHBORS_PER_QUERY']=k_init
        fn=types.FunctionType(self.original.__code__,context,self.original.__name__,self.original.__defaults__,self.original.__closure__)
        self.native.instance.index.query_threshold=types.MethodType(fn,self.native.instance.index)
        flags,_,diag=self.native.query(q,ef,tau)
        # FP64 recheck of positive native witnesses, timed for all native methods.
        scores=exact_witness_scores(self.base,q,diag['witness'])
        flags=flags&(scores>=tau);diag['scores']=scores;diag['retained']=np.flatnonzero(~flags)
        diag['requested_candidates']=sum(c['queries']*c['requested_k'] for c in self.query_calls)
        diag['returned_candidates']=sum(c['returned_candidates'] for c in self.query_calls)
        diag['query_calls']=self.query_calls
        return flags,time.perf_counter()-start,diag


class NeMoQuery:
    def __init__(self,base,k,folder):
        from baseline.dedup_extensions.nemo_cached_adapter import CachedNeMoRunner
        start=time.perf_counter();self.base=base
        # Cosine of zero vectors is defined as zero. Positive tau means these
        # rows can never witness duplicates; native normalization divides by 0.
        self.ids=np.flatnonzero(np.any(base!=0,axis=1))
        valid=base if len(self.ids)==len(base) else np.asarray(base[self.ids])
        zero_prepare_s=time.perf_counter()-start
        # Reuse the official launcher with a process-private ROOT binding, so
        # Ray spill/log scratch also stays off the nearly-full /home filesystem.
        from baseline.incremental_dedup import nemo_native
        original=nemo_native.init_ray
        context=dict(original.__globals__)
        context['ROOT']=Path('/dev/shm')/f'w3r{os.getpid()}'
        nemo_native.init_ray=types.FunctionType(original.__code__,context,original.__name__,original.__defaults__,original.__closure__)
        try:self.native=CachedNeMoRunner(valid,k,folder,iterations=300,batch_size=1024)
        finally:nemo_native.init_ray=original
        self.preparation=dict(self.native.preparation)
        self.preparation.update(build_s=self.native.preparation['build_s']+zero_prepare_s,
            adapter_constructor_wall_s=time.perf_counter()-start,
            zero_row_preparation_s=zero_prepare_s,
            timing_note='build_s excludes module imports and post-build routing correctness audit',
            zero_rows_excluded_from_native_normalization=len(base)-len(valid),
            zero_score_convention=0,full_base_count=len(base))

    def preflight(self,q):return self.native.preflight(q)

    def query(self,q,tau):
        start=time.perf_counter()
        flags,_,diag=self.native.query(q,tau)
        wi=diag['witness'];valid=wi>=0
        wi[valid]=self.ids[wi[valid]]
        scores=exact_witness_scores(self.base,q,wi)
        flags=flags&(scores>=tau);diag['scores']=scores;diag['retained']=np.flatnonzero(~flags)
        return flags,time.perf_counter()-start,diag
