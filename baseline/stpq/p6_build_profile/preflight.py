from .common import *
import shutil
def main():
 assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='main'
 assert not (OUT/'EXPERIMENT_LOCK.json').exists(),'Do not overwrite a lock'
 inp=read(P5/'SELECTOR_INPUTS.json')['inputs'];inputs={d:inp[d] for d in DATASETS}
 protected=read(P5/'PREFLIGHT.json')['protected']
 protected={p:sha(p) for p in protected if Path(p).exists()}
 for folder in ['baseline/stpq/p5_lite','V100/stpq/p5_lite','baseline/stpq/p4_mode_a','baseline/stpq/tri_tier_v3','baseline/stpq/decoupled_sc_v3']:
  for p in (ROOT/folder).rglob('*'):
   if p.is_file() and '__pycache__' not in p.parts:protected[str(p)]=sha(p)
 for ds,i in inputs.items():
  assert sum(DIMS[ds])==i['meta']['d'] and all(v>0 and v%32==0 for v in DIMS[ds])
  assert sha(i['partition'])==i['partition_sha256'] and sha(i['pca'])==i['pca_sha256']
 approval=dict(time=time.time(),formal_timing_approved=True,source='User explicitly confirmed both P6 questions; A/B/C and independent profiling, no optimization.')
 dump(OUT/'APPROVAL.json',approval)
 lock=dict(time=time.time(),git_start=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),inputs=inputs,configs={d:config(d) for d in DATASETS},budgets=BUDGET,
  windows=['A','B','C'],methods=['STPQ','cuVS individual'],warmup=1,repeats=5,formal_samples=150,warmup_samples=30,
  order='round -1 native first; even formal STPQ first; odd formal native first',
  normalized_input=True,tf32=False,fp16_reduced_precision_reduction=False,threads=4,
  partition=dict(k=2000,iterations=20,sampling_seed=137,max_train_points_per_cluster=256),pca=dict(sample_n=100000,seed=100,uncentered=True,second_moment_dtype='FP64'),
  quantization=dict(rho_count=41,rho_min=.55,rho_max=1.,projection_chunk=16384,encoding_chunk=8192,beta_chunk=8192,scale='FP32 LS',bits=[16,8,4]),
  profile=dict(independent_B_C_each=1,nsys_datasets=['DBPEDIA','DEEP256','COHERE'],formal_timings_never_from_profiler=True,trace_budget_gib=5),
  memory=dict(nvml_interval_ms=10,torch_peak=True,separate_diagnostic=True),smoke_queries=32,bootstrap=2000,
  scope='P6-1/P6-2 only; no allocator, optimization, QPS sweep or break-even')
 dump(OUT/'EXPERIMENT_LOCK.json',lock);(OUT/'EXPERIMENT_LOCK.sha256').write_text(sha(OUT/'EXPERIMENT_LOCK.json')+'\n')
 dump(OUT/'PREFLIGHT.json',dict(time=time.time(),protected=protected,status_start=subprocess.check_output(['git','status','--short','--untracked-files=no'],text=True),staged_start=subprocess.check_output(['git','diff','--cached','--name-only'],text=True),disk={str(p):shutil.disk_usage(p)._asdict() for p in [ROOT,Path('/tmp')]},quota_tool_available=shutil.which('quota') is not None))
 (OUT/'PROTOCOL.md').write_text('''# P6 build profiling protocol

User-approved fixed Mode A, five datasets, A/B/C x two methods x one warmup and five paired repetitions. Independent normalized GPU FP32 input; no file I/O, upload, JIT, query or extra audit inside formal timing. No automatic calibration. Existing production assertions and transform hashes retained in B/C. Empty CUDA cache and Python GC between builds outside timing, same Torch/RMM policies for both methods; synchronize device before/after. Inputs reused read-only; C never reads partition/PCA/ordering caches.

## Windows
A: parameters and mapping/IVF metadata prepared outside timing. Read original vectors, generate all codes/scales/biases/required factors. STPQ residual/projection/encoding/bias; no final reordering. cuVS existing prepare_quantization_on_gpu then quantize_on_gpu_only: gathering, residual/rotation, individual quantization and writes directly into inverted code storage are fused. This fused write is retained and disclosed. Native output allocation is performed by prepare API; STPQ output allocation remains in its encoder. Report this implementation asymmetry; do not subtract estimated allocation time.
B: GPU base plus common frozen centers/labels only. Recreate zero maps, order/offsets, PCA, transformations, encode, all query layout/initialization. STPQ historical checks preserved. Native construct_on_gpu and required short-code transpose preserved.
C: same GPU normalized base only. Fresh zero mapping, native-protocol clustering and labels, transforms, codes and final query index. STPQ calls preparation-only clustering, never constructs/discards a native quantizer. Native calls original complete native build. No cached PCA, labels, sort or codes. Independent synchronized wall clock; never a stage sum.

A/B/C overlap and must not be added. A's logical code-generation boundary and inseparable layout/allocation differences are reported. B/C have the same query-ready endpoint. C independently constructed partitions may differ despite identical parameters; record hashes and assignment checks, never silently replace results with cached partitions.

## Correctness and profiling
Compare isolated STPQ encoder with unchanged historical materialize/index on identical transforms and partition; exact codes, scales, biases plus query outputs. Native split API is checked against unchanged construct_on_gpu after inverse-ID alignment. Query smoke: first32 archived queries at locked dataset budget, IDs in range and zero handling; different algorithms need not return identical IDs. Checks outside formal timers. Preserve failures.

Separate B/C instrumentation per dataset/method uses non-overlapping leaf CUDA event intervals and CPU submission intervals without per-operation synchronization. Native internals remain opaque to leaf instrumentation and are analyzed through Nsight kernel/API trace. PCA projection and segment rotation are already merged in Pstar: report fused projection, not fabricated separate full-data GEMMs. NVTX and Nsight are independent from formal timing. NVML10ms plus Torch active peaks; native allocations outside Torch coverage. No performance counter or system settings changes. Keep short trace summaries; no large trace in Git. Amdahl estimates are predictions, not measured speedups.

No production/history/paper changes. Only new P6 directories and independent cache. Results include all failures; no speed threshold. Formal ratios require successful correctness and compatible boundaries.
''')
 print('Locked',lock['git_start'],len(protected),'protected files')
if __name__=='__main__':main()
