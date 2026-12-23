from .common import *
def main():
    CACHE.mkdir(exist_ok=True,parents=True)
    (OUT/'logs').mkdir(exist_ok=True,parents=True)
    assert not (OUT/'EXPERIMENT_LOCK.json').exists()
    prev=read(PREV/'EXPERIMENT_LOCK.json')
    spec0=read(PREV/'RECOMMENDED_SPEC.json')
    assert spec0['simplest']=='M1_CF_P11' and spec0['lock']==sha(PREV/'EXPERIMENT_LOCK.json')
    for d in DATASETS:
        assert DIMS[d]==prev['dims'][d]
        assert [(v['tc'],v['r'],v['target']) for v in prev['inputs'][d]['points']]==POINTS[d]
    assert all(sha(PREV/f)==h for f,h in read(PREV/'AUDIT.json')['files'].items())
    assert sha(OLD_CACHE/'native.so')==read(P6/'BUILD_BINARY.json')['sha256']
    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    assert head=='8bf8d9f632dab3bfb02d5910345412a651bf1c65'
    protected=read(P6/'PREFLIGHT.json')['protected']
    for p in [PREV,P6,ROOT/'baseline/stpq/p6_build_profile',ROOT/'baseline/stpq/p6_3a_precision',ROOT/'baseline/stpq/p4_mode_a']:
        protected.update({str(f):sha(f) for f in p.rglob('*') if f.is_file() and '__pycache__' not in f.parts})
    dump(CACHE/'protected.json',protected)
    (OUT/'PROTOCOL.md').write_text("""# P6-3BC and D

User approved fixed five-set cohort. See lock for all splits, hashes, precision, 9 primary points and 5 stress points. Full original-ID CUDA Top10, exact GT, full neighbor Top100 IP RMSE with P6-3A arithmetic. No parameter sweep. Same frozen V100 per dataset. Retain original head and mapping. GIST mode 2, others mode 0. Baseline and P11 must replay before promotion. Strict loss at most 0.02 pp vs V0 at every primary point and absolute targets, no added bytes. Unadjusted paired empirical bootstrap 2000, seed 100. Stress and loose 0.05 pp diagnostic only.

Eight variants, V5S as primary. V41 uses V5S order. Same frozen PCA, separate FP32 segment GEMMs in 16384-row blocks. FP32 reductions, no fast math/FMA. Test zero and threshold fixtures including 32D and non-full blocks, CF and RMS. For widths >=320 with spills, occupancy below 75% or slow throughput, benchmark two cooperating warps on 16385 rows. Use only bit-identical choices and faster median of 5 event intervals after warmup. Freeze by width before full regressions. Gate CUDA on direct P11, packing, repeatability, layout and original cumulative thresholds. Keep negative observations.

After validation, separate B selection for V2, V3, V4, V5S, V5G. Five-dataset geometric mean relative to V0, tie favors direct scatter then gather. Same 1 warmup + 5 alternating measured builds as independent final. A/B on eight versions plus cuVS 8-bit individual, C for V0, V1, V5S, winner, cuVS deduplicated. Up to 575 formal, 150 selection and 50 preallocation diagnostic samples before optional branches. GPU synchronized wall-clock without disk, JIT, upload, query or audit. Clear pools between records. A starts with transformations and metadata ready, includes residual calculation to packed output, excludes post reorder. Direct and cuVS writes fused, cuVS output already allocated. Paired diagnostic D0 preallocates final stores, includes native finish/transpose. B recreates mappings/PCA/encoding and query layout from GPU input and frozen labels/centers. C starts with GPU normalized FP32 input and independently reclusters (K=2000, 20 iterations, seed137, at most 512K), PCA from 100K base seed100. No cached models for C. Independent wall times, never sum. Profiles and NVML peaks separate. RMS tests only if CF A slower than 0.8 s and cuVS and fused Far is largest A event stage. Profile fusion limits attribution.

Full GPU FP32 query through original Top10 IDs, 9 primary points x 3 methods, 5 forward/reverse rounds, two warmups then three synchronized runs per slot. 270 slot means. Paired bootstrap by slot. A/V0 inverse speed target 5x (10x challenge), C speed 3x (4x), C/cuVS <=1.5 (1.1). No tuning after recall. Estimate 20–50 minutes with parallel cards, peak 20–30 GiB/device, trace budget 12 GiB, at least 5 GiB disk reserve. No GPU counter configuration changes.
""")
    seal('EXPERIMENT_LOCK',dict(approved=True,start=time.time(),head=head,tracked=subprocess.check_output(['git','status','--short','-uno'],text=True),inputs=prev['inputs'],dims=DIMS,points=POINTS,variants=VERS,selection=POOL,optional=EXTRA,spec=spec0,base_audit=sha(PREV/'AUDIT.json'),native=sha(OLD_CACHE/'native.so'),protected=sha(CACHE/'protected.json'),protocol=sha(OUT/'PROTOCOL.md'),initial_code={p.name:sha(p) for p in CODE.iterdir() if p.is_file()},free=shutil.disk_usage(ROOT).free))
if __name__=='__main__':main()
