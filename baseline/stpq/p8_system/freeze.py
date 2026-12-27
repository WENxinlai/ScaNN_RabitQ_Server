from .common import *
from .evidence import audit

def main():
    audit()
    assert revision('rev-parse','HEAD')==PARENT
    a=previous.lock75()
    inputs=a['inputs']
    source=previous.lock75('IMPLEMENTATION')
    for name,h in source['code'].items():
        assert sha(previous.CODE/name)==h
    sources={}
    for name in ['baseline/spherical_cuda_p3b','baseline/partition_opt','baseline/query_kernels',
                 *['baseline/stpq/'+s for s in ('p4_mode_a','p5_lite','p6_build_profile','p6_3bc_fused','p7_auto_split','p7_5_auto_split','p7_6_budget')]]:
        for f in (ROOT/name).rglob('*'):
            if f.suffix in ('.cu','.cuh','.py','.cpp','.h'):sources[str(f.relative_to(ROOT))]=sha(f)
    for lib in ['p7_auto_split/run_20261223_01/encoder.so','p6_build_profile/run_20261222_01/native.so','fixed_cuvs_partition_ablation/libfixed.so']:
        f=ROOT/'.cache/stpq'/lib;sources[str(f.relative_to(ROOT))]=sha(f)
    for d,i in inputs.items():
        assert i['batch']==a['formal'][d]['nquery']
        seal(d+'/INPUT',dict(input=i,fold=previous.lock75(d+'/PARAMS')))
    seal('MODEL',previous.lock75('PARAMETERS'))
    seal('CONTROLS',{d:previous.lock75(d+'/RETEST')['requests'][0]['choices']['reference'] for d in DATASETS})
    seal('EXPERIMENT_LOCK',dict(time=time.time(),parent=PARENT,approved=True,
        inherited=sources,protocol=sha(OUT/'PROTOCOL.md'),inputs=inputs,formal=a['formal'],
        hardware=sha(OUT/'MODEL.json'),controls=sha(OUT/'CONTROLS.json'),
        implementation={f.name:sha(f) for f in CODE.glob('*.py')},archive=sha(P76/'EXPERIMENT_LOCK.json'),
        original_diff=a['original_diff'],
        partition=dict(spherical=[B3,2000,20,100,8192,1.0],native=[2000,20,137,512000]),encoder='V5G M1/CF/P11',selector='V2 stage2',
        grid={d:len(points(i)) for d,i in inputs.items()},limits=dict(core=892,historical_Q=267,route=182,deep=102,
        builds=105,rebuild=4005,paired=60,rebuild_paired=225,auxiliary=903,dedup=426,dedup_retest=36),
        times=dict(build=[1,5],query=[5,2,2,3],bootstrap=2000,seed=100),resources='7 isolated V100s, 20-30 GiB each, revised 4-14 GPU h'))
if __name__=='__main__':main()
