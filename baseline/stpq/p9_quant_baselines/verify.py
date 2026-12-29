"""Post-measurement provenance checks. No additional performance samples."""
from common import *
from archive import signature,write
import subprocess, csv
def check_preprocessing():
    from cpu import getbase,mrq_fit,genbin
    x,c,lab,*_=getbase('DEEP256')
    # Execute the original projection, centering and sign packing statements verbatim on a slice.
    from sklearn.decomposition import PCA
    source=tmp/'RESQ/script/RESQ'
    pca=(source/'pca.py').read_text()
    code=(source/'resq.py').read_text()
    import textwrap
    env=dict(X=x[:32768],np=np,PCA=PCA)
    exec(textwrap.dedent(pca[pca.index('    N, D ='):pca.index('    pca_data_path')]),env)
    P,Q=mrq_fit(env['X'],128)
    mv=env['mean_var']
    assert np.array_equal(P,env['projection_matrix'])
    cc=(c@P-mv[0]).copy()
    env.update(X=env['base'][:,:128],centroids=cc[:,:128],cluster_id=lab[:32768],D=128,B=128,MAX_BD=128)
    exec(code[code.index('def Orthogonal'):code.index('def GenerateBinaryCode')],env)
    exec(textwrap.dedent(code[code.index('    X_pad ='):code.index('    # Output')]),env)
    cp,dist,x0,words=genbin(env['base'],cc,lab[:32768],Q)
    check=dict(rotation=np.array_equal(Q,env['P']),pca=np.array_equal(P,env['projection_matrix']),
       centroid=np.array_equal(cp,env['CP']),binary=np.array_equal(words,env['uint64_XP']),
       x0=np.array_equal(x0,env['x0'].ravel().astype('f')))
    save('MRQ_SCRIPT_CHECK.json',matched=check,n=32768,sha=digest(words))
    assert all(check.values()),check
def main():
    audit=load('AUDIT.json')
    lock=load('LOCK.json')
    data=[]
    for d,z in lock['inputs'].items():
        q=load(d+'/INPUT.json')
        with np.load(tmp/(d+'.npz')) as inp:
            g=inp['gt'];assert z['test']['gt'] in (digest(g),digest(g.astype('i4')))
            assert digest(g)==q['top100'] and digest(inp['cl'])==q['route']
            assert digest(inp['truth'])==q['truth'] and digest(inp['q'])==q['query']
            assert digest(g[:,:10])==q['top10'] and digest(inp['routed'])==q['routed']
            assert digest(np.stack(pairs(len(g),z['meta']['nonzero_n']+q['zeros'])))==q['random']
            assert len(g)==z['test']['batch']
        for m in ['SMQ','RaBitQ','FP16','SAQ8','SAQfit','MRQ+',*[f'MRQ{x}' for x in z['mrq']]]:
            if not (out/d/(m+'.json')).exists():continue
            record=load(d+'/'+m+'.json')
            err=record['check']
            if m.startswith(('MRQ','SAQ')):assert err==0
            if m.startswith('SAQ'):assert record['factor_max_delta']==0
            if m=='SMQ':assert err<1e-6
            if m=='RaBitQ':assert err<2e-6
            data.append(dict(dataset=d,method=m,max_check_error=err,rank_hash=record['rank_sha']))
        plus=out/d/'MRQ+.json';mrq=out/d/('MRQ'+str(z['mrq'][0])+'.json')
        if plus.exists() and mrq.exists():
            audit.setdefault('MRQ_plus_diagnostic',{})[d]=dict(same_ranking=load(plus)['rank_sha']==load(mrq)['rank_sha'],same_errors=load(plus)['errors']==load(mrq)['errors'])
    write('CHECKS',data)
    raw=list(csv.DictReader((out/'RAW_TRIALS.csv').open()))
    for row in raw:
        if row['method']=='SMQ':assert json.loads(row['split'])==lock['inputs'][row['dataset']]['s']
        assert float(row['seconds'])>0
    assert len(audit['gpu_ids'])==1
    assert audit['complete'] and not audit['missing'] and len(data)==32
    assert (audit['trials'],audit['warmups'],audit['rows'],audit['error_rows'])==(320,64,144,96)
    assert all(load('MRQ_SCRIPT_CHECK.json')['matched'].values())
    def read_csv(name):
        with (out/(name+'.csv')).open() as fp:return list(csv.DictReader(fp))
    def key(r):return r['dataset'],r['method']
    groups=read_csv('ENCODING_TIME')
    assert len(groups)==len({(*key(r),r['window']) for r in groups})==64
    for g in groups:
        trials=[r for r in raw if key(r)==key(g) and r['window']==g['window']]
        assert sorted(int(r['trial']) for r in trials)==list(range(6))
        x=[float(r['seconds']) for r in trials if r['trial']!='0']
        np.testing.assert_allclose([np.median(x),np.mean(x),np.std(x,ddof=1)],
            [float(g[k]) for k in ('median_s','mean_s','sd_s')],rtol=1e-12,atol=0)
    parts=read_csv('STORAGE_PARTS')
    for r in read_csv('STORAGE'):
        assert sum(int(p['bytes']) for p in parts if key(p)==key(r))==int(r['resident_bytes'])
    for ext in ('pdf','png'):
        assert len(list((out/'figures').glob('*.'+ext)))==6
    audit.update(verified_windows=len(groups), storage_sums_checked=True,
        input_pairs_checked=True, figures=6,
        recovery='Restored report generation from completed measurements. No repeated timing.')
    audit.update(checks=len(data),hardware='See ENVIRONMENT.txt',mrq_script=load('MRQ_SCRIPT_CHECK.json'),
                 lock_sha256=signature(out/'LOCK.json'),gpu_preflight='GPU 0 occupied before data access. All experiments used GPU 7.',
                 historical_times_reused=0,threshold='No required winner',cpu_peak='10ms RSS sample; see METHOD.md')
    save('AUDIT.json',**audit)
    sources=[p for p in Path(__file__).parent.glob('*') if p.is_file()]
    for f in ['p8_5_transfer/worker.py','p8_5_transfer/review.py','p7_auto_split/engine.py','p7_auto_split/formal.py','p6_build_profile/native.py','p6_build_profile/native_bridge.cu','fixed_cuvs_partition/bridge.cu','pure_quant_comparison/codec.py','p6_3bc_fused/backend.py']:
        sources.append(ROOT/'baseline/stpq'/f)
    for f in ['p7_auto_split/run_20261223_01/encoder.so','p6_build_profile/run_20261222_01/native.so','fixed_cuvs_partition_ablation/libfixed.so']:
        sources.append(ROOT/'.cache/stpq'/f)
    sources += [tmp/f for f in ['saq.so','mrq.so','plus.so','p9_mrq.h','RESQ/include/ivf_res.h','RESQ/script/RESQ/resq.py','SAQ/saqlib/index/ivf.hpp']]
    write('SOURCE_MANIFEST',[dict(path=str(f),sha256=signature(f)) for f in sorted(sources)])
    files=[p for p in out.rglob('*') if p.is_file() and p.name!='SHA256SUMS']
    (out/'SHA256SUMS').write_text(''.join(f'{signature(p)}  {p.relative_to(out)}\n' for p in sorted(files)))
if __name__=='__main__':
    if sys.argv[1:] == ['mrq']:check_preprocessing()
    else:main()
