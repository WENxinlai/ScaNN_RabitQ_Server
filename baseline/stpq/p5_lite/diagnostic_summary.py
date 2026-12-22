"""Read-only consolidation; never participates in index selection."""
from .common import *

def consolidate():
    diagnostic, sensitivity, fixed, memory, preparation, old_quality, stages = [], [], [], [], [], [], []
    for ds in DATASETS:
        folder = OUT / ds
        selection = read(folder / 'selection/SELECTION_LOCK.json')
        main = selection['main']
        source = folder / 'diagnostics/GLOBAL_GT_DIAGNOSTIC_TIE_SAFE.csv'
        if not source.exists():
            source = folder / 'diagnostics/GLOBAL_GT_DIAGNOSTIC.csv'
        overlap = {int(r['h']): r for r in csv.DictReader((folder / 'diagnostics/PREFIX_VS_PRODUCTION.csv').open())}
        original_diag={int(r['h']):r for r in csv.DictReader((folder/'diagnostics/GLOBAL_GT_DIAGNOSTIC.csv').open())}
        for r in csv.DictReader(source.open()):
            r={**original_diag[int(r['h'])],**r}
            h = int(r['h'])
            diagnostic.append(dict(dataset=ds, **r, source=str(source.relative_to(OUT)),
                candidate_overlap_mean=float(overlap[h]['candidate_overlap_mean']),
                candidate_overlap_min=float(overlap[h]['candidate_overlap_min']),
                probe_exact_gt_s=main['times']['probe_exact_gt_s'],
                probe_pairs=main['probe_pairs'], probe_union_rows=main['probe_union_rows'],
                probe_union_fraction=main['probe_union_rows']/lock()['inputs'][ds]['meta']['nonzero_n'],
                probe_reference_fmas=main['full_reference_fmas'],
                shared_prefix_fmas=main['prefix_fmas'],
                projection_fmas_proxy=main['probe_union_rows']*lock()['inputs'][ds]['meta']['d']*main['prefix_dimensions']))
        for r in csv.DictReader((folder / 'diagnostics/SENSITIVITY.csv').open()):
            sensitivity.append(dict(dataset=ds, **{k:v for k,v in r.items() if k!='dataset'}))
        curves = read(folder / 'CURVE_RESULTS.json')
        paired = read(folder / 'paired/RAW.json')
        for c in {v['selected']['config_id'] for v in selection['decisions'].values() if v['selected']}:
            r = next(r for r in curves if r['config_id']==c and r['top_c']==64 and r['R']==128)
            p = [x for x in paired if x['point_id']==r['point_id']]
            fixed.append(dict(dataset=ds, config_id=c, top_c=64, R=128, local_k=LK[ds],
                recall=float(np.mean([x['recall'] for x in p])),
                qps=read(folder/'FORMAL_INPUT_AUDIT.json')['nquery']/float(np.median([x['seconds'] for x in p])),
                source='P5 independent paired retest',
                target_passes={str(t):float(np.mean([x['recall'] for x in p]))>=t for t in TARGETS[ds]}))
            quality=read(folder/'quality'/c/'RESULT.json')
            if ds in ['COHERE','GIST']:
                source=ROOT/'V100/stpq/pure_quant_comparison/SUMMARY.csv'
                native=next(x for x in csv.DictReader(source.open()) if x['dataset']==ds and x['method_key']=='rabitq_individual')
                rmse=float(native['neighbor_rmse_mean'])
            else:
                source=P4/ds/'NATIVE_ERROR_REFERENCE.json'
                rmse=read(source)['neighbor_rmse']
            fp16=next(x for x in curves if x['config_id']=='Full FP16' and x['top_c']==64)
            rec=float(np.mean([x['recall'] for x in p]))
            old_quality.append(dict(dataset=ds,config_id=c,top_c=64,R=128,
                average_bits=quality['average_bits'],resident_mib=quality['resident_mib'],
                neighbor_rmse=quality['neighbor_rmse'],native_neighbor_rmse=rmse,
                rmse_ratio=quality['neighbor_rmse']/rmse,rmse_pass=quality['neighbor_rmse']<=rmse,
                recall=rec,fp16_recall=fp16['recall'],fp16_source=fp16['source'],
                fp16_loss_pp=(fp16['recall']-rec)*100,
                native_rmse_source=str(source),native_rmse_source_sha256=sha(source),
                interpretation='Old diagnostics only; no veto of P5 absolute-recall acceptance'))
        for c, measurements in read(folder/'STAGE_BREAKDOWN.json').items():
            for stage in measurements[0]:
                stages.append(dict(dataset=ds,config_id=c,top_c=64,R=128,stage=stage,
                    milliseconds_median=float(np.median([m[stage] for m in measurements])),
                    source='Independent CUDA event sampling, not wall-clock QPS'))
        for f in (folder/'quality').glob('*/RESULT.json'):
            r = read(f)
            for tensor, size in r['inventory'].items():
                memory.append(dict(dataset=ds,config_id=r['config_id'],tensor=tensor,bytes=size,
                    resident_bytes=r['resident_bytes'],neighbor_rmse=r['neighbor_rmse']))
        p = folder / 'cost/PREPARATION_COST.json'
        if p.exists():
            rows=[r for r in read(p) if r['trial']>=0]
            pure=read(folder/'cost/PURE_PREPARATION_COST.json')['rows']
            pure=[r for r in pure if r['trial']>=0]
            assert len(pure)==5 and all(r['includes_quantization'] is False for r in pure)
            preparation.append(dict(dataset=ds,
                native_partition_and_fast_export_build_s=float(np.median([r['native_partition_and_fast_export_build_s'] for r in rows])),
                pca_fit_s=float(np.median([r['pca_fit_s'] for r in pure])),
                pure_partition_s=float(np.median([r['partition_only_s'] for r in pure])),
                status='PURE_PREPARATION_MEASURED_SEPARATELY'))
    for name, rows in [('CALIBRATION_DIAGNOSTICS',diagnostic),('SENSITIVITY_SUMMARY',sensitivity),
                       ('FIXED_64_128_RESULTS',fixed),('MEMORY_BREAKDOWN',memory),('PREPARATION_COST_SUMMARY',preparation),
                       ('OLD_QUALITY_DIAGNOSTICS',old_quality),('QUERY_STAGE_TIMES',stages)]:
        csv_write(OUT/(name+'.csv'), rows)
    return diagnostic, fixed, preparation
