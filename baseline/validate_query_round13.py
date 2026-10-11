"""Audit fixed-index routing transfer, timing, selection and archived plot sources."""
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics as st
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'V100/query_optimization/20261011_routing_transfer'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    for name, digest in read(OUT/'CORRECTNESS_PROVENANCE.json')['source_sha256'].items():
        assert sha(ROOT/name) == digest, name
    for name, count in [('CORRECTNESS',63),('MEMCHECK',63),('RACECHECK',17),('SYNCCHECK',17)]:
        r = read(OUT/f'{name}.json')
        assert r['status'] == 'passed' and r['count'] == count
        for source, digest in r.get('source_sha256', {}).items():
            assert sha(ROOT/source) == digest, source
    for name in ['MEMCHECK', 'SYNCCHECK']:
        assert 'ERROR SUMMARY: 0 errors' in (OUT/f'{name}.log').read_text()
    assert 'RACECHECK SUMMARY: 0 hazards' in (OUT/'RACECHECK.log').read_text()
    runs, checks = {}, {}
    for ds, batches in [('SIFT', [10000]), ('LAION', [1000,10000]), ('T2I', [1000,10000])]:
        r = read(OUT/f'{ds}.json')
        runs[ds] = r
        assert r['status'] == 'complete' and r['same_index_as_p0']
        assert r['index_fingerprints'] == read(ROOT/f'V100/query_optimization/20261008/{ds}.json')['index_fingerprints']
        assert r['ground_truth'] == read(ROOT/f'V100/query_optimization/20261008/{ds}.json')['ground_truth']
        assert set(r['selections']) == {str(b) for b in batches}
        assert r['timing']['warmups'] == 2 and r['timing']['groups'] == r['timing']['repeats'] == 3
        for name, digest in r['source_sha256'].items():
            assert sha(ROOT/name) == digest, name
        path = ROOT/r['history']['path']
        assert sha(path) == r['history']['sha256']
        history = read(path)['methods']['cuda_cached_fused']['measurements']
        records = r['full']+r['ablation']
        assert {v['batch_size'] for v in records} == set(batches)
        for row in records:
            expected = st.mean(row['preprocess_group_s'])+st.mean(row['pipeline_group_s'])
            assert len(row['preprocess_group_s']) == 3
            assert len(row['pipeline_group_s']) in [3, 6]
            assert abs(row['seconds']-expected) < 1e-10 and abs(row['qps']-row['batch_size']/expected) < 1e-5
            assert row['invalid_ids'] == row['duplicate_ids'] == 0
            assert row['cached'] == (row['variant'] != 'reference' and (ds=='SIFT' or (ds=='LAION' and row['batch_size']==1000)))
            assert row['scan_backend'] == row['variant'].removesuffix('_histogram')
            assert row['routing'] == ('histogram' if row['variant'].endswith('_histogram') else 'reference')
            if row['variant'] != 'reference':
                assert row['ids_equal'] and row['scores_equal']
        for batch in batches:
            sel = r['selections'][str(batch)]
            rows = [v for v in r['full'] if v['batch_size'] == batch]
            budgets = {v['top_c'] for v in history if v['batch_size'] == batch}
            assert len(budgets) == (44 if ds=='LAION' else 25)
            assert {v['variant'] for v in rows} == {'reference', sel['previous'], sel['tile_winner']}
            for variant in {v['variant'] for v in rows}:
                vr = [v for v in rows if v['variant'] == variant]
                assert len(vr) == len(budgets) and {v['top_c'] for v in vr} == budgets
            refs = {v['top_c']: v for v in rows if v['variant'] == 'reference'}
            prev = {v['top_c']: v for v in rows if v['variant'] == sel['previous']}
            for v in records:
                if v['batch_size'] == batch:
                    assert v['recall_at_10'] == refs[v['top_c']]['recall_at_10']
            ar = [v for v in r['ablation'] if v['batch_size'] == batch]
            assert len(ar) == 9
            diag = {max((v for v in history if v['batch_size'] == batch and v['recall_at_10'] >= target),
                        key=lambda v: v['qps'])['top_c'] for target in [.9, .95, .98]}
            assert {v['top_c'] for v in ar} == diag
            assert sel['previous'] == {'SIFT':'scan_v8_q64_prefetch','LAION':'scan_v7_q32_prefetch','T2I':'scan_v6_q32_alias'}[ds]
            new_variants = [sel['previous']+'_histogram']
            variants = {'reference', sel['previous'], *new_variants}
            for c in diag:
                assert {v['variant'] for v in ar if v['top_c'] == c} == variants
            ablation_scores = {}
            for variant in variants-{'reference'}:
                dr = []
                for c in diag:
                    dr.append(next(v['qps'] for v in ar if v['top_c'] == c and v['variant'] == variant) /
                              next(v['qps'] for v in ar if v['top_c'] == c and v['variant'] == sel['previous']))
                ablation_scores[variant] = dict(min=min(dr), geomean=math.exp(st.mean(math.log(x) for x in dr)))
                for key in ['min', 'geomean']:
                    assert abs(ablation_scores[variant][key]-sel['ablation_vs_previous'][variant][key]) < 1e-10
            eligible = [v for v in ablation_scores if ablation_scores[v]['min'] >= 1]
            assert sel['tile_winner'] == max(new_variants, key=lambda v: ablation_scores[v]['geomean'])
            candidate = [v for v in rows if v['variant'] == sel['tile_winner']]
            ratios = [v['qps']/prev[v['top_c']]['qps'] for v in candidate]
            accepted = sel['tile_winner'] != sel['previous'] and min(ratios) >= 1
            assert sel['accepted'] == accepted
            assert sel['final_variant'] == (sel['tile_winner'] if accepted else sel['previous'])
            assert abs(sel['full_vs_previous_min']-min(ratios)) < 1e-10
            assert abs(sel['full_vs_previous_median']-st.median(ratios)) < 1e-10
            final = [v for v in rows if v['variant'] == sel['final_variant']]
            assert all(v['qps'] >= prev[v['top_c']]['qps'] and v['qps'] >= refs[v['top_c']]['qps'] for v in final)
            checks[f'{ds}/{batch}'] = dict(budgets=len(budgets), accepted=accepted,
                                          final=sel['final_variant'], all_outputs_equal=True)
        samples = [json.loads(line) for line in (OUT/f'{ds}.gpu.jsonl').read_text().splitlines()]
        assert samples
        for sample in samples:
            assert sample['processes'].startswith('gpu_uuid'), sample
            for line in sample['processes'].splitlines():
                if line.startswith(r['gpu_uuid']+','):
                    assert int(line.split(',')[1]) == sample['pid'], line
        checks[ds+'_gpu_samples'] = len(samples)
    ordered=[runs[ds] for ds in ['SIFT','LAION','T2I']]
    assert len({r['gpu_uuid'] for r in ordered})==1
    assert all(datetime.fromisoformat(a['finished'])<=datetime.fromisoformat(b['started']) for a,b in zip(ordered,ordered[1:]))
    for item in read(OUT/'PLOT_SOURCES.json').values():
        assert sha(ROOT/item['path']) == item['sha256']
    prior = {}
    paths = ['integration_copy.py']+[v for v in subprocess.check_output(
        ['git','ls-tree','-r','--name-only','0de5f69','baseline/query_kernels'],text=True).splitlines()
        if Path(v).suffix in ['.py','.cu','.cpp']]
    for name in paths:
        assert (ROOT/name).read_bytes() == subprocess.check_output(['git', 'show', '0de5f69:'+name])
        prior[name] = sha(ROOT/name)
    (OUT/'REFERENCE_PRESERVATION.json').write_text(json.dumps(dict(base_commit='0de5f69', unchanged=prior), indent=2)+'\n')
    artifacts = {p.name: sha(p) for p in OUT.iterdir() if p.suffix in ['.json', '.jsonl', '.log', '.csv', '.png', '.md']
                 and p.name != 'VALIDATION.json'}
    result = dict(status='passed', checks=checks, single_gpu_single_process=True, source_hashes_match=True,
                  routing_and_integration_correctness_cases=63, memcheck_errors=0, racecheck_cases=17, synccheck_cases=17,
                  gpu_uuid=runs['SIFT']['gpu_uuid'], artifact_sha256=artifacts,
                  note='GPU interference checked per timing group and sampled every 5s. SIFT small batch and other baselines historical.')
    (OUT/'VALIDATION.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    main()
