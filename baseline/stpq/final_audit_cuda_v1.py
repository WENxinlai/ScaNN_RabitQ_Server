"""Read-only result checks and provenance after the confirmed CUDA v1 grid."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'V100/stpq/cuda_v1'
def read(path):
    return json.loads(path.read_text())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

records = []
for ds, batches, r in [('SIFT', [1000, 10000], 128), ('GIST', [1000], 64), ('LAION', [448], 128)]:
    folder = OUT / ds
    points = list(csv.DictReader((folder / 'POINTS.csv').open()))
    expected = {(b, m, t, d) for b in batches
                for m in ('fp16', 'rabitq', 'decoupled16', 'decoupled32', f'decoupled{r}')
                for t in (16, 24, 32, 48, 64, 96, 128) for d in ('forward', 'reverse')}
    actual = {(int(v['batch']), v['method'], int(v['top_c']), v['direction']) for v in points}
    assert actual == expected and len(actual) == len(points)
    for p in points:
        assert 0 <= float(p['recall']) <= 1
        assert all(math.isfinite(float(p[k])) and float(p[k]) > 0
                   for k in ('time_s', 'qps', 'trial0_s', 'trial1_s', 'trial2_s'))
        assert math.isclose(float(p['time_s']) * float(p['qps']), int(p['batch']), rel_tol=1e-10)
    q = read(folder / 'QUALITY.json')
    assert q['passed'] and len(q['rows']) == 9 and len(q['historical']) == 3
    assert all(v['recall_delta'] == 0 and v['final_id_set_equal_fraction'] == 1 for v in q['rows'])
    for h in q['historical']:
        v = next(v for v in q['rows'] if v['local_k'] == r and v['top_c'] == int(h['top_c']))
        assert math.isclose(v['recall'], float(h['final_recall']), abs_tol=1e-12)
    assert read(folder / 'BASELINE_OUTPUT_AUDIT.json')['passed']
    assert read(folder / 'POSTRUN_AUDIT.json')['passed']
    manifest = read(folder / 'MANIFEST.json')
    for filename in ('scann_indexing.py', 'gemini_quantize.py', 'integration_copy.py'):
        assert digest(ROOT / filename) == manifest['sources'][filename], filename
    assert read(folder / 'PROGRESS.json')['stage'] == 'complete'
    records.append(dict(dataset=ds, points=len(points), independent_quality_cases=9,
                        v2_quality_control_cases=3, production_files_unchanged=True))

extraction = read(OUT / 'QUANTIZER_EXTRACTION_AUDIT.json')
assert len(extraction) == 3
assert all(v['candidate_scores_exact'] and all(v['codes_scales_norms_exact']) for v in extraction)
sources = {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / 'baseline/stpq').iterdir())
           if p.suffix in ('.py', '.cu', '.cpp', '.md')}
dependencies = [ROOT / 'gemini_quantize.py'] + list((ROOT / 'baseline/query_kernels').glob('*.py')) + list((ROOT / 'baseline/query_kernels').glob('*.cu'))
result = dict(passed=True, datasets=records, formal_rows=sum(r['points'] for r in records),
              aggregated_rows=140, quantizer_extraction_exact=True, archived_source_sha256=sources,
              query_dependency_sha256={str(p.relative_to(ROOT)):digest(p) for p in dependencies},
              note='Original per-dataset MANIFEST preserves measurement source hashes. '
                   'Post-run packaging isolated the identical quantizer; final source hashes are separate.')
(OUT / 'FINAL_AUDIT.json').write_text(json.dumps(result, indent=2) + '\n')
recovery = read(OUT / 'RECOVERY.json')
recovery.update(state='complete', gist_grid_remeasured=True, postrun_audits_passed=True)
(OUT / 'RECOVERY.json').write_text(json.dumps(recovery, indent=2) + '\n')
print(json.dumps(dict(passed=True, datasets=records), indent=2))
