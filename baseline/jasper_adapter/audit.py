"""CPU audit of Jasper provenance, timings, returned arrays and shared cosine GT."""
import json
from pathlib import Path
import statistics
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'baseline')]
from baseline.jasper_adapter.runner import BEAMS, SOURCE, check_output
from hitcher_adapter.common import sha, write
from benchmark_index_build import dataset

OUT=ROOT/'V100/similarity_join_analysis/20261030_jasper'


def main():
    manifest=json.loads((OUT.parent/'20261030_jasper_setup/SOURCE_MANIFEST.json').read_text())
    for relative,digest in manifest['source_files_sha256'].items():
        assert sha(SOURCE/relative)==digest,relative
    assert sha(SOURCE/'python/jasper/lib/libjasper_ffi.so')==manifest['ffi_sha256']
    result=dict(status='complete',datasets={},source_headers_unchanged=True)
    for ds in ['SIFT','T2I','LAION']:
        run=json.loads((OUT/ds/'RESULT.json').read_text())
        assert run['status']=='complete'
        assert run['runner_sha256']==sha(ROOT/'baseline/jasper_adapter/runner.py')
        assert run['ffi_sha256']==manifest['ffi_sha256']
        assert run['source_commit']==manifest['repositories']['jasper']['commit']
        assert run['source_patch_sha256']==manifest['patch_sha256']
        assert len(run['builds'])==3
        assert len(run['measurements'])==28
        assert {(v['batch_size'],v['beam_width']) for v in run['measurements']}=={(b,w) for b in [1000,10000] for w in BEAMS}
        assert all(not r.get('foreign') and not r.get('error') for r in run['gpu_monitor'])
        for v in run['builds']:
            assert abs(v['total_s']-sum(v[k] for k in ['convert_s','graph_s','quantize_s']))<1e-8
        x,q,gt,_,_,_=dataset(ds)
        checks=[]
        for v in run['measurements']:
            assert v['valid'] and len(v['groups_seconds'])==3
            assert abs(v['qps']-v['batch_size']/statistics.mean(v['groups_seconds']))<1e-6
            output=Path(v['outputs']['path']);assert sha(output)==v['outputs']['sha256']
            with np.load(output,allow_pickle=False) as f:
                checked=check_output(f['ids'],f['distances'],x,q[:v['batch_size']],gt[:v['batch_size'],:10])
            assert checked['valid']
            for key in ['ids_sha256','scores_sha256','recall_at_10','returned_l2_max_abs_error']:
                assert checked[key]==v[key],(ds,v['beam_width'],key)
            checks.append(dict(batch=v['batch_size'],beam=v['beam_width'],valid=True,recall=v['recall_at_10'],score_error=checked['returned_l2_max_abs_error']))
        assert sha(Path(run['saved_index']['path']))==run['saved_index']['sha256']
        result['datasets'][ds]=dict(points=checks,build_count=3,gpu_monitor_samples=len(run['gpu_monitor']),saved_index_valid=True)
        del x,q,gt
    write(OUT/'AUDIT.json',result)
    print(json.dumps({ds:len(v['points']) for ds,v in result['datasets'].items()}))


if __name__=='__main__':main()
