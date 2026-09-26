"""Authorized T2I B10000 L96/160/192 supplement; never build or delete an index."""
import json
import os
import statistics
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path

from scan_saved import OUT, sha, dataset, measure, recall
from resident import Bang, compile_resident

LENGTHS = (96, 160, 192)

def main():
    output = OUT/'T2I_supplement_floor512.json'
    if output.exists():
        raise FileExistsError(output)
    previous = json.loads((OUT/'T2I.json').read_text())
    index_dir = OUT/'index/T2I'
    files = {p.name: sha(p) for p in index_dir.iterdir() if p.is_file()}
    for key, name in [('graph_sha256','graph.bin'), ('pq_sha256','index_pq_compressed.bin'),
                      ('pivots_sha256','index_pq_pivots.bin')]:
        assert files[name] == previous['index'][key], key
    x,q,gt,meta = dataset('T2I')
    assert meta == previous['ground_truth']
    libs = {L: compile_resident(200,100,L,capacity_floor=512) for L in LENGTHS}
    report = dict(status='running',capacity='max(512,L+120,2L)',dataset='T2I',
        base_shape=list(x.shape), query_shape=list(q.shape), ground_truth=meta,
        index=previous['index'], index_files_sha256=files,
        previous_sha256=sha(OUT/'T2I.json'), measurements=[], failures=[],
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),pid=os.getpid(),
        binaries={str(L):json.loads((p.parent/'BUILD.json').read_text()) for L,p in libs.items()},
        source_sha256={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('resident.py'),Path(__file__).with_name('resident.cu')]},
        timing=dict(warmup=2,groups=3,repeats_per_group=3,
                    includes='resident reset, PQ lookup, traversal/control sync, exact rerank/top10, final sync',
                    excludes='build, index/query upload, output download, GT, compilation'))
    def save():
        output.write_text(json.dumps(report,indent=2)+'\n')
    save()
    stop = threading.Event()
    def monitor():
        with (OUT/'T2I_supplement_gpu.jsonl').open('x') as f:
            while not stop.is_set():
                sample={'time':datetime.now(timezone.utc).isoformat()}
                for key, query in [('gpu','--query-gpu=index,uuid,memory.used,utilization.gpu'),
                                   ('processes','--query-compute-apps=gpu_uuid,pid,used_memory')]:
                    sample[key]=subprocess.check_output(['nvidia-smi',query,'--format=csv,noheader'],text=True)
                f.write(json.dumps(sample)+'\n');f.flush()
                stop.wait(5)
    thread=threading.Thread(target=monitor);thread.start()
    try:
        for L in LENGTHS:
            idx=None
            try:
                idx=Bang(index_dir/'graph.bin',index_dir/'index',q,previous['index']['medoid'],L,library=libs[L])
                _,groups=measure(idx.search,idx.sync)
                ids=idx.download(); result=recall(ids,gt,len(x))
                assert result['valid'], result
                report['measurements'].append(dict(batch_size=10000,params=dict(L=L),parent_capacity=512,
                    pipeline_group_seconds=groups,qps=10000/statistics.mean(groups),**result))
                print(L,report['measurements'][-1],flush=True)
            except Exception as e:
                report['failures'].append(dict(batch_size=10000,L=L,error=str(e)))
                print(L,'FAILED',str(e),flush=True)
            finally:
                if idx is not None:idx.close()
                save()
        assert files == {p.name:sha(p) for p in index_dir.iterdir() if p.is_file()}
        report['index_unchanged']=True
        report['status']='complete' if not report['failures'] else 'partial'
        save()
    finally:
        stop.set();thread.join()

if __name__=='__main__':main()
