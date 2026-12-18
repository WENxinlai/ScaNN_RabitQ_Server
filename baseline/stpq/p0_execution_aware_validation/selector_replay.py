"""Independent CPU-process replay after preflight; scratch output stays untracked."""
from .common import *
def main():
    started=time.time();dest=CACHE/'allocator_replay';dest.mkdir(parents=True,exist_ok=True)
    log=OUT/'logs/allocator_replay.log'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    with log.open('ab') as f:
        code='from pathlib import Path; import sys; from baseline.stpq.p0_execution_aware_validation import constrained_allocator as m; m.OUT=Path(sys.argv[1]); m.main()'
        child=subprocess.Popen([str(PYTHON),'-B','-u','-c',code,str(dest)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        dump(OUT/'launches/allocator_replay.json',dict(pid=child.pid,started=started,cpu_only=True,gpu_uuid=None))
        rc=child.wait();assert rc==0,('CPU replay failed',rc)
    original=OUT/'constrained_allocator';replayed=dest/'constrained_allocator'
    a,b=read(original/'SELECTION_LOCK.json'),read(replayed/'SELECTION_LOCK.json')
    for k in ['selected','integer_bounds','constants','spectra_sha256','prior_lock_sha256','named_candidates','integer_candidates']:assert a[k]==b[k],k
    exact={name:sha(original/name)==sha(replayed/name) for name in ['ALL_CANDIDATES.csv','SELECTED_CONFIGS.csv','FEASIBILITY_SUMMARY.csv','CALIBRATION.json','INTEGER_LOWER_BOUNDS.csv']}
    assert all(exact.values())
    # gzip container timestamps can differ; compare decompressed bytes instead.
    import gzip
    def rawsha(p):
        h=hashlib.sha256()
        with gzip.open(p,'rb') as f:
            for block in iter(lambda:f.read(8<<20),b''):h.update(block)
        return h.hexdigest()
    h=rawsha(original/'ALL_INTEGER_CANDIDATES.csv.gz');assert h==rawsha(replayed/'ALL_INTEGER_CANDIDATES.csv.gz')
    dump(original/'REPLAY_VERIFICATION.json',dict(status='PASS',separate_process=True,started=started,ended=time.time(),pid=child.pid,
        exact_files=exact,integer_candidate_uncompressed_sha256=h,scratch=str(dest),query_or_quality_read=False,
        access_audit=read(replayed/'FILE_ACCESS_AUDIT.json'),selection_values_identical=True,
        note='Independent rerun after CPU/GPU preflight; initial selector also performed its own isolation/calibration self-checks.'))
    print('Independent selector replay PASS')
if __name__=='__main__':main()
