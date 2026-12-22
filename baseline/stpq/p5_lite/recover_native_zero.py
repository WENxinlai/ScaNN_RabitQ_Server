"""Preserve bad native-zero records; keep valid GIST STPQ curve timings."""
from .common import *
import shutil
def main():
    root=OUT/'GIST';archive=OUT/'attempts/native_zero_score/GIST'
    assert (root/'COMPLETE.json').exists() and not archive.exists()
    archive.mkdir(parents=True)
    rows=read(root/'CURVE_RESULTS.json')
    for name in ['CURVE_RESULTS.json','CURVE_RESULTS.csv','WINNER_LOCK.json','WINNER_LOCK.sha256',
                 'paired','COMPLETE.json','STATUS.json','STAGE_BREAKDOWN.json','QUERY_PATH_AUDIT.json']:
        shutil.move(str(root/name),str(archive/name))
    good=[r for r in rows if r['config_id']!='cuVS individual']
    dump(root/'CURVE_RESULTS.json',good);csv_write(root/'CURVE_RESULTS.csv',good)
    for folder in (root/'curves').iterdir():
        raw=folder/'RAW.json'
        if not raw.exists():continue
        data=read(raw);dest=archive/'curves'/folder.name;dest.mkdir(parents=True)
        shutil.copy2(raw,dest/'RAW_BEFORE_FIX.json')
        dump(raw,[r for r in data if r['config_id']!='cuVS individual'])
        hitdir=dest/'PER_QUERY_HITS';hitdir.mkdir()
        for p in (folder/'PER_QUERY_HITS').glob('cuVS_individual_*.npz'):
            shutil.move(str(p),str(hitdir/p.name))
    shutil.copy2(OUT/'logs/worker_dataset_GIST_LAUNCH.json',archive/'worker_dataset_GIST_LAUNCH.json')
    dump(archive/'RECOVERY.json',dict(time=time.time(),reason='Native search returns squared L2. With zero vectors, merge uses IP=1-dist/2, matching frozen P2. Negative distance ranks zero scores incorrectly.',
        invalid_native_points=13,valid_stpq_and_fp16_points_preserved=len(good),selection_changed=False,
        same_gpu_required=True,old_paired_results_excluded=True))
if __name__=='__main__':main()
