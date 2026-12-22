"""One-time recovery of DEEP A/B same-dimension import collision.

Preserve every invalid discovery/retest artifact. Selection and diagnostic
inputs stay locked; no tuning based on the exposed formal results.
"""
from .common import *
import shutil

def main():
    root=OUT/'DEEP256';archive=OUT/'attempts/history_template_identity/DEEP256'
    assert not archive.exists(), 'Recovery already recorded; do not archive a second time'
    archive.mkdir(parents=True)
    moved=[]
    for p in list(root.iterdir()):
        if p.name in ['selection','diagnostics']:continue
        moved.append(dict(path=str(p),sha256=sha(p) if p.is_file() else None))
        shutil.move(str(p),str(archive/p.name))
    for name in ['worker_dataset_DEEP256_LAUNCH.json','cost_dataset_DEEP256_LAUNCH.json']:
        shutil.copy2(OUT/'logs'/name,archive/name)
    dump(archive/'RECOVERY.json',dict(time=time.time(),reason='Dimension-only historical import collided with Mode B sharing two Mode A cuts. Correct filter requires family A and bits [16,8,4].',
        invalid_historical_rows=102,moved=moved,selection_changed=False,
        comparison_policy='Repeat entire DEEP paired comparison and cost on one newly idle GPU; previous GPU1 occupied by foreign task, never interrupted.',
        excluded_from_final_statistics=True))
    print('Preserved invalid DEEP attempt:',archive)
if __name__=='__main__':main()
