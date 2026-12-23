"""Synchronize the global validation and selection gates, then advance each card independently."""
from .common import *
from concurrent.futures import ThreadPoolExecutor
def invoke(args):
    return subprocess.run([str(PY),'-B','-m',MOD+args[0],*args[1:]],cwd=ROOT).returncode
def complete(d):
    failures=[]
    for phase in ['formal','online','optional','timeline']:
        if phase=='timeline' and d=='GIST':continue
        if phase=='optional' and 'formal' in failures:continue
        if invoke(['common',phase,d]):
            failures.append(phase)
    return failures
def main():
    for d in DATASETS:
        assert (OUT/d/'verify.done').exists(),d
    if not (OUT/'WINNER.json').exists():
        assert invoke(['common','selection'])==0
        assert invoke(['decide'])==0
    with ThreadPoolExecutor(max_workers=5) as pool:
        status=dict(zip(DATASETS,pool.map(complete,DATASETS)))
    print(status,flush=True)
    if any(status.values()):sys.exit(1)
if __name__=='__main__':main()
