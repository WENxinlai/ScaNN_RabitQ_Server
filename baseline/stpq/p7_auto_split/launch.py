from .common import *
from baseline.stpq.p6_build_profile.launch import idle
def run(kind,datasets):
    if kind=='formal':locked('SELECTOR_LOCK')
    waiting=[d for d in datasets if not (OUT/d/(kind+'.done')).exists()]
    jobs={};bad=[]
    while jobs or waiting:
        free=idle()
        for ds in waiting.copy():
            folder=OUT/ds;device=folder/'DEVICE.json'
            taken={read(p)['uuid'] for p in OUT.glob('*/DEVICE.json')}
            uuid=read(device)['uuid'] if device.exists() else next((x for x in free if x not in taken),None)
            if uuid not in free or uuid in jobs:continue
            if not device.exists():dump(device,dict(uuid=uuid))
            free.remove(uuid)
            log=OUT/'logs'/f'{kind}_{ds}_{time.time_ns()}.log'
            with log.open('x') as f:
                proc=subprocess.Popen([str(PY),'-Bu','-m','baseline.stpq.p7_auto_split.'+kind,ds],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid))
            print(ds,uuid,proc.pid,log.name,flush=True)
            jobs[uuid]=(ds,proc);waiting.remove(ds)
        for u,(d,p) in list(jobs.items()):
            ret=p.poll()
            if ret is not None:
                if ret:bad.append(d)
                del jobs[u]
        if jobs or waiting:time.sleep(4)
    if bad:raise RuntimeError(bad)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:] or DATASETS)
