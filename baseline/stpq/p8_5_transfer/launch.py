from .core import *
from baseline.stpq.p6_build_profile.launch import idle
import shutil
def run(stage,dslist):
    waiting=[d for d in dslist if not (OUT/d/(stage+'.done')).exists()]
    busy={};failed=[]
    while busy or waiting:
        free=idle()
        for d in waiting.copy():
            f=OUT/d/'DEVICE.json'
            u=read(f)['uuid'] if f.exists() else next((x for x in free if x not in busy),None)
            if len(busy)>=7 or u not in free or u in busy:continue
            assert shutil.disk_usage(CACHE).free>2**31
            if not f.exists():dump(f,dict(uuid=u))
            free.remove(u);waiting.remove(d)
            log=OUT/'logs'/f'{stage}_{d}_{time.time_ns()}.log';log.parent.mkdir(exist_ok=True)
            py=PY
            with log.open('x') as stream:
                p=subprocess.Popen([str(py),'-Bu','-m','baseline.stpq.p8_5_transfer.'+('evaluate' if stage=='evaluate' else 'worker'),d,stage],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=u))
            start=time.time();dump(OUT/d/(log.stem+".start"),dict(time=start,uuid=u,pid=p.pid));print(d,u,p.pid,log.name,flush=True)
            busy[u]=(d,p,log.name)
        for u,(d,p,log) in list(busy.items()):
            rc=p.poll()
            if rc is not None:
                if rc:failed.append(d)
                else:dump(OUT/d/(stage+'.done'),dict(uuid=u,pid=p.pid,time=time.time(),log=log))
                del busy[u]
        if busy or waiting:time.sleep(3)
    if failed:raise RuntimeError(failed)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:] or DATASETS)
