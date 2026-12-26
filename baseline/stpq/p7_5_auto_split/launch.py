from .common import *
from baseline.stpq.p6_build_profile.launch import idle
def run(stage,dslist):
    waiting=[d for d in dslist if not (OUT/d/(stage+'.done')).exists()]
    busy={};failed=[]
    while busy or waiting:
        free=idle()
        for ds in waiting.copy():
            f=OUT/ds/'DEVICE.json'
            known={read(z)['uuid'] for z in OUT.glob('*/DEVICE.json')}
            u=read(f)['uuid'] if f.exists() else next((x for x in free if x not in known),None)
            if u not in free or u in busy:continue
            assert shutil.disk_usage(OUT).free>2**31
            if not f.exists():dump(f,dict(uuid=u))
            free.remove(u);waiting.remove(ds)
            log=OUT/'logs'/f'{stage}_{ds}_{time.time_ns()}.log';log.parent.mkdir(exist_ok=True)
            with log.open('x') as stream:
                p=subprocess.Popen([str(PY),'-Bu','-m','baseline.stpq.p7_5_auto_split.'+stage,ds],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=u))
            print(ds,u,p.pid,log.name,flush=True)
            busy[u]=(ds,p,log.name)
        for u,(d,p,log) in list(busy.items()):
            rc=p.poll()
            if rc is not None:
                if rc:failed.append(d)
                else:dump(OUT/d/(stage+'.done'),dict(uuid=u,pid=p.pid,time=time.time(),log=log))
                del busy[u]
        if busy or waiting:time.sleep(3)
    if failed:raise RuntimeError(failed)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:] or DATASETS)
