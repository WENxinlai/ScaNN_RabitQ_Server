"""Two-worker scheduler. Preserve per-device affinity and completion checkpoints."""
from .common import *
from baseline.stpq.p6_build_profile.launch import idle
import shutil
def run():
    locked('LOCK');verify_sources()
    queue=[d for d in [*WORK,*DIAG] if not loc(d+'/DONE').exists()]
    busy={};failed=[]
    (OUT/'logs').mkdir(exist_ok=True)
    while queue or busy:
        free=idle()
        for d in queue.copy():
            if len(busy)>=2:break
            spec=OUT/d/'DEVICE.json'
            hist=read(Y/d/'DEVICE.json')['uuid']
            use=read(spec)['uuid'] if spec.exists() else hist if d in DIAG or hist in free else next(iter(free),None)
            if use not in free or use in busy:continue
            available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
            assert available>=48*1024**2 and shutil.disk_usage(TMP).free>2**31
            if not spec.exists():dump(spec,dict(uuid=use))
            free.remove(use);queue.remove(d)
            tag=d+'/run_'+str(time.time_ns())
            log=OUT/'logs'/(tag.split('/')[1]+'_'+d+'.log')
            with log.open('x') as output:
                p=subprocess.Popen([str(PY),'-Bu','-m',__package__+'.measure',d],env=dict(os.environ,CUDA_VISIBLE_DEVICES=use),
                          stdout=output,stderr=subprocess.STDOUT,cwd=ROOT)
            info=dict(time=time.time(),pid=p.pid,uuid=use,dataset=d,log=log.name)
            seal(tag+'_start',info)
            print('START',info,flush=True);busy[use]=p,tag,info
        for u,(p,tag,info) in list(busy.items()):
            code=p.poll()
            if code is None:continue
            end=time.time()
            seal(tag+'_exit',dict(**info,end=end,seconds=end-info['time'],code=code))
            print('EXIT',tag,code,flush=True)
            if code:failed.append(tag)
            del busy[u]
        if queue or busy:time.sleep(2)
    if failed:raise RuntimeError(failed)
if __name__=='__main__':run()
