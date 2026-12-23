from .common import *
from baseline.stpq.p6_build_profile.extract import extract
def main(ds):
    win=locked('WINNER')['winner']
    for v in ['V0',win]:
        dest=OUT/ds/('TRACE_'+v+'.json')
        if dest.exists():continue
        exclusive()
        assert shutil.disk_usage(ROOT).free>6*2**30
        stem=CACHE/f'trace_{ds}_{v}_{time.time_ns()}'
        cmd=['nsys','profile','--trace=cuda,nvtx,osrt','--sample=none','--cpuctxsw=none','--capture-range=cudaProfilerApi','--capture-range-end=stop','--output='+str(stem),str(PY),'-B','-m',MOD+'trace',ds,v]
        subprocess.run(cmd,check=True)
        report=stem.with_suffix('.nsys-rep');sql=stem.with_suffix('.sqlite')
        subprocess.run(['nsys','export','--type=sqlite','--output='+str(sql),str(report)],check=True,stdout=subprocess.DEVNULL)
        info=dict(sqlite=str(sql),report_sha256=sha(report),bytes=report.stat().st_size,cmd=cmd)
        marker=OUT/ds/('NSYS_STPQ_'+v+'.json')
        dump(marker,info)
        data=extract(marker)
        for group in data:
            for row in group:row['method']=v
        dump(dest,dict(zip(['summary','kernels','apis','copies'],data)))
        print(data[0])
if __name__=='__main__':
    # Only the child process may initialize a CUDA context. It runs full preflight.
    ds=sys.argv[1]
    root=OUT/ds
    u=exclusive()
    assert u==read(root/'DEVICE.json')['uuid'] and not (root/'timeline.done').exists()
    try:
        main(ds)
        exclusive()
        dump(root/'timeline.done',dict(time=time.time(),uuid=u,pid=os.getpid()))
    except Exception:
        dump(root/('timeline'+str(time.time_ns())+'.failure.json'),dict(error=traceback.format_exc()))
        raise
