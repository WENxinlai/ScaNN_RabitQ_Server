"""Compare the old and new decisions interleaved; never update the selector lock."""
from .model import *
def run(ds):
    hw=locked('DEVICE_MODEL');dest=OUT/ds
    dev=check();old.extension();api.extension('fp16')
    ctx=base(ds);old.LK[ctx.ds]=ctx.inp['L']
    stages=[]
    for j in range(6):
        for p in [100,120]:
            for kind in (['p5','joint'] if (j+p//20)%2 else ['joint','p5']):
                check()
                torch.cuda.reset_peak_memory_stats();a=sync_time()
                if kind=='joint':
                    z=select(ctx,p,hw)[0]
                    s=z['joint']['s'];st=dict(stage=z['times'],visits=z['visits'])
                else:
                    z=old.scan(ctx)
                    s=(decide(ctx.meta,z['coverage'],ctx.meta['cap_bytes']*p//100)['selected'] or {}).get('dims')
                    st=dict(stage=z['times'])
                stages.append(dict(trial=j,method=kind,budget=p,seconds=sync_time()-a,s=s,peak=torch.cuda.max_memory_allocated(),uuid=dev,**st))
        check();dump(dest/'CAL_PAIR.json',stages)
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as pr:
            select(ctx,120,hw)
        ev=pr.key_averages()
        csv_write(dest/'PROFILE.csv',[dict(name=e.key,n=e.count,cpu_us=e.self_cpu_time_total,gpu_us=e.self_device_time_total) for e in sorted(ev,key=lambda t:-t.self_device_time_total)[:30]])
    except Exception as err:
        dump(dest/'PROFILE_FAILED.json',dict(error=str(err)))
    dump(dest/'calpair.done',dict(time=time.time()))
if __name__=='__main__':run(sys.argv[1])
