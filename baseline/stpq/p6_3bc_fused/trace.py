from .bench import *
from baseline.stpq.p6_build_profile.extract import extract
if __name__=='__main__':
    ds,v=sys.argv[1:3]
    preflight()
    inp=inputs(ds)
    z=sample(inp,v,'B')
    rec=Recorder()
    exclusive()
    torch.cuda.cudart().cudaProfilerStart()
    torch.cuda.nvtx.range_push('P6_BUILD_B')
    t=sync();out=operation(inp,v,'B',None,rec);secs=sync()-t
    torch.cuda.nvtx.range_pop()
    torch.cuda.cudart().cudaProfilerStop()
    check(inp,v,'B',out,None)
    dump(OUT/ds/('NVTX_'+v+'.json'),dict(seconds=secs,stages=rec.result()))
    p6.release(out)
