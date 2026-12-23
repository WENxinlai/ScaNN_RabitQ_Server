from .common import *
configure()
from .worker import operation,validate,release
from .data import Inputs
from .instrument import Recorder
import torch,argparse
def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--method',required=True);a=p.parse_args();exclusive();inp=Inputs(a.dataset)
 out=operation(inp,a.method,'B');sync();release(out)
 exclusive();rec=Recorder();torch.cuda.cudart().cudaProfilerStart();torch.cuda.nvtx.range_push('P6_BUILD_B');t=sync();out=operation(inp,a.method,'B',rec=rec);seconds=sync()-t;torch.cuda.nvtx.range_pop();torch.cuda.cudart().cudaProfilerStop()
 summary=dict(seconds=seconds,stages=rec.result(),gpu_uuid=exclusive(),time=time.time(),method=a.method,dataset=a.dataset,scope='Independent instrumented B; excluded from formal ratios')
 summary['audit']=validate(inp,a.method,'B',out,None);dump(OUT/a.dataset/('TRACE_'+a.method.replace(' ','_')+'.json'),summary);release(out)
if __name__=='__main__':main()
