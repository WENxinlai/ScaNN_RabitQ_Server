"""Pure partition/PCA preparation: approved separate diagnostic, no index swap."""
from .common import *
from .data import Context,gpu
from .execution import exclusive,clear
from .cost import Peak
import argparse,ctypes as ct,torch
@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',required=True);ds=parser.parse_args().dataset
    configure();uuid=exclusive();ctx=Context(ds,selector=True)
    binary=CACHE/'partition_cost.so';lib=ct.CDLL(str(binary));ptr=ct.c_void_p
    lib.p5_partition.argtypes=[ptr,ct.c_int64,ct.c_int,ct.c_int,ptr,ptr,ptr]
    lib.p5_partition.restype=ct.c_int;lib.p5_partition_error.restype=ct.c_char_p
    result=[]
    for trial in range(-1,5):
        exclusive();clear();torch.cuda.reset_peak_memory_stats()
        with Peak() as peak:
            start=sync_time();x=ctx.x[ctx.mapping].contiguous()
            c=torch.empty_like(ctx.c);labels=torch.empty(len(x),device='cuda',dtype=torch.uint32)
            status=lib.p5_partition(x.data_ptr(),len(x),ctx.d,len(c),c.data_ptr(),labels.data_ptr(),torch.cuda.current_stream().cuda_stream)
            if status:raise RuntimeError(lib.p5_partition_error().decode())
            partition_s=sync_time()-start
            start=sync_time();sample=np.random.default_rng(100).choice(len(x),100000,replace=False);ids=gpu(sample).long()
            ll=labels.long();z=(x[ids]-c[ll[ids]]).double();cov=z.T@z/len(z);ev,p=torch.linalg.eigh(cov);p=p.flip(1).float()
            pca_s=sync_time()-start
        exclusive()
        assert torch.isfinite(c).all() and torch.isfinite(ev).all() and int(ll.min())>=0 and int(ll.max())<len(c)
        at=ids[:512];dist=x[at].square().sum(1)[:,None]+c.square().sum(1)[None]-2*(x[at]@c.T)
        gap=dist.gather(1,ll[at,None]).flatten()-dist.min(1).values
        assert float(gap.max())<=1e-4
        result.append(dict(trial=trial,partition_only_s=partition_s,pca_fit_s=pca_s,
            includes_quantization=False,includes_zero_compaction=True,pca_sample_n=100000,
            prediction_max_l2_gap=float(gap.max()),centers_sha256=ah(c.cpu().numpy()),
            labels_sha256=ah(labels.cpu().numpy()),gpu_uuid=uuid,
            nvml_peak_mib=peak.peak/2**20,torch_peak_mib=torch.cuda.max_memory_allocated()/2**20))
        dump(OUT/ds/'cost/PURE_PREPARATION_COST.json',dict(rows=result,binary_sha256=sha(binary),
            source_sha256=sha(CODE/'partition_cost.cu'),frozen_inputs_replaced=False,
            protocol='Native defaults, sample seed137, same balanced fit/predict; PCA residual second moment sample100K seed100; 1 warmup plus5 measured',
            time=time.time()))
        del x,c,labels,ll,z,cov,ev,p,dist,gap;clear()
    print('PURE PREPARATION DONE',ds,flush=True)
if __name__=='__main__':main()
