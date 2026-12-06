"""cuVS native LUT16, preserving zero vectors in logical cosine search."""
import argparse,ctypes,gc
import numpy as np
import torch
from .common import *
class Native:
    def __init__(self,x,k,fast):
        self.lib=ctypes.CDLL(str(CACHE/'librabitq_final.so'))
        self.lib.rb_error.restype=ctypes.c_char_p
        self.lib.rb_build.restype=ctypes.c_void_p
        self.lib.rb_build.argtypes=[ctypes.c_void_p,ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
        self.lib.rb_search.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64,ctypes.c_int64,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
        self.lib.rb_free.argtypes=[ctypes.c_void_p]
        self.handle=self.lib.rb_build(x.data_ptr(),len(x),x.shape[1],k,int(fast),torch.cuda.current_stream().cuda_stream)
        if not self.handle:raise RuntimeError(self.lib.rb_error().decode())
    def close(self):
        if self.handle:self.lib.rb_free(self.handle);self.handle=None
    def search(self,q,tc):
        ids=torch.empty((len(q),10),dtype=torch.int64,device='cuda');dist=torch.empty((len(q),10),device='cuda')
        status=self.lib.rb_search(self.handle,q.data_ptr(),len(q),q.shape[1],tc,ids.data_ptr(),dist.data_ptr())
        if status:raise RuntimeError(self.lib.rb_error().decode())
        return ids,dist

@torch.no_grad()
def main(ds,kind,smoke=False):
    configure();method='rabitq_'+kind;dest=OUT/('setup/native_smoke' if smoke else 'query')/ds/method;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'RESULT.json').exists():return
    if smoke:
        d={'SIFT':128,'LAION':512,'GIST':960}[ds]
        x=torch.nn.functional.normalize(torch.randn(8192,d,device='cuda'),dim=1);x[-10:]=0;q=x[:16].clone();gt=(q@x.T).topk(10).indices.cpu().numpy();k=32
    else:
        src=CACHE/'input'/ds;x=torch.from_numpy(np.array(np.load(src/'base.npy',mmap_mode='r'),copy=True)).cuda();q=torch.from_numpy(np.load(src/'query.npy')).cuda();gt=np.load(src/'gt.npy');k=2000
    def build():
        clean();free0=torch.cuda.mem_get_info()[0];start=time.perf_counter()
        nonzero=x.square().sum(1)>0;mapping=torch.where(nonzero)[0];zeros=torch.where(~nonzero)[0][:10];xx=x[mapping]
        idx=Native(xx,k,kind=='fast');torch.cuda.synchronize();dt=time.perf_counter()-start
        # Native index owns codes; source xx is unnecessary after construction.
        del xx;clean();free1=torch.cuda.mem_get_info()[0]
        return idx,mapping,zeros,dict(total_build_s=dt,index_device_used_difference_bytes=free0-free1,resident_kind='device free-memory difference estimate includes native allocator effects; not exact inventory',mapping_bytes=mapping.numel()*8,zero_ids_bytes=zeros.numel()*8,physical_rows=len(mapping),logical_rows=len(x))
    def call(idx,mapping,zeros,qq,tc):
        ids,dist=idx.search(qq,tc);valid=(ids>=0)&(ids<len(mapping));ids=mapping[ids.clamp(0,len(mapping)-1)].masked_fill(~valid,-1)
        scores=1-dist*.5;scores.masked_fill_(~valid,-torch.inf)
        if len(zeros):
            ids=torch.cat((ids,zeros[None].expand(len(qq),-1)),1);scores=torch.cat((scores,torch.zeros((len(qq),len(zeros)),device='cuda')),1)
            score,at=scores.topk(10,1);ids=ids.gather(1,at)
        # Exact zero query has identical zero score for every original row.
        zq=qq.square().sum(1)==0
        ids=torch.where(zq[:,None],torch.arange(10,device='cuda')[None],ids)
        return ids
    warm,mp,z,_=build();call(warm,mp,z,q[:16],min(16,k));torch.cuda.synchronize();warm.close();del warm,mp,z;clean()
    raw=[];builds=[];grid=[k] if smoke else TCS
    for trial in range(1 if smoke else 3):
        idx,mp,z,meta=build();builds.append(meta)
        try:
            if trial==0:
                if smoke:
                    zero_ids=call(idx,mp,z,torch.zeros_like(q),k)
                    assert torch.equal(zero_ids,torch.arange(10,device='cuda')[None].expand(len(q),-1))
                for batch in ([16] if smoke else batches(ds)):
                    for direction,tcs in [('forward',grid),('reverse',grid[::-1])]:
                        for tc in tcs:
                            dump(dest/'PROGRESS.json',dict(status='query',batch=batch,top_c=tc,direction=direction,pid=os.getpid()))
                            ts=timing(lambda:call(idx,mp,z,q[:batch],tc));ids=call(idx,mp,z,q[:batch],tc).cpu().numpy();check_ids(ids,len(x))
                            raw.append(dict(batch=batch,top_c=tc,direction=direction,recall=recall(ids,gt[:batch]),trials_s=ts));dump(dest/'POINTS.json',raw)
            else:
                ids=call(idx,mp,z,q[:1000],64).cpu().numpy();check_ids(ids,len(x));meta['validity_recall']=recall(ids,gt[:1000])
        finally:torch.cuda.synchronize();idx.close()
        del idx,mp,z;clean();dump(dest/'BUILDS.json',builds)
    points=[]
    for batch in sorted({r['batch'] for r in raw}):
        for tc in grid:
            rr=[r for r in raw if r['batch']==batch and r['top_c']==tc];sec=float(np.mean([t for r in rr for t in r['trials_s']]))
            points.append(dict(dataset=ds,method=method,batch=batch,top_c=tc,recall=float(np.mean([r['recall'] for r in rr])),seconds=sec,qps=batch/sec))
    if smoke:
        assert min(p['recall'] for p in points)>.9,points
    dump(dest/'RESULT.json',dict(status='complete',dataset=ds,method=method,builds=builds,points=points,raw=raw,source='local cuVS archive; VERSION26.06.00 with preserved local modifications',mode='LUT16'))
    csv_write(dest/'POINTS.csv',points)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('kind');p.add_argument('--smoke',action='store_true');a=p.parse_args();main(a.dataset,a.kind,a.smoke)
