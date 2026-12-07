"""Correctness only: capacity, tie/padding, debug/production and high-D scans."""
import argparse,json
from pathlib import Path
import torch
from baseline.stpq import cuda_v2,decoupled
from baseline.query_kernels.routing import prepare

@torch.no_grad()
def main(output):
    torch.manual_seed(100);torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    ext=cuda_v2.extension();checks=[]
    for d,dh in [(512,256),(768,192),(960,160),(1536,256)]:
        for tc in [32,64,128,256,512,1024]:
            for lk,r in [(16,64),(32,128)]:
                n=tc*lk;b=3;dt=d-dh
                original=torch.randperm(n,device='cuda').int()
                tail=torch.randint(-127,128,(n,dt),device='cuda',dtype=torch.int8)
                scales=(torch.rand(n,dt//32,device='cuda')*.002).half()
                q=torch.randn(b,d,device='cuda').half()
                ids=torch.arange(n,device='cuda',dtype=torch.int32).expand(b,-1).clone()
                scores=(torch.randint(-20,21,(b,n),device='cuda').float()/8)
                # Stable tie order by original ID within each local sorted list.
                keys=ext.merge_keys(scores,ids,original).reshape(b,tc,lk)
                order=keys.argsort(dim=2,descending=True)
                ids=ids.reshape(b,tc,lk).gather(2,order)
                scores=scores.reshape(b,tc,lk).gather(2,order)
                # Query 0 full; query 1 padded lists; query 2 fewer than R valid.
                ids[1,:,-3:]=-1;scores[1,:,-3:]=-float('inf')
                ids[2,1:,:]=-1;scores[2,1:,:]=-float('inf')
                ids=ids.reshape(b,-1).contiguous();scores=scores.reshape(b,-1).contiguous()
                hs,ci=decoupled.merge(scores,ids,original,r)
                ri,rs=decoupled.extension().stage2(tail,scales,q,ci,hs,original,dh)
                for debug in [False,True]:
                    oi,os,di,ds=ext.fused(scores,ids,tail,scales,q,original,dh,lk,r,debug)
                    assert torch.equal(oi,ri) and torch.equal(os.view(torch.int32),rs.view(torch.int32)),(d,tc,lk,debug)
                    if debug:
                        assert torch.equal(di,ci) and torch.equal(ds.view(torch.int32),hs.view(torch.int32)),(d,tc,'merge')
                checks.append(dict(d=d,dh=dh,top_c=tc,local_k=lk,r=r,bitwise=True))
        del tail,scales,q,ids,scores
    # Real stage1 routing and 64D tiled full FP16, independent dense reference.
    scans=[]
    for d,dh in [(768,192),(1536,256)]:
        n=512;b=35;nc=16;tc=16
        x=(torch.randn(n,d,device='cuda')*.1).half();q=(torch.randn(b,d,device='cuda')*.1).half()
        offsets=torch.arange(0,n+1,n//nc,device='cuda',dtype=torch.int32)
        clusters=torch.arange(nc,device='cuda',dtype=torch.int32).expand(b,-1).contiguous()
        coarse=torch.zeros(b,nc,device='cuda')
        qi,ra,ptr,_,cs=prepare(clusters,coarse,nc)
        orig=torch.arange(n,device='cuda',dtype=torch.int32)
        for head in [False,True]:
            width=dh if head else d
            xx=x[:,:width].contiguous();qq=q[:,:width].contiguous()
            ss,ii=ext.stage1(xx,qq,offsets,qi,ra,ptr,cs,tc,32) if head else ext.full_tiled(xx,qq,offsets,qi,ra,ptr,tc)
            vs,vi=decoupled.merge(ss,ii,orig,10)
            dense=qq.float()@xx.float().T;ref,refi=dense.topk(10,dim=1)
            assert torch.equal(vi.long(),refi),(d,head)
            err=float((vs-ref).abs().max());assert err<1e-5,(d,head,err)
            scans.append(dict(d=d,head=width,kind='stage1' if head else 'full_fp16',ids_equal=True,max_score_error=err))
    # Explicit maximum-capacity guard.
    try:ext.fused(torch.zeros(1,1025*16,device='cuda'),torch.zeros(1,1025*16,device='cuda',dtype=torch.int32),torch.zeros(1,32,device='cuda',dtype=torch.int8),torch.ones(1,1,device='cuda',dtype=torch.float16),torch.zeros(1,64,device='cuda',dtype=torch.float16),torch.zeros(1,device='cuda',dtype=torch.int32),32,16,64,False)
    except RuntimeError as e:assert 'candidate limits' in str(e)
    else:raise AssertionError('1025 guard missing')
    torch.cuda.synchronize()
    p=Path(output);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(dict(status='passed',gpu=torch.cuda.get_device_name(),checks=checks,high_dimension_scans=scans,max_tc_guard=True),indent=2)+'\n')
    print('PASS',len(checks),'capacity cases,',len(scans),'scan cases',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();main(a.output)
