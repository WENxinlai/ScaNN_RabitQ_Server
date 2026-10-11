"""Boundary and stream correctness for scan variants, without performance timing."""
import json
from pathlib import Path
import torch
import integration_copy as ref
from baseline.query_kernels import prefetch, prefetch128
from baseline.query_kernels.context import QueryIndexContext
import argparse


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--focus',action='store_true',help='Small boundary subset for racecheck/synccheck')
    cfg=parser.parse_args()
    torch.manual_seed(100)
    prefetch.extension();prefetch128.extension()
    rows=[]
    for dim in [512,128]:
        backend=prefetch if dim==512 else prefetch128
        launch,VARIANTS=backend.launch,backend.VARIANTS
        for nq in ([33,137] if cfg.focus else [1,15,16,17,31,32,33,63,64,65,137]):
            sizes=torch.tensor([0,1,9,15,16,17,31,32,33,67,111,512,513],device='cuda',dtype=torch.int32)
            offsets=torch.cat([torch.zeros(1,device='cuda',dtype=torch.int32),sizes.cumsum(0).int()])
            n=int(offsets[-1]);nc=len(sizes)
            codes=torch.randint(0,256,(n,dim),device='cuda',dtype=torch.uint8)
            queries=(torch.randn(nq,dim,device='cuda')*.03).half()
            scales=(torch.rand(n,device='cuda')*.02).half();norms=torch.rand(n,device='cuda').half()
            bias=(queries.sum(1)*127.5).half()
            original=torch.randperm(n,device='cuda').int()
            # Every query selects all clusters, including empty and undersized ones.
            qids=torch.arange(nq,device='cuda',dtype=torch.int32).repeat(nc)
            ranks=torch.arange(nc,device='cuda',dtype=torch.int32).repeat_interleave(nq)
            ptrs=torch.arange(nc+1,device='cuda',dtype=torch.int32)*nq
            clusters=torch.arange(nc,device='cuda',dtype=torch.int32)
            coarse=torch.randn(nq*nc,device='cuda')*.1
            args=(codes,offsets,queries,qids,ranks,ptrs,clusters,scales,norms,bias,coarse,original,nc,nq,10)
            expected=ref.module.launch_fused(*args)
            for variant in VARIANTS:
                actual=launch(variant,*args)
                torch.cuda.synchronize()
                result=dict(dim=dim,queries=nq,variant=variant,scores_equal=torch.equal(expected[0],actual[0]),ids_equal=torch.equal(expected[1],actual[1]))
                assert result['scores_equal'] and result['ids_equal'],result
                rows.append(result)
            if nq==137:
                for variant in VARIANTS:
                    prof=launch(variant,*args,profile=True);torch.cuda.synchronize()
                    assert all(torch.equal(a,b) for a,b in zip(expected,prof[:2]))
                    assert prof[2].shape[1]==4 and (prof[2]>=0).all()
                    rows.append(dict(dim=dim,variant=variant,profile_outputs_equal=True))
                assignments=torch.repeat_interleave(torch.arange(nc,device='cuda'),sizes.long())
                ids64=original.long()
                context=QueryIndexContext(assignments,ids64,nc)
                context.validate(assignments,ids64,nc)
                assert torch.equal(context.offsets,offsets) and torch.equal(context.ids_i32,original)
                topc=torch.arange(nc,device='cuda',dtype=torch.int32).repeat(nq,1)
                coarse2=coarse.reshape(nc,nq).T.contiguous()
                rawargs=(queries,codes,topc,coarse2,scales,norms,bias,ids64,assignments)
                before=ref.optimized_search(*rawargs,num_clusters=nc,k=10)
                after=ref.optimized_search(*rawargs,num_clusters=nc,k=10,query_context=context)
                assert all(torch.equal(a,b) for a,b in zip(before,after))
                assignments.add_(0)
                try: context.validate(assignments,ids64,nc)
                except ValueError: pass
                else: raise AssertionError('Mutation was not rejected')
                rows.append(dict(dim=dim,context_equal=True,mutation_rejected=True))
            # Exact ties; preserve original within-cluster traversal tie handling.
            if nq==137:
                codes.fill_(128);queries.zero_();coarse.zero_();bias.zero_()
                expected=ref.module.launch_fused(*args)
                for variant in VARIANTS:
                    actual=launch(variant,*args);torch.cuda.synchronize()
                    assert all(torch.equal(a,b) for a,b in zip(expected,actual))
                    rows.append(dict(dim=dim,queries=nq,variant=variant,ties_equal=True))
                # Interleaved equal scores test stable shifting of existing ties.
                queries.fill_(1); scales.fill_(1); norms.fill_(1); bias.zero_()
                levels=(torch.arange(n,device='cuda')*7 % 11).to(torch.uint8)
                codes.copy_(levels[:,None].expand(n,dim));coarse.zero_()
                expected=ref.module.launch_fused(*args)
                for variant in VARIANTS:
                    actual=launch(variant,*args);torch.cuda.synchronize()
                    assert all(torch.equal(a,b) for a,b in zip(expected,actual))
                    rows.append(dict(dim=dim,variant=variant,mixed_ties_equal=True))
                # Current-stream correctness with input production on that stream.
                stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    torch.cuda._sleep(10000)
                    stream_q=queries.clone();stream_args=list(args);stream_args[2]=stream_q
                    for variant in VARIANTS:
                        actual=launch(variant,*stream_args)
                        stream.synchronize()
                        assert all(torch.equal(a,b) for a,b in zip(expected,actual))
                        rows.append(dict(dim=dim,variant=variant,nondefault_stream_equal=True))
    path=cfg.output;path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(status='passed',cases=rows,count=len(rows)),indent=2)+'\n')
    print('PASS',len(rows),'boundary/tie/stream cases',flush=True)


if __name__=='__main__':main()
