"""Small exact-formula and native-adapter gates, not formal benchmarks."""
import numpy as np
import torch
from .trainer import fit,Config,safe_eta
from .native import fit_emeans
from .bench_partition import evaluate
from .bench_solvers import OUT,dump

@torch.no_grad()
def main():
    torch.set_num_threads(4);torch.manual_seed(100);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    x=torch.nn.functional.normalize(torch.randn(2048,128,device='cuda'),dim=1);x[-2:]=0
    q=torch.nn.functional.normalize(torch.randn(32,128,device='cuda'),dim=1)
    gt=(q@x.T).topk(10,dim=1).indices;rows=[]
    for method,frac,refine,solver in [('ordinary',1,0,'cg3'),('spherical',1,0,'cg3'),('full_scann',1,0,'cg3'),('two_stage',.25,0,'cg3'),('two_stage',.5,3,'cg3'),('two_stage',1,3,'cg5')]:
        z=fit(x,Config(k=16,method=method,frac=frac,warm=2,refine=refine,solver=solver,max_iters=3))
        c,l=z['centers'],z['labels'];sq=x.square().sum(1,keepdim=True);dots=x@c.T
        loss=sq+c.square().sum(1)[None]-2*dots
        if method=='spherical':loss=-dots
        elif method not in ('ordinary','spherical'):loss+=(safe_eta(x,.1)-1)*(sq-dots).square()/sq.clamp_min(1e-8)
        assert torch.isfinite(c).all() and l.min()>=0
        excess=loss.gather(1,l[:,None]).squeeze(1)-loss.min(1).values
        assert float(excess.max())<2e-6
        points,_,_=evaluate(x,q,gt,c,l,[32],(2,4,16))
        assert points[-1]['candidate_coverage_at10']==1
        rows.append(dict(method=method,frac=frac,refine=refine,solver=solver,max_assignment_excess=float(excess.max()),all_cluster_recall=points[-1]['recall_at10'],zero_vector_labels=l[-2:].tolist()))
    z=fit_emeans(x,k=16,epochs=2);c,l=z['centers'],z['labels']
    dist=torch.cdist(x,c).square();assert float((dist.gather(1,l[:,None]).squeeze(1)-dist.min(1).values).max())<1e-5
    # CPU numpy interchange for cuVS smoke; contains zeros as in GIST.
    np.save('/tmp/partition_opt_native_smoke.npy',x.cpu().numpy())
    dump(OUT/'e2e/correctness/TORCH.json',dict(passed=True,rows=rows,emeans_final_assign=True))
    print('PASS',rows,flush=True)

if __name__=='__main__':main()
