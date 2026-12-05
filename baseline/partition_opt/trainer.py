"""Isolated A1/A3/A4 partition trainer; see E2E_PROTOCOL.md.

All variants finish by assigning every base row to final centers. No query data
is used for training. Root production functions are imported, never modified.
"""
from dataclasses import dataclass, asdict
import time
import torch
from baseline.index_build_kernels.optimized import Builder
from baseline.partition_ablation.controlled import MeanBuilder
from .solvers import solve


def safe_eta(x, threshold):
    from scann_indexing import compute_eta
    eta=compute_eta(x,threshold)
    # The zero direction contributes p=0; its assignment loss is ||c||^2.
    return torch.where(torch.isfinite(eta),eta,torch.full_like(eta,threshold**2*(x.shape[1]-1)/(1-threshold**2)))


class SphericalBuilder(MeanBuilder):
    def assign(self, centers):
        labels=torch.empty(len(self.x),device=self.x.device,dtype=torch.long)
        values=torch.empty(len(self.x),device=self.x.device)
        for s in range(0,len(self.x),self.batch_size):
            v,i=(self.x[s:s+self.batch_size]@centers.T).max(1)
            labels[s:s+self.batch_size]=i;values[s:s+self.batch_size]=-v
        return labels,values


@dataclass(frozen=True)
class Config:
    k: int = 2000
    seed: int = 100
    frac: float = 1.
    warm: int = 15
    refine: int = 5
    solver: str = 'cg3'
    threshold: float = .1
    relative_tol: float = 1e-3
    changed_fraction_tol: float = .005
    method: str = 'two_stage'
    max_iters: int = 100
    reference_tol: float = 1e-5


def sync(x):
    if x.is_cuda: torch.cuda.synchronize(x.device)


@torch.no_grad()
def fit(x, config=Config(), initial_ids=None):
    if x.dtype != torch.float32 or not x.is_cuda or not x.is_contiguous():
        raise ValueError('Requires contiguous normalized CUDA FP32 base data')
    cfg=config
    if cfg.method not in ('two_stage','ordinary','spherical','full_scann'):
        raise ValueError(cfg.method)
    if not 0<cfg.frac<=1 or min(cfg.k,cfg.max_iters)<=0 or min(cfg.warm,cfg.refine)<0:
        raise ValueError('Invalid configuration')
    ntrain=int(len(x)*cfg.frac)
    if ntrain<cfg.k: raise ValueError('Training sample must contain at least K rows')
    # Compile first, no data-dependent preparation hidden outside the timer.
    from baseline.index_build_kernels.optimized import load_extension
    from scann_indexing import compute_eta
    load_extension(); sync(x); torch.cuda.reset_peak_memory_stats(x.device)
    resident=torch.cuda.memory_allocated(x.device)
    start=time.perf_counter()
    g=torch.Generator(device='cpu');g.manual_seed(cfg.seed)
    permutation=torch.randperm(len(x),generator=g)
    train_ids=permutation[:ntrain].to(x.device)
    train=x if ntrain==len(x) else x[train_ids]
    # Initial centers are a common base-only prefix for every fraction.
    eligible=permutation[(x.norm(dim=1)>0).cpu()[permutation]]
    init=eligible[:cfg.k].to(x.device) if initial_ids is None else initial_ids.to(x.device)
    if len(init)!=cfg.k: raise ValueError('Expected K initial IDs')
    centers=x[init].clone()
    mean=avq=None
    if cfg.method in ('ordinary','spherical') or (cfg.method=='two_stage' and cfg.warm):
        cls=MeanBuilder if cfg.method=='ordinary' else SphericalBuilder
        mean=cls(train,torch.ones(len(train),1,device=x.device),batch_size=4096,
                         cluster_tile=cfg.k,update_mode='spherical',solve_batch=64)
    if cfg.method=='two_stage' and cfg.refine:
        avq=Builder(train,safe_eta(train,cfg.threshold),batch_size=4096,
                    cluster_tile=cfg.k,update_mode='batched',solve_batch=64)
    if cfg.method=='full_scann':
        from baseline.index_build_kernels.cached import CachedBuilder
        avq=CachedBuilder(train,safe_eta(train,cfg.threshold),batch_size=4096,
                          cluster_tile=cfg.k,update_mode='cached',solve_batch=64,refresh_interval=20)
    records=[];events=[];previous_labels=None

    def iteration(builder,stage,it):
        nonlocal centers,previous_labels
        t0,t1,t2=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
        t0.record();labels,_=builder.assign(centers);t1.record()
        old=centers.clone()
        if stage=='refine': centers=solve(cfg.solver,train,labels,centers,cfg.threshold)
        else: centers=builder.update(labels,centers)
        t2.record();events.append((t0,t1,t2))
        shift=(centers-old).norm();relative=shift/old.norm().clamp_min(1e-20)
        changed=None if previous_labels is None else float((labels!=previous_labels).float().mean())
        previous_labels=labels
        records.append(dict(stage=stage,iteration=it,shift=float(shift),relative_shift=float(relative),changed_fraction=changed))
        return records[-1]

    if cfg.method in ('ordinary','spherical'):
        mean.update_mode=cfg.method
        for it in range(cfg.max_iters):
            row=iteration(mean,cfg.method,it+1)
            if row['shift']<cfg.reference_tol: break
    elif cfg.method=='full_scann':
        for it in range(cfg.max_iters):
            row=iteration(avq,'full_scann',it+1)
            if row['shift']<cfg.reference_tol: break
    else:
        for it in range(cfg.warm):
            row=iteration(mean,'warm',it+1)
            if row['relative_shift']<cfg.relative_tol or (row['changed_fraction'] is not None and row['changed_fraction']<cfg.changed_fraction_tol): break
        previous_labels=None  # first refine step has no anisotropic predecessor
        for it in range(cfg.refine):
            row=iteration(avq,'refine',it+1)
            if row['relative_shift']<cfg.relative_tol or (row['changed_fraction'] is not None and row['changed_fraction']<cfg.changed_fraction_tol): break
    # Release training/cache state before final full assignment; all allocations
    # above remain in the build peak. No reuse of stale training labels.
    del avq,mean,previous_labels
    sync(x);train_time=time.perf_counter()-start
    final_start=time.perf_counter()
    e0,e1=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    e0.record()
    eta=torch.ones(len(x),1,device=x.device) if cfg.method in ('ordinary','spherical') else safe_eta(x,cfg.threshold)
    final_cls=SphericalBuilder if cfg.method=='spherical' else Builder
    final=final_cls(x,eta,batch_size=4096,cluster_tile=cfg.k,update_mode='batched')
    labels,losses=final.assign(centers);e1.record()
    sync(x);final_time=time.perf_counter()-final_start
    organize_start=time.perf_counter()
    order=torch.argsort(labels);counts=torch.bincount(labels,minlength=cfg.k)
    offsets=torch.cat((counts.new_zeros(1),counts.cumsum(0)))
    sync(x);elapsed=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated(x.device)
    times=dict(train_assign_time=sum(a.elapsed_time(b) for a,b,c in events)/1000,
               train_update_time=sum(b.elapsed_time(c) for a,b,c in events)/1000,
               final_assign_time=final_time,final_assign_kernel_time=e0.elapsed_time(e1)/1000,
               train_time=train_time,organize_time=time.perf_counter()-organize_start,total_partition_time=elapsed)
    return dict(centers=centers,labels=labels,order=order,offsets=offsets,losses=losses,
                metadata=dict(config=asdict(cfg),history=records,times=times,peak_active_bytes=peak,
                              n_train=ntrain,initial_ids=init.cpu().tolist(),final_reassignment=True,
                              input_resident_bytes=resident,incremental_peak_bytes=peak-resident,
                              reserved_peak_bytes=torch.cuda.max_memory_reserved(),
                              zero_vector_count=int((x.square().sum(1)==0).sum())))
