import gc
import importlib.util
import json
import torch
from .common import *
from baseline.stpq.equal_bit_p06b.worker import prepare_head
from baseline.stpq.equal_bit_p06b.context import verify_segments

@torch.no_grad()
def build(ds):
    spec=importlib.util.spec_from_file_location('baseline.stpq.equal_bit_p06._p1b_isolated_worker',p06.HERE/'worker.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.OUT=OUT/'restored'
    ctx=module.Context(ds)
    assert json.loads((ctx.dest/'INPUTS.json').read_text())==json.loads((p06b.OUT/ds/'INPUTS.json').read_text())
    h,m,f,tc,r,lk=CONFIG[ds]
    cfg=next(c for c in p06b.select(ds) if c['dims']==[h,m,f])
    parts,reps,beta32=ctx.materialize(cfg);verify_segments(ctx,parts);del beta32
    head,query,bh,meta=prepare_head(ctx,cfg,parts,reps);del query
    reference=json.loads((p06b.OUT/ds/'selected'/cfg['config_id']/'REPRESENTATION.json').read_text())
    for k in ('head_sha256','columns_sha256','beta_head_sha256'):assert meta[k]==reference[k],k
    bt=torch.from_numpy(ctx.beta(parts,16)).cuda();assert array_sha(bt.cpu().numpy())==reference['beta_total_sha256']
    p=torch.cat([part['columns'] for part in parts],1).contiguous();assert array_sha(p.cpu().numpy())==cfg['pstar_sha256']
    order=torch.argsort(ctx.lenc,stable=True);counts=torch.bincount(ctx.lenc,minlength=2000)
    index=dict(code0=reps[0]['code'][order].contiguous(),mid=reps[1]['code'][order].contiguous(),far=reps[2]['code'][order].contiguous(),
        scale0=reps[0]['scale'][order].contiguous(),
        scale_mid=reps[1]['scale'][order].contiguous(),scale_far=reps[2]['scale'][order].contiguous(),
        beta_head=bh[order].contiguous(),beta_aux=(bt.float()-bh.float()).half()[order].contiguous(),
        centers=ctx.c,center_norms=ctx.c.square().sum(1),p=p,dh=256,
        offsets=torch.cat((torch.zeros(1,device='cuda',dtype=torch.long),counts.cumsum(0))).int(),
        originals=order.int(),mapping=ctx.mapping,zeros=ctx.zeros)
    inventory=tensor_inventory(index);total=sum(inventory.values());assert total==cfg['resident_bytes']==reference['resident_bytes']
    assert total/2**20<=archived(ds,'rabitq_individual')['resident_mib']
    dump(OUT/ds/'INDEX_AUDIT.json',dict(tensor_bytes=inventory,resident_bytes=total,resident_mib=total/2**20,
        native_resident_mib=archived(ds,'rabitq_individual')['resident_mib'],config_id=cfg['config_id'],pstar_sha256=cfg['pstar_sha256'],
        beta_delta_sha256=array_sha(index['beta_aux'].cpu().numpy()),beta_head_sha256=meta['beta_head_sha256'],
        actual_GPU_storage_deduplicated=True,partition_and_code_hashes_verified=True))
    reference['offline_recall']=json.loads((p06b.OUT/ds/'selected'/cfg['config_id']/f'beta1_R{r}_K{lk}.json').read_text())
    reference['total_beta_sorted_cpu']=bt[order].cpu();reference['delta_sorted_cpu']=index['beta_aux'].cpu()
    q=ctx.q;gt=ctx.gt
    del ctx,parts,reps,head,bh,bt,order;gc.collect();torch.cuda.empty_cache()
    return index,q,gt,reference
