import argparse
import gc
import json
import numpy as np
import torch
from .common import *
from .context import Context,gpu,verify_segments
from .scanner import Scanner,merge
from baseline.stpq.equal_bit_p06.codec import decode

def beta_head(cr,head,cp,labels):
    """cr is FP64 c·r; compensate the actual decoded FP16 Stage 1 head."""
    result=np.empty(len(head),np.float16)
    for st in range(0,len(head),8192):
        end=min(st+8192,len(head))
        dot=(cp[labels[st:end]].double()*head[st:end].double()).sum(1).cpu().numpy()
        result[st:end]=(cr[st:end]-dot).astype(np.float16)
    assert np.isfinite(result).all()
    return torch.from_numpy(result).to(head.device)

def prepare_head(ctx,cfg,parts,reps):
    h=256 if ctx.ds=='LAION' else cfg['dims'][0]
    active=[j for j,p in enumerate(parts) if p['lo']<h]
    assert parts[active[-1]]['hi']==h
    head=torch.empty((len(ctx.mapping),h),device='cuda',dtype=torch.float16)
    for j in active:
        part=parts[j]
        for st in range(0,len(head),16384):head[st:st+16384,part['lo']:part['hi']]=decode(reps[j],slice(st,st+16384)).half()
    cols=torch.cat([parts[j]['columns'] for j in active],1)
    # Keep the same segment-wise FP32 query projections as P0.6, then FP16 operands.
    query=torch.cat([ctx.q@parts[j]['columns'] for j in active],1).half()
    cp=ctx.c.double()@cols.double();beta=beta_head(ctx.cr,head,cp,ctx.lenc)
    meta=dict(stage1_dim=h,head_sha256=array_sha(head.cpu().numpy()),query_projection_sha256=array_sha(query.cpu().numpy()),
        columns_sha256=array_sha(cols.cpu().numpy()),beta_head_sha256=array_sha(beta.cpu().numpy()),
        beta_head_bytes=beta.numel()*2,beta_head_maxabs=float(beta.abs().max()),
        stage1_operand_dtype='FP16',stage1_accumulation_dtype='FP32',head_rounding_in_beta=True)
    return head,query,beta,meta

@torch.no_grad()
def run(ds):
    configure();protocol=load_protocol();configs=select(ds,protocol['selection_policy'])
    ctx=Context(ds);assert ctx.dest==OUT/ds
    assert json.loads((ctx.dest/'INPUTS.json').read_text())==json.loads((prior.OUT/ds/'INPUTS.json').read_text())
    scanner=Scanner(ctx);route_sha=array_sha(scanner.clusters)
    ref_path=prior.OUT/ds/'FP16_BASELINE.json';ref=json.loads(ref_path.read_text())
    assert ref['top_c']==scanner.tc and ref['route_sha256']==route_sha
    baseline=ref['recall'];denominator=len(ctx.q)*10;baseline_hits=round(baseline*denominator)
    assert abs(baseline_hits/denominator-baseline)<1e-12
    dump(ctx.dest/'FP16_REFERENCE.json',dict(**ref,source=str(ref_path),source_sha256=file_sha(ref_path),
        reused_without_rescan=True,inputs_identical=True,full_fp16_gt_hits=baseline_hits))
    grid=budgets(ds,protocol['adapt_local_k']);maximum_k=max(k for r,k in grid)
    cache={};rows=[];quant=[]
    for cfg in configs:
        ctx.progress('selected_configuration',config_id=cfg['config_id'])
        # Restore only selected representations; never invoke the 159-point grid runner.
        parts,reps,beta32=ctx.materialize(cfg);verify_segments(ctx,parts)
        pstar=torch.cat([p['columns'] for p in parts],1)
        assert array_sha(pstar.cpu().numpy())==cfg['pstar_sha256'];del pstar,beta32
        metric_cfg=prior.variant(ds,cfg,'p06b_beta16',beta_bits=16)
        quality=ctx.evaluate(metric_cfg);assert quality['orthogonality_max_error']<1e-5
        beta_total=gpu(ctx.beta(parts,16));assert array_sha(beta_total.cpu().numpy())==quality['beta_sha256']
        head,query,bh,meta=prepare_head(ctx,cfg,parts,reps)
        inv,storage=inventory(ds,cfg)
        assert meta['beta_head_bytes']+beta_total.numel()*beta_total.element_size()==4*len(ctx.mapping)
        assert sum(p['code_bytes']+p['scale_bytes'] for p in parts)==sum(r['bytes'] for r in inv if r['name'].startswith('segment_'))
        folder=ctx.dest/'selected'/cfg['config_id'];write_csv(folder/'INVENTORY.csv',inv)
        dump(folder/'REPRESENTATION.json',dict(**meta,**storage,beta_total_sha256=quality['beta_sha256'],
            parent_result_sha256=file_sha(prior.OUT/ds/'configs'/cfg['config_id']/'RESULT.json'),
            parent_codes_scales_projections_verified=True,full_decoded_head_is_offline_workspace=True,
            both_beta_arrays_stored_in_all_ablation_modes=True))
        quant.append(dict(dataset=ds,config_id=cfg['config_id'],**storage,neighbor_rmse=quality['neighbor_rmse'],
            random_rmse=quality['random_rmse'],neighbor_rmse_ratio_vs_rabitq=quality['neighbor_rmse_ratio_vs_rabitq']))
        for enabled in (False,True):
            key=(meta['head_sha256'],meta['query_projection_sha256'],meta['beta_head_sha256'] if enabled else 'off',maximum_k)
            if key not in cache:cache[key]=scanner.local_scan(head,query,bh if enabled else None,maximum_k)
            scores,ids=cache[key]
            for r,k in grid:
                _,ci=merge(scores,ids,k,r)
                old_check=prior.OUT/ds/'recall'/f'{cfg["config_id"]}.json'
                replay_checked=False
                if not enabled and (r,k)==RETRIEVAL[ds][1:] and meta['stage1_dim']==cfg['dims'][0] and old_check.exists():
                    old=json.loads(old_check.read_text());assert array_sha(ci)==old['candidates_sha256']
                    replay_checked=True
                result=scanner.rerank(parts,reps,beta_total,ci)
                loss=(baseline_hits-result['final_gt_hits'])*100/denominator
                stage1_loss=(baseline_hits-result['stage1_gt_hits'])*100/denominator
                stage2_loss=(result['stage1_gt_hits']-result['final_gt_hits'])*100/denominator
                assert abs(loss-stage1_loss-stage2_loss)<1e-12
                row=dict(dataset=ds,config_id=cfg['config_id'],dims=cfg['dims'],bits=cfg['bits'],
                    top_c=scanner.tc,R=r,local_k=k,beta_head_enabled=enabled,beta_head_bits=16,beta_total_bits=16,
                    stage1_dim=meta['stage1_dim'],n_queries=len(ctx.q),**storage,
                    neighbor_rmse=quality['neighbor_rmse'],neighbor_rmse_ratio_vs_rabitq=quality['neighbor_rmse_ratio_vs_rabitq'],
                    fp16_baseline_recall10=baseline,full_fp16_gt_hits=baseline_hits,**result,
                    delta_recall_pp=loss,stage1_loss_pp=stage1_loss,
                    passing=storage['mem_ratio_vs_rabitq']<=1 and quality['neighbor_rmse_ratio_vs_rabitq']<1 and loss<=.20,
                    route_sha256=route_sha,stage2_beta_head_used=False,stage2_full_FP32_rescore=True,
                    historical_stage1_candidates_verified=replay_checked)
                row['stage2_net_loss_pp']=stage2_loss
                name=f'beta{int(enabled)}_R{r}_K{k}'
                dump(folder/f'{name}.json',row);rows.append(row);write_csv(ctx.dest/'RECALL_RESULTS.csv',rows)
                ctx.progress('recall_point',config_id=cfg['config_id'],beta_head=enabled,R=r,local_k=k,
                    final_recall10=row['final_recall10'],delta_recall_pp=loss,passing=row['passing'],completed=len(rows))
        del head,query,bh,parts,reps,beta_total;gc.collect();torch.cuda.empty_cache()
    write_csv(ctx.dest/'QUANTIZATION.csv',quant)
    assert len(rows)==len(configs)*2*len(grid)
    dump(ctx.dest/'COMPLETE.json',dict(status='pass',selected_configurations=len(configs),recall_points=len(rows),
        unique_stage1_scans=len(cache),source_hashes=sources(),route_sha256=route_sha,
        input_manifest_sha256=file_sha(ctx.dest/'INPUTS.json'),historical_results_not_modified=True))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('dataset',choices=DATASETS);run(parser.parse_args().dataset)
