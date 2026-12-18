import gc
import torch
from .common import *
from .engine import Context,inventory

@torch.no_grad()
def dataset(ds):
    ctx=Context(ds,'width_sensitivity');dims,bits,active=FROZEN[ds];cfg=config(dims,bits,active,'frozen')
    rep=ctx.materialize(cfg);inv=inventory(ctx,cfg);fp16_base=ctx.x.half();rows=[]
    original_hash=rep['pstar_sha256'];bt_hash=ah(rep['bt'].cpu().numpy())
    for experiment in ['PCA','STPQ']:
        for h in WIDTHS[ds]:
            name=f'{experiment}_h{h}';dest=ctx.dest/name;dest.mkdir(exist_ok=True)
            if (dest/'RESULT.json').exists():rows.append(read(dest/'RESULT.json'));continue
            print(ds,name,flush=True);head,qh,bh,cols=ctx.width_head(rep,h,experiment=='PCA')
            scores,ids=ctx.select_candidates(head,qh,bh)
            out,sv=ctx.final_scores(rep if experiment=='STPQ' else None,ids,bh,fp16_base if experiment=='PCA' else None)
            rec=ctx.recall_metrics(ids,out,sv,dest/'PER_QUERY.csv');energy=ctx.spectrum(cols,h,experiment=='PCA')
            cuts=[];offset=0;stage1_bytes=0
            for width,b in zip(dims,bits):
                take=max(0,min(width,h-offset));stage1_bytes+=(take*b+7)//8
                if offset<h<offset+width and b!=16:cuts.append([offset,offset+width])
                offset+=width
            result=dict(dataset=ds,experiment=experiment,stage1_dim=h,**energy,**rec,
                stage1_neighbor_IP_RMSE=ctx.head_error(head,qh,bh),nominal_PCA_E1=energy['E1'],nominal_PCA_E2=energy['E2'],
                cuts_rotated_segment=bool(cuts) if experiment=='STPQ' else False,rotated_boundaries_crossed=cuts if experiment=='STPQ' else [],
                memory_read_proxy=2*h if experiment=='PCA' else stage1_bytes,
                memory_read_proxy_unit='logical candidate-code bytes/vector, excluding scales and bias; not DRAM measurement',
                resident_MiB=None if experiment=='PCA' else inv['resident_MiB'],stored_pstar_sha256=original_hash,beta_total_sha256=bt_hash,
                beta_head_sha256=ah(bh.cpu().numpy()),stage1_operand_sha256=ah(head[:64].cpu().numpy()),execution_status='PASS')
            if experiment=='STPQ':
                altered=dict(rep,head=head,qh=qh,bh=bh,bd=(rep['bt'].float()-bh.float()).half())
                metric_cfg=dict(cfg,config_id=name);metrics=ctx.metrics(metric_cfg,altered)
                result.update(neighbor_IP_RMSE=metrics['neighbor_rmse'],neighbor_IP_RMSE_vs_cuvs=metrics['neighbor_rmse']/float(ctx.native['neighbor_rmse_mean']))
                direct,dscores=ctx.final_scores(rep,ids,bh,mode='direct_total')
                result['direct_total_recall']=float((direct[:,:,None]==ctx.gt[:,None,:]).any(2).mean())
                if h==cfg['stage1_dim']:
                    key='_'.join(f'D{d}B{b}' for d,b in zip(dims,bits))+f'_S{active}'
                    old=read(PRIOR/'offline'/ds/'configs'/key/'RESULT.json')
                    assert abs(rec['final_recall']-old['final_recall10'])*100<=.01+1e-12
                    result['history_recall_difference_pp']=100*(rec['final_recall']-old['final_recall10'])
                    result['deployed_compensation_reference']='GIST direct_total with FP32 head correction; LAION/Cohere delta; matching offline estimator, not new kernel measurement'
                del altered
            dump(dest/'RESULT.json',result);rows.append(result);print('complete',ds,name,rec['final_recall'],flush=True)
            del head,qh,bh,cols,scores,ids,out,sv;gc.collect();torch.cuda.empty_cache()
    assert ah(rep['bt'].cpu().numpy())==bt_hash
    csvwrite(ctx.dest/'RESULTS.csv',rows);ctx.complete()

def main():
    configure()
    for ds in DS:
        if (OUT/'width_sensitivity'/ds/'COMPLETE.json').exists():continue
        dataset(ds);gc.collect();torch.cuda.empty_cache()
    dump(OUT/'width_sensitivity/COMPLETE.json',dict(status='PASS',PCA_points=18,STPQ_points=18,ended=time.time()))
if __name__=='__main__':main()
