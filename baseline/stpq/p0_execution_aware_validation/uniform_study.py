import gc
import torch
from .common import *
from .engine import Context,inventory,gpu

@torch.no_grad()
def main():
    configure();ctx=Context('LAION','uniform_study');rows=[]
    for cfg in ctx.protocol['uniform']:
        dest=ctx.dest/cfg['config_id'];dest.mkdir(exist_ok=True)
        if (dest/'RESULT.json').exists():rows.append(read(dest/'RESULT.json'));continue
        print('uniform',cfg['config_id'],flush=True);rep=ctx.materialize(cfg)
        inv=inventory(ctx,cfg);assert inv['average_bits_per_dim']<=8 and inv['resident_ratio_vs_cuvs']<=1 and cfg['stage1_dim']==256
        payload=sum(part['code'].numel()+part['scale'].numel()*4 for part in rep['reps'])
        assert payload==len(ctx.mapping)*(sum((d*b+7)//8 for d,b in zip(cfg['dims'],cfg['bits']))+inv['scale_bytes_per_vector'])
        metrics=ctx.metrics(cfg,rep);scores,ids=ctx.select_candidates(rep['head'],rep['qh'],rep['bh'])
        out,sv=ctx.final_scores(rep,ids,rep['bh']);rec=ctx.recall_metrics(ids,out,sv,dest/'PER_QUERY.csv')
        pred=sv[:,0]>=.90;truth=ctx.exact_top1>=.90;near=np.abs(ctx.exact_top1-.90)<=.01
        witness=(ctx.q.double()*ctx.x[gpu(out[:,0]).long()].double()).sum(1).cpu().numpy()
        diagnostics=[]
        for name,mask in [('all',np.ones(len(truth),bool)),('near_threshold_0.01',near)]:
            tp=int((pred&truth&mask).sum());fp=int((pred&~truth&mask).sum());fn=int((~pred&truth&mask).sum());tn=int((~pred&~truth&mask).sum())
            diagnostics.append(dict(group=name,tau=.90,n=int(mask.sum()),TP=tp,FP=fp,FN=fn,TN=tn,Precision=tp/(tp+fp) if tp+fp else None,Recall=tp/(tp+fn) if tp+fn else None,
                classification_flips=fp+fn,returned_witness_score_rmse=float(np.sqrt(np.mean((sv[mask,0]-witness[mask])**2))) if mask.any() else None,
                global_max_score_rmse=float(np.sqrt(np.mean((sv[mask,0]-ctx.exact_top1[mask])**2))) if mask.any() else None))
        result=dict(dataset='LAION',config_id=cfg['config_id'],**inv,**rec,measured_residual_NMSE=metrics['base_residual_normalized_mse'],
            neighbor_IP_RMSE=metrics['neighbor_rmse'],neighbor_IP_RMSE_vs_cuvs=metrics['neighbor_rmse']/float(ctx.native['neighbor_rmse_mean']),
            stage1_neighbor_IP_RMSE=metrics['head_neighbor_rmse_on'],RMSE_pass=metrics['neighbor_rmse']<=float(ctx.native['neighbor_rmse_mean']),
            pstar_sha256=rep['pstar_sha256'],beta_head_sha256=ah(rep['bh'].cpu().numpy()),beta_delta_sha256=ah(rep['bd'].cpu().numpy()),
            actual_packed_payload_bytes=payload,diagnostics=diagnostics,execution_status='PASS')
        if cfg['config_id']=='B3':
            old=read(PRIOR/'offline/LAION/configs/D128B10_D128B8_D256B7_S2/RESULT.json')
            assert abs(result['final_recall']-old['final_recall10'])*100<=.01+1e-12
            assert abs(result['neighbor_IP_RMSE']/old['neighbor_rmse']-1)<=.01
            _,direct=ctx.final_scores(rep,ids,rep['bh'],mode='direct_total')
            result['direct_total_max_score_sha256']=ah(direct)
        dump(dest/'RESULT.json',result);rows.append(result);print(cfg['config_id'],rec['final_recall'],result['neighbor_IP_RMSE'],flush=True)
        del rep;gc.collect();torch.cuda.empty_cache()
    assert rows[0]['pstar_sha256']==rows[2]['pstar_sha256'] and rows[1]['pstar_sha256']==rows[3]['pstar_sha256']
    target=OUT/'uniform_study';csvwrite(target/'UNIFORM_COMPARISON.csv',[{k:v for k,v in r.items() if k!='diagnostics'} for r in rows])
    references=[]
    for path in [PRIOR/'offline/LAION/FP16_REFERENCE.json',PRIOR/'offline/LAION/configs/D512B8_D0B0_D0B0_S1/RESULT.json',ROOT/'V100/stpq/p2a_validation/INTERLEAVED_MAIN_BENCH.csv',ROOT/'V100/stpq/pure_quant_comparison/SUMMARY.csv']:
        references.append(dict(path=str(path),sha256=sha(path),source='archived'))
    dump(target/'UNIFORM_COMPARISON.json',dict(results=rows,references=references))
    dump(target/'QUALITY_AUDIT.json',dict(execution_status='PASS',same_boundary_rotation_checks=True,history_reproduction=True,
        method_pass={r['config_id']:dict(recall=r['quality_pass'],RMSE=r['RMSE_pass']) for r in rows}))
    ctx.complete();dump(target/'COMPLETE.json',dict(status='PASS',points=4,ended=time.time()))
if __name__=='__main__':main()
