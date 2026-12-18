"""Post-lock statistical analysis; never feeds query outcomes to allocation."""
from .common import *

def rows_at(folder):return [read(p) for p in sorted(folder.glob('*/RESULT.json'))]
def bootstrap(diff):
    rng=np.random.default_rng(100);means=[]
    for _ in range(40):means.extend(diff[rng.integers(0,len(diff),size=(50,len(diff)))].mean(1).tolist())
    return np.quantile(means,[.025,.975]).tolist()
def hits(row):
    return np.array([int(r['hits']) for r in csv.DictReader((ROOT/row['per_query_source']).open())],float)/10
def confusion(pred,y):
    pred=np.array(pred,bool);y=np.array(y,bool)
    tp=int((pred&y).sum());fp=int((pred&~y).sum());fn=int((~pred&y).sum());tn=int((~pred&~y).sum())
    return dict(TP=tp,FP=fp,FN=fn,TN=tn,false_feasible_rate=fp/(tp+fp) if tp+fp else None,
        false_infeasible_rate=fn/(tn+fn) if tn+fn else None,false_positive_rate=fp/(fp+tn) if fp+tn else None,
        false_negative_rate=fn/(tp+fn) if tp+fn else None)
def auc(values,y):
    x=np.array(values);y=np.array(y,bool);a=x[y];b=x[~y]
    return float(((a[:,None]>b).sum()+.5*(a[:,None]==b).sum())/(len(a)*len(b))) if len(a)*len(b) else None
def choose(rr,metric,t):
    pool=[r for r in rr if r[metric]+1e-15>=t];return min(pool,key=lambda r:r['stage1_dim']) if pool else None
def sweep(rows):
    out=[];minima=[];lodo=[];prediction=[]
    metrics={'E1':E1_GRID,'E2':E2_GRID,'actual_projected_energy':E1_GRID,
        'stage1_dim_ratio':sorted(set(h/(512 if ds=='LAION' else 768 if ds=='COHERE' else 960) for ds,ww in WIDTHS.items() for h in ww))}
    for experiment in ['PCA','STPQ']:
        rr=[r for r in rows if r['experiment']==experiment];truth=[r['quality_pass'] for r in rr]
        for metric in ['stage1_dim_ratio','E1','E2','actual_projected_energy','stage1_neighbor_IP_RMSE']:
            v=np.array([r[metric] for r in rr]);score=-v if metric=='stage1_neighbor_IP_RMSE' else v
            prediction.append(dict(experiment=experiment,predictor=metric,pooled_quality_AUC=auc(score,truth),n=len(rr),positives=sum(truth),
                note='Pooled cross-dataset discrimination; exploratory, not an independent generalization test.'))
        for ds in DS:
            dsrows=[r for r in rr if r['dataset']==ds];good=[r for r in dsrows if r['quality_pass']];best=min(good,key=lambda r:r['stage1_dim']) if good else None
            minima.append(dict(experiment=experiment,dataset=ds,status='PASS' if best else 'INFEASIBLE',
                minimum_width=None if best is None else best['stage1_dim'],E1=None if best is None else best['E1'],E2=None if best is None else best['E2'],
                actual_projected_energy=None if best is None else best['actual_projected_energy'],recall=None if best is None else best['final_recall']))
        for metric,grid in metrics.items():
            for t in grid:
                pooled=confusion([r[metric]+1e-15>=t for r in rr],truth)
                for ds in DS:
                    dsrows=[r for r in rr if r['dataset']==ds];chosen=choose(dsrows,metric,t);good=[r for r in dsrows if r['quality_pass']];best=min(good,key=lambda r:r['stage1_dim']) if good else None
                    out.append(dict(experiment=experiment,metric=metric,threshold=t,dataset=ds,status='PASS' if chosen else 'INFEASIBLE',
                        selected_width=None if chosen is None else chosen['stage1_dim'],selected_quality_pass=None if chosen is None else chosen['quality_pass'],
                        selected_recall=None if chosen is None else chosen['final_recall'],selected_loss_pp=None if chosen is None else chosen['recall_loss_vs_full_fp16_pp'],
                        actual_minimum_width=None if best is None else best['stage1_dim'],
                        extra_width=None if chosen is None or best is None else chosen['stage1_dim']-best['stage1_dim'],
                        scan_width_ratio=None if chosen is None or best is None else chosen['stage1_dim']/best['stage1_dim'],**pooled))
            for heldout in DS:
                train=[r for r in rr if r['dataset']!=heldout];test=[r for r in rr if r['dataset']==heldout];scores=[]
                for t in grid:
                    cc=confusion([r[metric]+1e-15>=t for r in train],[r['quality_pass'] for r in train]);excess=[]
                    for ds in DS:
                        if ds==heldout:continue
                        ar=[r for r in train if r['dataset']==ds];sel=choose(ar,metric,t);good=[r for r in ar if r['quality_pass']]
                        if sel and good:excess.append(sel['stage1_dim']-min(r['stage1_dim'] for r in good))
                        else:excess.append(max(r['stage1_dim'] for r in ar)+32)
                    scores.append(((cc['FP'],cc['FN'],float(np.mean(excess)),t),t,cc))
                _,t,cc=min(scores,key=lambda z:z[0]);chosen=choose(test,metric,t);testconf=confusion([r[metric]+1e-15>=t for r in test],[r['quality_pass'] for r in test])
                lodo.append(dict(experiment=experiment,metric=metric,heldout=heldout,train_datasets=[ds for ds in DS if ds!=heldout],selected_threshold=t,
                    training_FP=cc['FP'],training_FN=cc['FN'],heldout_FP=testconf['FP'],heldout_FN=testconf['FN'],
                    status='PASS' if chosen else 'INFEASIBLE',selected_width=None if chosen is None else chosen['stage1_dim'],
                    heldout_quality_pass=None if chosen is None else chosen['quality_pass'],heldout_recall=None if chosen is None else chosen['final_recall'],
                    heldout_loss_pp=None if chosen is None else chosen['recall_loss_vs_full_fp16_pp'],threshold_selection_uses_heldout=False))
    return out,minima,lodo,prediction

def main():
    protocol=lock();uniform=read(OUT/'uniform_study/UNIFORM_COMPARISON.json')['results'];width=[]
    for ds in DS:width+=rows_at(OUT/'width_sensitivity'/ds)
    assert len(width)==36
    cis=[]
    for experiment in ['PCA','STPQ']:
        for ds in DS:
            h=sum(FROZEN[ds][0][:FROZEN[ds][2]]);base=next(r for r in width if r['dataset']==ds and r['experiment']=='STPQ' and r['stage1_dim']==h);bh=hits(base)
            for row in [r for r in width if r['dataset']==ds and r['experiment']==experiment]:
                lo,hi=bootstrap(hits(row)-bh);row.update(recall_delta_vs_deployed_pp=100*float(np.mean(hits(row)-bh)),paired_bootstrap_low_pp=100*lo,paired_bootstrap_high_pp=100*hi)
                cis.append(dict(dataset=ds,experiment=experiment,h=row['stage1_dim'],delta_pp=row['recall_delta_vs_deployed_pp'],low_pp=100*lo,high_pp=100*hi))
    baseline=next(r for r in uniform if r['config_id']=='B3');bh=hits(baseline)
    for row in uniform:
        lo,hi=bootstrap(hits(row)-bh);row.update(recall_delta_vs_B3_pp=100*float(np.mean(hits(row)-bh)),paired_bootstrap_low_pp=100*lo,paired_bootstrap_high_pp=100*hi)
    csvwrite(OUT/'uniform_study/UNIFORM_COMPARISON.csv',[{k:v for k,v in r.items() if k!='diagnostics'} for r in uniform])
    csvwrite(OUT/'width_sensitivity/PCA_PREFIX_RESULTS.csv',[r for r in width if r['experiment']=='PCA'])
    csvwrite(OUT/'width_sensitivity/STPQ_PREFIX_RESULTS.csv',[r for r in width if r['experiment']=='STPQ'])
    sweeps,minima,lodo,prediction=sweep(width)
    for name,rows in [('ENERGY_THRESHOLD_SWEEP',sweeps),('MINIMUM_FEASIBLE_WIDTH',minima),('LEAVE_ONE_DATASET_OUT',lodo),('PREDICTOR_COMPARISON',prediction),('PAIRED_BOOTSTRAP',cis)]:csvwrite(OUT/'width_sensitivity'/f'{name}.csv',rows)
    shortlist=[]
    for r in uniform:
        ok,reason=support(r['bits'],r['dims'],'LAION',256)
        shortlist.append(dict(dataset='LAION',mode=r['config_id'],bits=r['bits'],dims=r['dims'],stage1_dim=256,R=256,local_k=32,resident_MiB=r['resident_MiB'],
            measured_recall=r['final_recall'],measured_RMSE=r['neighbor_IP_RMSE'],stage1_bytes=r['stage1_code_bytes_per_vector'],
            current_kernel_support='DEPLOYABLE_NOW' if ok else 'REQUIRES_KERNEL_EXTENSION',required_kernel_changes='none' if ok else reason,
            recommendation='candidate' if r['quality_pass'] else 'retain_ablation',reason='Recall pass; RMSE '+('pass' if r['RMSE_pass'] else 'fail; retain threshold diagnostic'),quality_pass=r['quality_pass']))
    for ds in DS:
        rr=[r for r in width if r['dataset']==ds and r['experiment']=='STPQ'];dims,bits,active=FROZEN[ds];deployed=sum(dims[:active])
        for r in rr:
            if not r['quality_pass'] and r['stage1_dim']!=deployed:continue
            ok,why=support(bits,dims,ds,r['stage1_dim'])
            shortlist.append(dict(dataset=ds,mode='frozen_'+str(r['stage1_dim']),bits=bits,dims=dims,stage1_dim=r['stage1_dim'],R=BUDGET[ds][1],local_k=BUDGET[ds][2],
                resident_MiB=r['resident_MiB'],measured_recall=r['final_recall'],measured_RMSE=r['neighbor_IP_RMSE'],stage1_bytes=r['memory_read_proxy'],
                current_kernel_support='DEPLOYABLE_NOW' if ok else 'REQUIRES_KERNEL_EXTENSION',required_kernel_changes='none' if ok else 'Change Stage1 prefix decode / Stage2 complement and bias correction; '+why,
                recommendation='candidate',reason='Fixed representation; observed Recall threshold pass' if r['quality_pass'] else 'deployed baseline',quality_pass=r['quality_pass']))
    # Within identical storage templates, retain the observed cost/quality Pareto frontier.
    for r in shortlist:
        competitors=[x for x in shortlist if x['dataset']==r['dataset'] and x['bits']==r['bits'] and x['dims']==r['dims']]
        r['proxy_pareto']=not any(x['stage1_bytes']<=r['stage1_bytes'] and x['measured_recall']>=r['measured_recall'] and (x['stage1_bytes']<r['stage1_bytes'] or x['measured_recall']>r['measured_recall']) for x in competitors)
        if r['recommendation']=='candidate' and not r['proxy_pareto']:r['recommendation']='retain_control_dominated_proxy'
    csvwrite(OUT/'GPU_SHORTLIST.csv',shortlist)
    dump(OUT/'ANALYSIS.json',dict(uniform=uniform,width=width,minima=minima,thresholds=sweeps,lodo=lodo,predictors=prediction,shortlist=shortlist,
        false_feasible_definition='FP/(TP+FP); predicted-feasible points that fail observed quality',false_infeasible_definition='FN/(TN+FN); predicted-infeasible points that actually pass',
        FP_rate_also_reported='FP/(FP+TN)',FN_rate_also_reported='FN/(TP+FN)',no_threshold_feedback_to_experiments=True))
    print('Analysis complete',len(width),len(shortlist))
if __name__=='__main__':main()
