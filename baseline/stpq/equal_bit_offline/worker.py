import argparse
import gc
import json
import torch
from .common import *
from .evaluate import Context
from .quantization import representation,inventory,transform

def frozen(ds):return config('Frozen',FROZEN[ds],tail_kind='sym255',tail_bits=8)

def prepare(ctx,cfg):
    p,orth=transform(ctx.p,cfg['dh'],cfg['rotation'])
    rep=representation(ctx.rotate(p),cfg)
    inv,storage=inventory(rep,cfg,ctx.n,len(ctx.mapping),ctx.d,len(ctx.c))
    return p,rep,inv,storage,orth

@torch.no_grad()
def preflight(ds):
    ctx=Context(ds);cfg=frozen(ds)
    p,rep,inv,storage,orth=prepare(ctx,cfg);metrics,blocks=ctx.quality(rep,p,cfg)
    old=archived(ds,'ours');diff={}
    assert storage['resident_bytes']==round(old['resident_mib']*2**20),(storage,old)
    for key in ('neighbor_rmse','random_rmse'):
        diff[key]=dict(actual=metrics[key],archived=old[key],relative_error=abs(metrics[key]/old[key]-1))
        assert abs(metrics[key]-old[key])<=max(1e-9,old[key]*5e-5),diff
    write_csv(ctx.folder/'FROZEN_ERROR_BLOCKS.csv',blocks)
    write_csv(ctx.folder/'FROZEN_INVENTORY.csv',inv)
    result=dict(status='pass',dataset=ds,storage=storage,metrics=metrics,comparison=diff,
                orthogonality_max_error=orth,p_sha256=array_sha(p.cpu().numpy()),
                zero_encoded_count=0,zero_ids=ctx.zeros.cpu().tolist())
    dump(ctx.folder/'BASELINE_REPRODUCTION.json',result);print(json.dumps(result),flush=True)

def rank(result):
    row=result['common']
    return (row['mem_ratio_vs_rabitq']>1,row['neighbor_rmse'],row['resident_bytes'],row['config_id'])

@torch.no_grad()
def run(ds):
    # A formal job is allowed only after every dataset's reproduction passed.
    for d in DATASETS:assert json.loads((OUT/d/'BASELINE_REPRODUCTION.json').read_text())['status']=='pass'
    ctx=Context(ds);native=archived(ds,'rabitq_individual');baseline=ctx.fp16_baseline()
    results=[];selections={}
    def evaluate(cfg):
        cid=config_id(cfg);ctx.progress('configuration',config_id=cid,completed=len(results))
        p,rep,inv,storage,orth=prepare(ctx,cfg)
        metrics,blocks=ctx.quality(rep,p,cfg)
        rows=ctx.retrieval(rep,p,cfg,baseline)
        common=dict(dataset=ds,config_id=cid,**cfg,**storage,**metrics,
            mem_ratio_vs_rabitq=storage['resident_mib']/native['resident_mib'],
            neighbor_rmse_ratio_vs_rabitq=metrics['neighbor_rmse']/native['neighbor_rmse'],
            orthogonality_max_error=orth,p_sha256=array_sha(p.cpu().numpy()))
        for r in rows:
            r.update(main_budget=r['top_c']==MAIN[ds],
                pass_memory=common['mem_ratio_vs_rabitq']<=1,
                pass_error=common['neighbor_rmse_ratio_vs_rabitq']<1,
                pass_recall=r['delta_recall_pp']<=.20)
            r['passing']=r['main_budget'] and r['pass_memory'] and r['pass_error'] and r['pass_recall']
        result=dict(common=common,rows=rows)
        folder=ctx.folder/'configs'/cid;folder.mkdir(parents=True,exist_ok=True)
        write_csv(folder/'ERROR_BLOCKS.csv',blocks);write_csv(folder/'INVENTORY.csv',inv)
        dump(folder/'RESULT.json',result);results.append(result)
        write_csv(ctx.folder/'RESULTS.csv',[dict(**r['common'],**v) for r in results for v in r['rows']])
        del rep,p;gc.collect();torch.cuda.empty_cache()
        return result
    evaluate(frozen(ds))
    for h in HEADS[ds]:
        aa=[evaluate(config('A',h,kind,g)) for kind in ('sym15','midrise16','asym16') for g in (32,64)]
        selected=sorted(aa,key=rank)[:2];bb=[]
        for a in selected:
            c=a['common']
            for alpha in (False,True):bb.append(evaluate(config('B',h,c['tail_kind'],c['tail_group'],alpha=alpha,rotation='tail')))
        selections[str(h)]=dict(A_to_B=[a['common']['config_id'] for a in selected],
                                best_B=min(bb,key=rank)['common'])
    best=selections[str(FROZEN[ds])]['best_B'];h=FROZEN[ds]
    for hk in ('sym255','midrise256'):
        for hg in (0,64):
            evaluate(config('C',h,best['tail_kind'],best['tail_group'],4,best['alpha'],'both',hk,hg))
            for g in (32,64):evaluate(config('C',h,'sym255',g,8,False,'both',hk,hg))
    dump(ctx.folder/'SELECTIONS.json',selections)
    expected=1+10*len(HEADS[ds])+12
    assert len(results)==expected
    dump(ctx.folder/'COMPLETE.json',dict(status='pass',configurations=expected,
        rows=sum(len(r['rows']) for r in results),source_hashes=source_hashes()))
    ctx.progress('complete',configurations=expected)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['preflight','run']);ap.add_argument('dataset',choices=DATASETS)
    args=ap.parse_args();configure()
    (preflight if args.mode=='preflight' else run)(args.dataset)
