"""Same estimators; shared-GPU quantization is separated from idle-only recall."""
import argparse
import csv
import json
import math
import os
import sys
import torch
from .common import *
from .worker import Context,ranking

def verified_existing(folder,cfg):
    path=folder/'RESULT.json'
    if not path.exists():return None
    row=json.loads(path.read_text())
    assert all(row[k]==v for k,v in cfg.items()),path
    inventory_rows=list(csv.DictReader((folder/'INVENTORY.csv').open()))
    assert sum(int(r['bytes']) for r in inventory_rows)==row['resident_bytes']
    blocks=list(csv.DictReader((folder/'ERROR_BLOCKS.csv').open()))
    for kind in ('random','neighbor'):
        bb=[b for b in blocks if b['pair_kind']==kind];count=sum(int(b['count']) for b in bb)
        assert count==(100000 if kind=='random' or row['dataset']=='GIST' else 1000000)
        rmse=math.sqrt(sum(float(b['squared_error_sum']) for b in bb)/count)
        assert math.isclose(rmse,row[kind+'_rmse'],rel_tol=1e-12)
    return row

@torch.no_grad()
def quant(ds):
    ctx=Context(ds);manifest_path=ctx.dest/'SHARED_MANIFEST.json'
    manifest=dict(measurement_sources={str(HERE/n):file_sha(HERE/n) for n in ('common.py','codec.py','worker.py','retrieval.py')},
        inputs=json.loads((ctx.dest/'INPUTS.json').read_text()),mode='shared_gpu_quantization_only')
    if manifest_path.exists():assert json.loads(manifest_path.read_text())==manifest
    else:dump(manifest_path,manifest)
    def evaluate(cfg):
        folder=ctx.dest/'configs'/cfg['config_id'];row=verified_existing(folder,cfg)
        if row is not None:ctx.results.append(row);return row
        row=ctx.evaluate(cfg)
        row.update(execution_mode='shared_gpu_quantization_only',execution_pid=os.getpid(),
                   physical_gpu=int(os.environ['CUDA_VISIBLE_DEVICES']))
        dump(folder/'RESULT.json',row);write_csv(ctx.dest/'RESULTS.csv',ctx.results)
        return row
    accepted,excluded=grid(ds);main=[evaluate(c) for c in accepted]
    good=[r for r in main if r['passing']];target=min(good or main,key=ranking)
    ablation=[]
    for phase,rotation,beta in [('ablation_none',False,0),('ablation_beta',False,32),('ablation_beta_rot',True,32)]:
        ablation.append(evaluate(variant(ds,target,phase,rotation,beta)))
    half=evaluate(variant(ds,target,'beta16',beta_bits=16));selected={}
    for line in (['A','B'] if ds=='LAION' else ['A']):
        rr=[r for r in good if r['line']==line];selected[line]=min(rr,key=ranking) if rr else None
    dump(ctx.dest/'SELECTIONS.json',dict(best_core=target,core_target_passed=bool(good),
        ablation_ids=[r['config_id'] for r in ablation],beta16_id=half['config_id'],recall_selected=selected))
    write_csv(ctx.dest/'RESULTS.csv',ctx.results)
    dump(ctx.dest/'QUANT_COMPLETE.json',dict(status='pass',grid_configurations=len(main),total_records=len(ctx.results),
        excluded=len(excluded),source_hashes=sources(),execution_mode='shared_gpu_quantization_only',
        physical_gpu=int(os.environ['CUDA_VISIBLE_DEVICES']),recall_status='pending_idle_gpu'))
    dump(ctx.dest/'RECALL_STATUS.json',dict(status='pending_idle_gpu',reason='Shared GPU authorization covers pure quantization only'))
    ctx.progress('quantization_complete',grid_configurations=len(main),recall='pending_idle_gpu')

@torch.no_grad()
def recall(ds):
    ctx=Context(ds);selection=json.loads((ctx.dest/'SELECTIONS.json').read_text())
    from .retrieval import check
    results=check(ctx,[r for r in selection['recall_selected'].values() if r is not None])
    write_csv(ctx.dest/'RECALL.csv',results,fields=None if results else ['dataset','config_id','eligible'])
    complete=json.loads((ctx.dest/'QUANT_COMPLETE.json').read_text())
    complete.update(recall_checks=len(results),source_hashes=sources(),recall_physical_gpu=int(os.environ['CUDA_VISIBLE_DEVICES']))
    dump(ctx.dest/'COMPLETE.json',complete);ctx.progress('complete',recall_checks=len(results))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['test','quant','recall']);ap.add_argument('dataset',nargs='?',choices=DATASETS)
    args=ap.parse_args();configure()
    if args.mode in ('test','quant'):torch.cuda.set_per_process_memory_fraction(.5)
    try:
        if args.mode=='test':
            from .tests import run
            result=run('cuda');dump(OUT/'SHARED_UNIT_TESTS_cuda.json',result);print(result,flush=True)
        elif args.mode=='quant':quant(args.dataset)
        else:recall(args.dataset)
    except torch.cuda.OutOfMemoryError as exc:
        dump(OUT/'RESOURCE_EXIT.json',dict(status='memory_limited',pid=os.getpid(),mode=args.mode,dataset=args.dataset,
            error=str(exc),allocated_mib=torch.cuda.memory_allocated()/2**20,reserved_mib=torch.cuda.memory_reserved()/2**20))
        print(str(exc),flush=True);sys.exit(75)
