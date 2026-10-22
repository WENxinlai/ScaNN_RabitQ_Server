"""Run Ours early on a second idle GPU, preserving the primary same-GPU sweep."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import time
import traceback
import numpy as np
from baseline.incremental_dedup.common import ROOT, metrics, sha_file, write_json


def audit_and_report(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summaries=[]; targets=[]; checked=[]
    fig,axes=plt.subplots(2,3,figsize=(13,7),squeeze=False)
    for row,dataset in enumerate(['T2I','SIFT']):
        out=run/dataset/'ours'
        record=json.loads((out/'RESULTS.json').read_text()); assert record['status']=='complete'
        reference=list(csv.DictReader((run/dataset/'data/REFERENCE.csv').open()))
        truth=np.array([r['delete']=='True' for r in reference])
        ids=np.array([int(r['query_row_id']) for r in reference])
        for config in record['configs']:
            assert config['status']=='complete' and 'reference_compatibility' in config
            batch,knob=config['batch'],config['knob']
            for trial in config['trials']:
                path=out/f'b{batch}_k{knob}_r{trial["rep"]}.csv'
                flags=list(csv.DictReader(path.open()))
                assert np.array_equal([int(r['query_row_id']) for r in flags],ids[:batch])
                pred=np.array([r['delete']=='1' for r in flags])
                assert np.array_equal([r['reference']=='1' for r in flags],truth[:batch])
                quality=metrics(pred,truth[:batch])
                assert all(trial[k]==v for k,v in quality.items())
                checked.append(dict(dataset=dataset,file=path.name,sha256=sha_file(path)))
            summaries.append(dict(dataset=dataset,batch=batch,top_c=knob,
                median_ms=config['median_s']*1000,qps=config['median_qps'],
                recall=config['recall_min'],precision=config['precision_min']))
        for col,batch in enumerate([100,1000,10000]):
            values=[r for r in summaries if r['dataset']==dataset and r['batch']==batch]
            ax=axes[row,col];ax.set_title(f'{dataset}, Q={batch}')
            if not values:
                ax.set_axis_off();continue
            ax.plot([r['recall'] for r in values],[r['qps'] for r in values],marker='o',label='Ours')
            ax.set_xlabel('Duplicate recall');ax.set_ylabel('QPS');ax.grid(alpha=.2);ax.legend()
            for target in [.90,.95,.99]:
                valid=[r for r in values if r['recall'] is not None and r['recall']>=target
                       and r['precision'] is not None and r['precision']>=.999]
                best=min(valid,key=lambda r:r['median_ms']) if valid else None
                targets.append(dict(dataset=dataset,batch=batch,target=target,
                    top_c=best['top_c'] if best else None,recall=best['recall'] if best else None,
                    precision=best['precision'] if best else None,median_ms=best['median_ms'] if best else None,
                    status='reached' if best else 'not_reached'))
    fig.suptitle('Ours early validation on GPU 1 | separate from primary GPU 0 comparison')
    fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(run/'OURS_QPS_RECALL.png',dpi=180);plt.close(fig)
    for name,rows in [('CONFIGURATIONS.csv',summaries),('TARGETS.csv',targets)]:
        with (run/name).open('x') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    write_json(run/'AUDIT.json',dict(status='passed',configurations=len(summaries),trials=len(checked),flags=checked))
    lines=['# Ours 空闲卡并行验证','',
        '用户授权后在空闲GPU1执行T2I、SIFT完整Ours网格：每配置2预热+5次，数据/标签/阈值与主实验相同。',
        '这些是提前取得的正确性和速度结果。主实验仍在GPU0执行双方同卡计时，本目录结果不替代主图，不与GPU0 NeMo直接计算加速比。',
        '索引/工作目录独立，原始Q与标签只读共享；全部配置与reference的ID/分数/标记一致，落盘标记已独立复算指标。','',
        '|数据|Q|目标召回|top_c|实际召回|精确率|中位数ms|状态|',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    fmt=lambda v:'N/A' if v is None else f'{v:.6g}'
    for t in targets:
        lines.append(f"|{t['dataset']}|{t['batch']}|{t['target']:.0%}|{t['top_c'] or '—'}|{fmt(t['recall'])}|{fmt(t['precision'])}|{fmt(t['median_ms'])}|{t['status']}|")
    (run/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--primary',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--gpu',required=True)
    a=p.parse_args();a.run.mkdir(parents=True,exist_ok=False)
    cache_root=ROOT/'.cache/semantic_dedup_incremental'/a.run.name
    primary=json.loads((a.primary/'LOCK.json').read_text())
    lock=dict(primary,gpu=int(a.gpu),parallel_validation_only=True,primary_run=str(a.primary))
    write_json(a.run/'LOCK.json',lock)
    hardware=subprocess.check_output(['nvidia-smi',f'--id={a.gpu}',
        '--query-gpu=index,name,uuid,memory.used,utilization.gpu','--format=csv,noheader'],text=True).strip()
    fields=[x.strip() for x in hardware.split(',')]
    assert fields[-2]=='0 MiB' and fields[-1]=='0 %', f'GPU is not idle: {hardware}'
    state=dict(status='running',gpu=int(a.gpu),hardware_before=hardware,started_unix=time.time(),completed=[])
    write_json(a.run/'STATUS.json',state)
    provenance=json.loads((a.primary/'PROVENANCE.json').read_text())
    provenance['parallel_validation']=dict(run=str(a.run),gpu=int(a.gpu),started_unix=state['started_unix'],
        reason='User requested Ours validation on another idle GPU; primary same-GPU measurements retained.')
    write_json(a.primary/'PROVENANCE.json',provenance)
    try:
        for dataset in ['T2I','SIFT']:
            state['current']=dataset;write_json(a.run/'STATUS.json',state)
            original=a.primary/dataset/'data';out=a.run/dataset/'data';out.mkdir(parents=True)
            data=json.loads((original/'DATA.json').read_text());old_cache=Path(data['cache'])
            cache=cache_root/dataset;cache.mkdir(parents=True,exist_ok=False)
            for name in ['query.npy','query_ids.npy','reference.npz']:
                (cache/name).symlink_to((old_cache/name).resolve())
            data.update(cache=str(cache),primary_data_manifest=str(original/'DATA.json'),
                        primary_data_sha256=sha_file(original/'DATA.json'))
            write_json(out/'DATA.json',data);shutil.copyfile(original/'REFERENCE.csv',out/'REFERENCE.csv')
            cmd=['bash',str(ROOT/'baseline/incremental_dedup/run.sh'),a.gpu,'ours','-m',
                 'baseline.incremental_dedup.measure','--dataset',dataset,'--method','ours','--run',str(a.run)]
            with (a.run/f'{dataset}_ours.log').open('x') as log:
                subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            state['completed'].append(dataset);write_json(a.run/'STATUS.json',state)
        audit_and_report(a.run)
        state.update(status='complete',current=None)
    except BaseException:
        state.update(status='failed',traceback=traceback.format_exc());raise
    finally:
        state['finished_unix']=time.time();write_json(a.run/'STATUS.json',state)
        provenance=json.loads((a.primary/'PROVENANCE.json').read_text())
        provenance['parallel_validation'].update(finished_unix=state['finished_unix'],status=state['status'])
        write_json(a.primary/'PROVENANCE.json',provenance)


if __name__=='__main__':
    main()
