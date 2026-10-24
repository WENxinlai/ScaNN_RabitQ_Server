"""Audit raw-query Ours results and plot QPS against duplicate-decision recall."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import numpy as np
from baseline.incremental_dedup.common import metrics, sha_file, write_json
from baseline.incremental_dedup.report_formal import table_csv


def audit_gpu(path, uuid, pid):
    samples=0; seen=set()
    for line in path.read_text().splitlines():
        sample=json.loads(line);samples+=1
        assert uuid in sample['gpus'], 'GPU sample missing target UUID'
        for process in sample['processes'].splitlines():
            fields=[x.strip() for x in process.split(',')]
            if fields[0]==uuid:
                seen.add(int(fields[1]));assert int(fields[1])==pid, f'Unexpected GPU process: {process}'
    assert samples>0
    return dict(samples=samples,pids=sorted(seen),status='passed',scope='Sampled GPU ownership; sampling does not prove absence between samples')


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--sift-supplement',type=Path)
    a=p.parse_args();root=a.run;original=root
    output=a.sift_supplement or root
    lock=json.loads((root/'LOCK.json').read_text());status=json.loads((root/'STATUS.json').read_text())
    assert lock['within_batch_dedup'] is False and lock['methods']==['ours']
    entries=[(d,root) for d in ['LAION','T2I','SIFT']]
    if a.sift_supplement:
        extra=json.loads((output/'LOCK.json').read_text())
        assert extra['query_selection_mode']=='all_sift_queries' and extra['batches']=={'SIFT':[10000]}
        for key in ['tau','top_c','precision_gate','warmups','repeats','gpu','methods','within_batch_dedup']:
            assert extra[key]==lock[key],key
        assert json.loads((output/'STATUS.json').read_text())['gpu_uuid']==status['gpu_uuid']
        entries.append(('SIFT',output))
    rows=[];audits=[];targets=[];initial=[];costs=[];gpu=[];datasets={}
    provenance=[];data_records=[]
    for dataset,root in entries:
        lock=json.loads((root/'LOCK.json').read_text())
        data=json.loads((root/dataset/'data/DATA.json').read_text());datasets[dataset]=data;data_records.append((dataset,data))
        provenance.append(dict(dataset=dataset,run=str(root),results_sha256=sha_file(root/dataset/'ours/RESULTS.json'),data_sha256=sha_file(root/dataset/'data/DATA.json')))
        rec=json.loads((root/dataset/'ours/RESULTS.json').read_text())
        assert data['status']==rec['status']=='complete' and data['within_batch_dedup'] is False
        assert rec['lock']==lock and rec['data_manifest_sha256']==sha_file(root/dataset/'data/DATA.json')
        expected={(b,c) for b in lock['batches'][dataset] for c in lock['top_c']}
        assert len(rec['configs'])==len(expected) and {(c['batch'],c['knob']) for c in rec['configs']}==expected
        ref=list(csv.DictReader((root/dataset/'data/REFERENCE.csv').open()))
        ids=np.array([int(r['query_row_id']) for r in ref]);truth=np.array([r['delete']=='True' for r in ref])
        assert len(np.unique(ids))==len(ids) and len(ids)==max(lock['batches'][dataset])
        assert all(float(r['resolved_score'])>=lock['tau'][dataset] if r['delete']=='True' else float(r['resolved_score'])<lock['tau'][dataset] for r in ref)
        for phase,record in [('data',data),('ours',rec)]:
            gpu.append(dict(dataset=dataset,phase=phase,**audit_gpu(root/dataset/phase/'GPU.jsonl',status['gpu_uuid'],record['pid'])))
        initial.append(dict(dataset=dataset,source_run=str(root),**rec['preparation']))
        for c in rec['configs']:
            assert c['status']=='complete' and 'reference_compatibility' in c
            assert [t['rep'] for t in c['trials']]==list(range(-lock['warmups'],lock['repeats']))
            b=c['batch']
            for t in c['trials']:
                path=root/dataset/'ours'/f'b{b}_k{c["knob"]}_r{t["rep"]}.csv'
                flags=list(csv.DictReader(path.open()))
                assert np.array_equal([int(f['query_row_id']) for f in flags],ids[:b])
                assert np.array_equal([f['reference']=='1' for f in flags],truth[:b])
                pred=np.array([f['delete']=='1' for f in flags])
                assert np.array_equal(np.array([float(f['score']) for f in flags],dtype='f4')>=np.float32(c['tau']),pred)
                assert all(-1<=int(f['witness_id'])<data['base_rows'] for f in flags)
                quality=metrics(pred,truth[:b]);assert all(t[k]==v for k,v in quality.items())
                assert abs(t['qps']-b/t['seconds'])<1e-6
                audits.append(dict(dataset=dataset,batch=b,top_c=c['knob'],rep=t['rep'],sha256=sha_file(path),status='passed'))
            measured=[t for t in c['trials'] if not t['warmup']]
            assert statistics.median(t['seconds'] for t in measured)==c['median_s']
            q=measured[0]
            gate=c['precision_min'] is not None and c['precision_min']>=lock['precision_gate']
            rows.append(dict(dataset=dataset,batch=b,top_c=c['knob'],tau=c['tau'],median_s=c['median_s'],
                q1_s=c['q1_s'],q3_s=c['q3_s'],qps=c['median_qps'],recall=c['recall_median'],
                recall_min=c['recall_min'],precision_min=c['precision_min'],precision_gate_pass=gate,
                tp=q['tp'],fp=q['fp'],fn=q['fn'],tn=q['tn'],positive_fraction=q['positive_fraction']))
            total=rec['preparation']['fresh_start_s']
            for n,t in enumerate(measured,1):
                total+=t['seconds']
                costs.append(dict(dataset=dataset,batch=b,top_c=c['knob'],measured_batches=n,
                    initial_preparation_s=rec['preparation']['fresh_start_s'],total_s=total))
        for b in lock['batches'][dataset]:
            for target in [.90,.95,.99]:
                choices=[r for r in rows if r['dataset']==dataset and r['batch']==b and r['precision_gate_pass']
                         and r['recall_min'] is not None and r['recall_min']>=target]
                best=min(choices,key=lambda r:r['median_s']) if choices else None
                targets.append(dict(dataset=dataset,batch=b,target=target,status='reached' if best else 'not_reached',
                    top_c=best['top_c'] if best else None,recall=best['recall_min'] if best else None,
                    precision=best['precision_min'] if best else None,median_ms=best['median_s']*1000 if best else None,
                    qps=best['qps'] if best else None))
    root=output
    write_json(root/'REPORT_SOURCES.json',provenance)
    for name,values in [('CONFIGURATIONS.csv',rows),('FLAGS_AUDIT.csv',audits),('TARGETS.csv',targets),('CUMULATIVE_COST.csv',costs)]:
        table_csv(root/name,values)
    write_json(root/'INITIAL_COST.json',initial);write_json(root/'GPU_AUDIT.json',gpu)
    for metric in ['QPS','TIME']:
        fig,axes=plt.subplots(3,3,figsize=(14,11),squeeze=False)
        for i,dataset in enumerate(datasets):
            for j,b in enumerate([100,1000,10000]):
                ax=axes[i,j];ax.set_title(f'{dataset}, Q={b:,}, tau={lock["tau"][dataset]:g}')
                v=[r for r in rows if r['dataset']==dataset and r['batch']==b]
                if not v:
                    ax.text(.5,.5,'Test pool: 8,000 queries\nMeasured batches: 100 and 1,000',ha='center',va='center',transform=ax.transAxes)
                    ax.set_axis_off();continue
                for valid in [True,False]:
                    pts=[r for r in v if r['precision_gate_pass']==valid and r['recall'] is not None]
                    if not pts:continue
                    x=[r['recall'] for r in pts]
                    y=np.array([r['qps'] if metric=='QPS' else r['median_s']*1000 for r in pts])
                    low=np.array([b/r['q3_s'] if metric=='QPS' else r['q1_s']*1000 for r in pts])
                    high=np.array([b/r['q1_s'] if metric=='QPS' else r['q3_s']*1000 for r in pts])
                    ax.errorbar(x,y,yerr=[y-low,high-y],marker='o' if valid else 'x',linestyle='-' if valid else 'none',
                        capsize=3,label='Ours' if valid else 'Ours (precision below gate or N/A)')
                ax.set_xlabel('Duplicate recall');ax.set_ylabel('QPS' if metric=='QPS' else 'Batch processing time (ms)')
                if metric == 'QPS':
                    ax.set_yscale('log', base=10)
                    lower = min(b/r['q3_s'] for r in v)
                    upper = max(b/r['q1_s'] for r in v)
                    ax.set_ylim(10**np.floor(np.log10(lower)), 10**np.ceil(np.log10(upper)))
                    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
                    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
                    ax.yaxis.set_minor_formatter(NullFormatter())
                ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle(f'Raw-query cross-set deduplication | fixed S=1M | GPU {lock["gpu"]} | precision gate 99.9%')
        if a.sift_supplement:
            fig.text(.5,.008,'SIFT Q=10,000 uses all original queries, including 2,000 prior calibration rows; tau fixed at 0.95.',ha='center',fontsize=9)
        fig.tight_layout(rect=[0,.025 if a.sift_supplement else 0,1,.97]);fig.savefig(root/f'{metric}_RECALL.png',dpi=180);plt.close(fig)
    lines=['# 原始 Q→固定 S：Ours 三数据集评测','',
        '每条原始query独立与历史S查重；保留Q内部重复，不插入S。三数据集同一空闲V100串行。',
        'S各1M；归一化FP32，完整S精确标签、阈值附近FP64与32条抽查；原有配置沿用独立池升序前缀。SIFT10000补测（如有）使用全部原始query。',
        'tau：LAION .35、T2I .55、SIFT .95。独立原始校准集正例比例54.74%/19.93%/27.15%，支持沿用；属于向量阈值匹配任务。',
        '正例指完整S中存在达标匹配、按规则应删除的query；负例指完整S中没有达标匹配、按规则应保留的query。标签通过精确参考预先确定。正例比例描述输入数据，召回率描述算法找回应删除样本的能力。',
        'top_c=1/2/4/8/16/32/64、target_k=10；最新版显式backend/histogram，每配置2预热+5次测量。',
        '计时为主存FP32 Q到主存完整删除标记，含传输/准备/查询/原向量复算/返回；构建、静态准备和标签生成分别记录。',
        '图纵轴为Q/完整每批耗时，误差棒为IQR；横轴为删除决策召回率。','',
        '## 数据规模与正例','', '|数据|实际Q|完整S正例|正例比例|','|---|---:|---:|---:|']
    for d,data in data_records:
        for b in data['batches']:lines.append(f"|{d}|{b['requested']}|{b['positives']}|{b['positives']/b['requested']:.2%}|")
    lines+=['','## 目标召回下最快实测点','','要求5次均达到目标召回与99.9%精确率。',
        '|数据|Q|目标召回|top_c|实际召回|精确率|中位数ms|QPS|状态|','|---|---:|---:|---:|---:|---:|---:|---:|---|']
    fmt=lambda v:'N/A' if v is None else f'{v:.6g}'
    for t in targets:
        lines.append(f"|{t['dataset']}|{t['batch']}|{t['target']:.0%}|{t['top_c'] or '—'}|{fmt(t['recall'])}|{fmt(t['precision'])}|{fmt(t['median_ms'])}|{fmt(t['qps'])}|{t['status']}|")
    lines+=['','## 审计与解释','',
        f'{len(rows)}配置、{len(audits)}次含预热记录的ID/参考/标记/指标独立复核通过；优化查询与reference的ID、分数和标记一致。',
        '监控采样中的同卡进程均属本任务；采样间隙无法证明完全无其他进程。',
        'LAION/T2I为现有跨模态向量匹配；SIFT为向量系统测试。阈值未作人工语义重复标注校准。',
        'batch100的正例较少，召回率呈离散跳变；完整计数保留，零分母记N/A。',
        '原有batch使用独立池的嵌套前缀；SIFT10000补测使用完整原文件。跨batch差异同时包含样本组成变化。累计成本为各次初始准备加1至5次固定Q重算。',
        '新Q分布与旧批内去重版本不同，不将两版曲线之差全部归因为代码优化。本轮仅测Ours，旧NeMo曲线不混入新图。',
        ('用户明确要求SIFT使用全部10000条query补测：包含此前校准的2000条，tau固定.95且未重新选择。其余56个配置引用原始运行，未重复测量；原始结果与图片保持不变。' if a.sift_supplement else 'SIFT已有独立校准2000条，测试池8000条，本轮100/1000；LAION/T2I均已包含实际10000。'),'']
    (root/'REPORT.md').write_text('\n'.join(lines))
    write_json(root/'FINAL_AUDIT.json',dict(status='passed',configurations=len(rows),trials=len(audits),
        all_flags_recomputed=True,within_batch_dedup=False,gpu_sample_audit='passed'))


if __name__=='__main__':main()
