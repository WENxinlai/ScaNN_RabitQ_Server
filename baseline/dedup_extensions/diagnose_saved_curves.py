"""Analyze existing trial logs only: no model/index load or new measurements."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import re
import statistics

from baseline.incremental_dedup.common import sha_file, write_json
from baseline.incremental_dedup.report_formal import table_csv


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    rows=[];trials=[];sources=[]
    for k in [500,1000,2000,4000,8000]:
        source=a.run/f'semdedup_k{k}/RESULTS.json'
        log=a.run/f'semdedup_k{k}.log.gz'
        state=json.loads(source.read_text());assert state['status']=='complete'
        sources.append(dict(results=str(source),results_sha256=sha_file(source),log=str(log),log_sha256=sha_file(log)))
        steps={};key=None
        with gzip.open(log,'rt') as stream:
            for line in stream:
                header=re.match(r'semdedup_k\d+ (\d+) (\d+) (-?\d+)\s*$',line)
                if header:
                    assert int(header[2])==k
                    key=(int(header[1]),int(header[3]));assert key not in steps
                    steps[key]=[]
                entry=re.match(r'Step time: ([0-9.eE+-]+)\(s\)',line)
                if entry and key is not None:steps[key].append(float(entry[1]))
        for c in state['configs']:
            b=c['batch'];timed=[t for t in c['trials'] if not t['warmup']]
            assert len(timed)==5
            totals=[];native=[];residual=[]
            for t in timed:
                values=steps[(b,t['rep'])]
                assert len(values)==c['workload']['touched_clusters']
                total=t['seconds'];subtotal=sum(values)
                assert 0 <= subtotal <= total
                totals.append(total);native.append(subtotal);residual.append(total-subtotal)
                trials.append(dict(clusters=k,batch=b,rep=t['rep'],total_s=total,
                    native_step_sum_s=subtotal,outside_native_steps_s=total-subtotal,native_calls=len(values)))
            rows.append(dict(clusters=k,batch=b,recall=c['recall'],tp=timed[0]['tp'],positives=timed[0]['tp']+timed[0]['fn'],
                median_s=c['median_s'],qps=c['qps'],iqr_percent=100*(c['q3_s']-c['q1_s'])/c['median_s'],
                max_min_time_ratio=max(totals)/min(totals),touched_clusters=c['workload']['touched_clusters'],
                dense_matrix_entries=c['workload']['dense_matrix_entries'],
                native_step_sum_median_s=statistics.median(native),outside_steps_median_s=statistics.median(residual),
                repeat_recall_identical=len({t['recall'] for t in timed})==1))
    allrows=list(csv.DictReader((a.run/'CONFIGURATIONS.csv').open()))
    best=[]
    for batch in [100,1000,10000]:
        for target in [.9,.95,.99]:
            eligible=[r for r in allrows if r['method'].startswith('semhash') and int(r['batch'])==batch
                and r['precision_gate_pass']=='True' and float(r['recall_min'])>=target]
            row=max(eligible,key=lambda r:float(r['qps']))
            best.append(dict(batch=batch,target=target,method=row['method'],expansion_search=row['knob'],
                recall=row['recall_min'],qps=row['qps'],median_s=row['median_s']))
    table_csv(a.output/'SEMDEDUP_WORKLOAD.csv',rows)
    table_csv(a.output/'SEMDEDUP_LOG_TIMES.csv',trials)
    table_csv(a.output/'SEMHASH_FASTEST_BY_TARGET.csv',best)
    write_json(a.output/'AUDIT.json',dict(status='passed',new_measurements=False,
        configs=15,measured_trials=75,sources=sources,
        configuration_sha256=sha_file(a.run/'CONFIGURATIONS.csv'),
        timing_scope='Native Step time includes H2D, matrix/masking/max, CPU result copy and native checks; not pure kernel time'))


if __name__=='__main__':main()
