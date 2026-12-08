"""Summarize CUDA activity from Nsight Systems; never hardware traffic counters."""
import sqlite3
import subprocess
from .common import *

def category(name,method):
    if 'head_scan' in name:return 'Stage 1 head scan'
    if 'fused_rank' in name:return 'Fused merge + rerank'
    if 'computeInnerProductsWithLUT16' in name:return 'RaBitQ scan + local selection'
    if 'precomputeAllLUTs' in name:return 'LUT preparation'
    if 'gemm' in name.lower() or 'gemv' in name.lower():return 'Matrix operations'
    if 'select' in name.lower() or 'topk' in name.lower():return 'Selection'
    if 'sort' in name.lower() or 'radix' in name.lower():return 'Sorting / scheduling'
    return 'Other kernels'

def summarize(rep,dest,method,queries=3):
    db=rep.with_suffix('.sqlite')
    if not db.exists():
        subprocess.run(['/usr/local/bin/nsys','export','--type','sqlite','--output',str(db),str(rep)],check=True)
    con=sqlite3.connect(db)
    tables={r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    assert 'CUPTI_ACTIVITY_KIND_KERNEL' in tables,'nsys captured no CUDA kernels'
    cols=[r[1] for r in con.execute('pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)')]
    nk='demangledName' if 'demangledName' in cols else 'shortName'
    records=con.execute('SELECT s.value, COUNT(*), SUM(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.'+nk+'=s.id GROUP BY s.value').fetchall()
    total=sum(r[2] for r in records);assert total>0
    rows=[dict(method=method,kernel=name,category=category(name,method),launches=count,launches_per_query=count/queries,total_ns=ns,mean_ns=ns/count,time_share_pct=ns/total*100,milliseconds_per_query=ns/queries/1e6) for name,count,ns in sorted(records,key=lambda r:-r[2])]
    dest.mkdir(parents=True,exist_ok=True);csv_write(dest/'KERNELS.csv',rows)
    cats=[]
    for cat in dict.fromkeys(r['category'] for r in rows):
        subset=[r for r in rows if r['category']==cat];ns=sum(r['total_ns'] for r in subset)
        cats.append(dict(method=method,category=cat,launches=sum(r['launches'] for r in subset),milliseconds_per_query=ns/queries/1e6,time_share_pct=ns/total*100))
    csv_write(dest/'KERNEL_CATEGORIES.csv',cats)
    mm=dest/'MEMORY_MODEL.json'
    throughput={}
    if mm.exists():
        m=json.loads(mm.read_text());scans=[r for r in rows if r['category'] in ('Stage 1 head scan','Fused merge + rerank','RaBitQ scan + local selection')]
        scan_ms=sum(r['milliseconds_per_query'] for r in scans);assert scan_ms>0
        throughput=dict(profiled_scan_ms_per_query=scan_ms,modeled_effective_read_lower_GBs=m['modeled_read_lower_bytes']/scan_ms/1e6,modeled_effective_read_upper_GBs=m['modeled_read_upper_bytes']/scan_ms/1e6)
    dump(dest/'RESULT.json',dict(status='complete',profiled_queries=queries,total_kernel_launches=sum(r[1] for r in records),gpu_kernel_sum_ms_per_query=total/queries/1e6,
        duration_scope='Sum of GPU kernel durations, not end-to-end wall time; profiling overhead not removed',rep_file=str(rep),rep_sha=file_sha(rep),sqlite_sha=file_sha(db),**throughput))
    con.close()
