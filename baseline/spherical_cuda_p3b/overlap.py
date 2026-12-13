"""Independent Nsight Systems hardware kernel interval analysis."""
import sqlite3,math
from .common import *

def union(xs):
    out=[]
    for a,b in sorted(xs):
        if out and a<=out[-1][1]:out[-1][1]=max(b,out[-1][1])
        else:out.append([a,b])
    return out

def intersection(a,b):
    i=j=0;total=0
    while i<len(a) and j<len(b):
        total+=max(0,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
        if a[i][1]<b[j][1]:i+=1
        else:j+=1
    return total

def main():
    path=CACHE/'dual_stream_trace.sqlite';con=sqlite3.connect(path);con.row_factory=sqlite3.Row
    strings={r['id']:r['value'] for r in con.execute('select id,value from StringIds')}
    cols=[r[1] for r in con.execute('pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)')]
    namecol='shortName' if 'shortName' in cols else 'demangledName'
    rows=[]
    for r in con.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL'):
        name=strings.get(r[namecol],str(r[namecol]));kind='argmax' if 'argmax_float4' in name else 'gemm' if 'gemm' in name.lower() else 'other'
        rows.append(dict(start_ns=r['start'],end_ns=r['end'],duration_ms=(r['end']-r['start'])/1e6,stream_id=r['streamId'],name=name,kind=kind))
    assert rows
    ranges=[]
    for r in con.execute('select * from NVTX_EVENTS'):
        text=r['text'] or strings.get(r['textId'],'') if 'textId' in r.keys() else (r['text'] or '')
        if text.startswith('P3B_DUAL_ASSIGN_') and r['end'] is not None:ranges.append(dict(name=text,start=r['start'],end=r['end']))
    assert len(ranges)==3,ranges
    expected=3*math.ceil(990448/batch_size());g=[r for r in rows if r['kind']=='gemm'];a=[r for r in rows if r['kind']=='argmax']
    assert len(a)==expected and len(g)>=expected,(len(g),len(a),expected)
    assert {r['stream_id'] for r in g}.isdisjoint({r['stream_id'] for r in a})
    gg=union([(r['start_ns'],r['end_ns']) for r in g]);aa=union([(r['start_ns'],r['end_ns']) for r in a]);ov=intersection(gg,aa)/1e6
    total_a=sum(r['duration_ms'] for r in a)
    csv_write(OUT/'OVERLAP_KERNELS.csv',rows)
    result=dict(status='pass',captured_assignments=3,gemm_kernels=len(g),argmax_kernels=len(a),expected_argmax_kernels=expected,
        gemm_ms=sum(r['duration_ms'] for r in g),argmax_ms=total_a,intersection_ms=ov,argmax_overlap_fraction=ov/total_a,
        gemm_stream_ids=sorted({r['stream_id'] for r in g}),argmax_stream_ids=sorted({r['stream_id'] for r in a}),
        ranges=ranges,trace_sha256=file_sha(CACHE/'dual_stream_trace.nsys-rep'),sqlite_sha256=file_sha(path),
        input_description='LAION full base, first2000 base rows as fixed centers; independent scheduling diagnostic, not trained-center quality measurement',
        gpu='GPU-952b1de7-77f8-dae7-f999-e528d88879b8',
        definition='Actual simultaneous GPU kernel intervals; excludes CPU/event duration; diagnostic only, not formal timing')
    dump(OUT/'OVERLAP_AUDIT.json',result);print(result)
if __name__=='__main__':main()
