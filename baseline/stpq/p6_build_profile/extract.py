"""Read-only SQLite extraction. Count kernels once, union device activity for gaps."""
import sqlite3
from .common import *

def extract(p):
 info=read(p)
 db=sqlite3.connect('file:'+info['sqlite']+'?mode=ro',uri=True)
 select=db.execute
 ds=p.parent.name;method='STPQ' if 'STPQ' in p.name else 'cuVS individual'
 base=dict(dataset=ds,method=method)
 lo,hi=select("select start,end from NVTX_EVENTS where text='P6_BUILD_B'").fetchone()
 src="CUPTI_ACTIVITY_KIND_"
 tables={x[0] for x in select("select name from sqlite_master where type='table'")}
 parts=[src+x for x in ('KERNEL','MEMCPY','MEMSET') if src+x in tables]
 activity=' union all '.join(f'select start,end,streamId from {t}' for t in parts)
 last=lo;busy=0;gaps=[];streams=set();total=0
 for a,b,s in select(activity+' order by start'):
  a=max(a,lo);b=min(b,hi)
  if b<=a:continue
  streams.add(s);total+=b-a
  if a>last:gaps.append(a-last)
  busy+=max(0,b-max(last,a));last=max(last,b)
 gaps.append(hi-last)
 def stats(t,k):
  return [dict(**base,name=n,calls=count,total_s=ns/1e9,mean_us=ns/count/1e3) for n,count,ns in select(f"select s.value,count(*),sum(end-start) from {src+t} join StringIds s on s.id={k} where start >= ? and end <= ? group by s.value order by 3 desc",(lo,hi))]
 kernels=stats('KERNEL','demangledName')
 apis=stats('RUNTIME','nameId')
 copies=[dict(**base,kind=n,calls=i,bytes=size,total_s=ns/1e9) for n,i,size,ns in select(f"select e.label,count(*),sum(bytes),sum(end-start) from {src}MEMCPY join ENUM_CUDA_MEMCPY_OPER e on e.id=copyKind where start>=? and end<=? group by copyKind",(lo,hi))]
 def count(rows,key='calls',names=('',)):
  return sum(x[key] for x in rows if any(a in x.get('name','') for a in names))
 syncs=('Synchronize',);alloc=('Malloc','Free','MemAlloc','MemFree')
 summary=dict(**base,wall_s=(hi-lo)/1e9,busy_union_s=busy/1e9,overlap_s=(total-busy)/1e9,streams=len(streams),gaps_s=sum(gaps)/1e9,max_gap_ms=max(gaps)/1e6,gaps_over_10us=sum(i>10000 for i in gaps),kernels=count(kernels),kernel_s=count(kernels,'total_s'),sync_calls=count(apis,names=syncs),sync_host_s=count(apis,'total_s',syncs),allocator_calls=count(apis,names=alloc),allocator_host_s=count(apis,'total_s',alloc),copy_bytes=count(copies,'bytes'),copy_s=count(copies,'total_s'),trace_sha256=info['report_sha256'])
 assert abs(summary['wall_s']-summary['busy_union_s']-summary['gaps_s'])<1e-6
 db.close()
 return [summary],kernels,apis,copies

def main():
 rows=[extract(f) for f in sorted(OUT.glob('*/*NSYS_DONE.json'))]
 for name,groups in zip(['TIMELINE','KERNELS','CUDA_API','COPIES'],zip(*rows)):
  csv_write(OUT/(name+'.csv'),sum(groups,[]))
if __name__=='__main__':main()
