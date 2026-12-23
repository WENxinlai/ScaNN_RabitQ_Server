"""Attribute launches to enclosing host NVTX range via CUDA correlation IDs."""
from .common import *
from collections import defaultdict
from bisect import bisect_right
import sqlite3
def collect(p):
 db=sqlite3.connect('file:'+read(p)['sqlite']+'?mode=ro',uri=True)
 ranges=list(db.execute("select start,end,text,globalTid from NVTX_EVENTS where text is not null and text!='P6_BUILD_B' and end is not null order by start"))
 starts=[r[0] for r in ranges]
 groups=defaultdict(lambda:[0,0.,0,0.,0,0.]);phase={}
 for t,stop,id,tid,name in db.execute('select start,end,correlationId,globalTid,value from CUPTI_ACTIVITY_KIND_RUNTIME join StringIds on nameId=id'):
  k=bisect_right(starts,t)-1
  n=ranges[k][2] if k>=0 and ranges[k][1]>=t and ranges[k][3]==tid else 'outside_leaf'
  phase[id]=n
  i=2 if 'Synchronize' in name else 4 if 'Malloc' in name or 'Free' in name else None
  if i:groups[n][i]+=1;groups[n][i+1]+=(stop-t)/1e9
 for t,stop,id in db.execute('select start,end,correlationId from CUPTI_ACTIVITY_KIND_KERNEL'):
  a=groups[phase.get(id,'unmapped')];a[0]+=1;a[1]+=(stop-t)/1e9
 db.close()
 for n,(a,b,c,d,e,f) in groups.items():
  yield dict(dataset=p.parent.name,method='STPQ' if 'STPQ' in p.name else 'cuVS individual',phase=n,kernels=a,kernel_s=b,sync_calls=c,sync_host_s=d,malloc_free=e,malloc_free_host_s=f)
if __name__=='__main__':
 csv_write(OUT/'NVTX_SUMMARY.csv',[r for p in sorted(OUT.glob('*/*NSYS_DONE.json')) for r in collect(p)])
