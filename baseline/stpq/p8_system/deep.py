"""Untimed-throughput diagnostics on the spherical first build, after the formal lock."""
from .evaluate import *

def run(d):
    assert d=='DEEP256'
    i,x,q,g,dec=inputs(d)
    c,b=restore(d,x,i,1)
    tr=[]
    for s in (tuple(dec['F']),tuple(locked('CONTROLS')[d])):
        idx,inv=f.make(c,s)
        for C in (64,96):
            for R in (32,64,128):
                hits,row=f.quality(c,idx,q,g[:,:10],C,R)
                events=[details(c,idx,q,g,C,R) for _ in range(6)]
                tr.append(dict(h=s[0],C=C,R=R,s=s,local_slots_per_query=C*i['L'],hC=s[0]*C,
                        hM=s[0]*row['scans'],bytes=sum(inv.values()),recall=int(hits.sum())/g[:,:10].numel(),
                        **row,raw_ms=events,**{k:float(np.median([v[k] for v in events[1:]])) for k in events[0]}))
    seal(d+'/EVENTS',dict(rows=tr,uuid=check(),state=b['state_hash']))
if __name__=='__main__':run(sys.argv[1])
