"""Final Evidence validation-selected Cohere workload with only SMQ's allocator changed."""
from .bench import *
from .common import done as ready
from baseline.stpq.p9_5_single_budget.common import FE,cfg,clean
peak=archive.peak

def run_p(x,i,p,hw,seed):
    return make(x,i,p,hw,seed,*variant)

from baseline.stpq.final_evidence import measure as fe
from baseline.stpq.p8_system import dedup as ded
import resource

class Workflow(fe.Workflow):
    def __init__(self,method,host,i,hw,p):
        if method=='N':
            super().__init__(method,host,i,hw,p)
        else:
            self.method=method
            self.x=ded.norm(host)
            self.L=i['L'];self.mode=i['mode']
            self.idx,self.context,self.log=run_p(self.x,i,p,hw,100)
            self.s=self.log['s']

def main():
    global variant
    ids_ok()
    variant=frozen()['A4']
    d='COHERE'
    if ready('DEDUP_DONE'):return
    start_all=time.time()
    uid=w.check()
    assert uid==locked(d+'/GPU')['uid']
    w.a.prepare();w.trainer.extension()
    raw,p,hw=cfg(d);i=clean(raw)
    history=fe.locked(d+'/TEST')
    plan=fe.locked(d+'/POINTS')
    assert sha(FE/d/'POINTS.json')==ref.locked('LOCK')['cohere']==history['point_hash']
    source,s,v,q,taus,label,raw=ded.source(d)
    stamp=history['source'];tau=.925
    assert sha(raw)==stamp['source_hash'] and (ah(s),ah(v),ah(q))==(stamp['base_ids'],stamp['validation_ids'],stamp['test_ids'])
    assert not np.intersect1d(s,q).size and not np.intersect1d(q,v).size
    host=np.empty((len(s),source.shape[1]),dtype=source.dtype)
    for j in range(0,len(s),4096):host[j:j+4096]=source[s[j:j+4096]]
    test=source[q]
    truth=ded.exact(ded.norm(host),test)
    assert ah(truth)==history['gt'] and ah(test)==history['query']
    yes=truth>=tau
    assert int(yes.sum())==history['positive']
    for j in range(7):
        key=f'DEDUP_{j}'
        if ready(key):continue
        rows=[]
        for m in ('NP' if j%2 else 'PN'):
            point=plan['points'][m];tc=point['C'];r=point['R']
            assert (tc,r)==((4,32) if m=='P' else (8,0))
            assert w.check()==uid
            gc.collect();torch.cuda.empty_cache()
            with w.Peak() as meter:
                start=sync_time()
                wf=Workflow(m,host,i,hw,p)
                built=time.perf_counter()
                if wf.idx:flags,kept=wf.execute(test,tc,r,tau)
                cold=sync_time()-start
            row=dict(method=m,uuid=uid,trial=j,C=tc,R=r,L=i['L'] if r else None,
                cold_s=cold,creation_return_s=built-start,peak=peak(meter),ready=bool(wf.idx),
                host_base_bytes=host.nbytes,host_query_bytes=test.nbytes,gpu_verify_bytes=wf.x.numel()*4,
                cold_upload_bytes=host.nbytes+test.nbytes,hot_upload_bytes=test.nbytes)
            if wf.idx:
                with w.Peak() as hot_meter:
                    f2,online=fe.timed(wf,test,tc,r,tau)
                row.update(hot_s=online['seconds'],hot_peak=peak(hot_meter),online=online,
                    flags_hash=ah(flags),cold_out_bytes=flags.nbytes+kept.nbytes,hot=ded.rates(f2,yes),
                    cold=ded.rates(flags,yes),cold_hot_disagreements=int((f2!=flags).sum()))
            row.update(wf.evidence())
            row['host_peak_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rows.append(row)
            wf.close();del wf
            assert w.check()==uid
        seal(key,dict(rows=rows,time=time.time()))
        print(j,[(r['method'],r['cold_s'],r.get('hot_s'),r.get('cold',{}).get('recall')) for r in rows],flush=True)
    seal('DEDUP_DONE',dict(start=start_all,end=time.time(),uid=uid,gt=history['gt'],positive=int(yes.sum()),point_hash=history['point_hash']))
if __name__=='__main__':main()
