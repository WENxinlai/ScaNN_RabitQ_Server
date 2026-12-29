"""Evaluator inputs are opened after base-only decisions and code are sealed."""
from .bench import *
from baseline.stpq.p9_5_single_budget.query import score_ids,f,native_observation

def paired(c,idx,s,q,g,points):
    indices={s:idx,():a.native.Native(c.x[c.mapping])}
    keys=sorted({(s,t['C'],t['R']) for t in points}|{((),t['N_C'],0) for t in points})
    raw={k:[] for k in keys}
    try:
        for j in range(6):
            for sign in [1,-1]:
                w.check()
                for k in keys[::sign]:
                    key,tc,r=k
                    for _ in range(2):ids=f.query(c,indices[key],q,tc,r)
                    v=[]
                    for _ in range(3):
                        start=sync_time()
                        ids=f.query(c,indices[key],q,tc,r)
                        v.append(sync_time()-start)
                    raw[k].append(v)
                w.check()
        out=[]
        for k in keys:
            row,h=native_observation(c,q,g,k,indices,raw[k])
            if k[0]:row['id_hash']=digest(f.query(c,idx,q,k[1],k[2]))
            out.append(dict(**row,hits=h.tolist()))
        return out
    finally:
        indices[()].close()

def main(d,mode):
    paths=frozen()
    if mode=='timed':ids_ok()
    x,i,p,hw=setup(d,False)
    assert (f.OUT/d/'TEST_READ.json').is_file()
    q,g=f.test(d)
    r=ref.locked(d+'/QUERY_DONE')
    assert digest(q)==r['q'] and digest(g)==r['gt']
    method,opt=paths['A4']
    for j in ([1] if mode=='timed' else range(1,6)):
        key=d+('/ANN' if mode=='timed' else f'/IDS_{j}')
        if done(key):continue
        release()
        c=snapshot(d,j,x,i)
        s=tuple(locked(d+f'/verify_{j}')['checks'][method]['decision']['s'])
        if mode=='timed':
            row=locked(d+'/B3_1_A4')
            assert row['valid'] and tuple(row['s'])==s
        idx=encode(c,s,opt)
        fields=w.fingerprint(idx)==ref.locked(d+f'/P_{j}')['hashes']
        assert fields
        old=ref.locked(d+f'/QUERY_{j}')
        if mode=='timed':
            rows=paired(c,idx,s,q,g,old['results'])
            seal(key,dict(raw=rows,old=old['results'],uid=w.check(),fields=fields))
        else:
            points=[]
            for point in old['ids']:
                h,hits=score_ids(idx,c,q,g,point['C'],point['R'])
                points.append(dict(target=point['target'],C=point['C'],R=point['R'],sha=h,
                       same=h==point['fresh'],hits=int(hits.sum()),recall=int(hits.sum())/(10*len(q))))
            seal(key,dict(points=points,fields=fields,s=s,uid=w.check()))
            print(key,[t['same'] for t in points])
        del idx,c
    w.check()
if __name__=='__main__':main(sys.argv[1],os.getenv('MODE','check'))
