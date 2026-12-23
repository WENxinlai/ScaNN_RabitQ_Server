from .backend import *
def audit_fields(c,o,ref):
    fields={}
    for k in ['head','mid','far','scale_mid','scale_far','bh','bt','bd','p','winner_mid','winner_far']:
        def tensor(y):
            return y['winners'][int(k.endswith('far'))] if k.startswith('winner') else y[k]
        v=tensor(o)
        if k!='p' and c.layout:v=source_order(c,v)
        t=tensor(ref)
        diff=dict(count=0,max_abs=0,q50=0,q99=0,first=None)
        assert v.shape==t.shape and v.dtype==t.dtype
        if not torch.equal(v.view(torch.uint8),t.view(torch.uint8)):
            flags=(v.view(torch.uint8)!=t.view(torch.uint8)).reshape(v.numel(),v.element_size()).any(1)
            j=int(flags.int().argmax())
            a=v.flatten();b=t.flatten()
            e=(a[flags].float()-b[flags].float()).abs()
            diff.update(count=int(flags.sum()),first=[j,a[j].item(),b[j].item()],max_abs=float(e.max()),q50=float(e.median()),q99=float(torch.quantile(e[:1000000],.99)))
        fields[k]=diff
    return fields

def checks(c,idx,o,cols,v,i):
    n=len(c.mapping);order=c.order
    assert len(order)==n and torch.equal(order.sort().values,torch.arange(n,device='cuda'))
    assert torch.equal(idx['mapping'][idx['originals'].long()],c.mapping[order])
    assert torch.equal(idx['offsets'].diff().long(),torch.bincount(c.lenc,minlength=2000))
    assert torch.equal(c.lenc[order],torch.repeat_interleave(torch.arange(2000,device='cuda'),idx['offsets'].diff().long()))
    assert sum(inventory(idx).values())==i['resident']
    for k,x in idx.items():
        if isinstance(x,torch.Tensor) and x.is_floating_point():assert torch.isfinite(x).all(),k
    if v!='V0':
        for k in ['head','mid','far','scale_mid','scale_far']:
            assert torch.equal(idx[k],o[k] if c.layout else o[k][order])
    for s in range(0,n,8192):
        z=idx['far'][s:s+8192]
        u=quant.unpack(z,4,z.shape[1]*2)
        assert torch.equal(z,u[:,::2].byte()|(u[:,1::2].byte()<<4))
    return inventory(idx)

def quality_rows(inp,v,c,cols,o,idx,refs,ref_tag):
    i=inp.meta
    if v=='V0':rep=o
    else:rep=assembled(c,o,cols,True)
    c.inverse=torch.full((c.n,),-1,device='cuda',dtype=torch.long)
    c.inverse[c.mapping]=torch.arange(len(c.mapping),device='cuda')
    pairs=Pairs(c,inp.full,inp.pairs,cols,rep['head'])
    _,rmse,bt=pairs.error(pairs.part(1,rep['reps'][1]),pairs.part(2,rep['reps'][2]),rep)
    archived=[r for r in rows(PREV/'RESULTS.csv') if r['dataset']==inp.ds and r['spec']==ref_tag]
    assert len(archived)==len(i['points'])
    stats=[];preds=[];per=[]
    for pt,archive in zip(i['points'],archived):
        assert pt['tc']==int(archive['top_c']) and pt['r']==int(archive['R'])
        pred=run_query(c,idx,inp.full,pt,i['mode'])
        ids,_,_=search(idx,inp.full,pt['tc'],pt['r'],pt['lk'],i['mode'])
        assert torch.equal(ids,pred[0])
        a=len(preds)
        b0=refs['V0'][a] if 'V0' in refs else pred
        b1=refs['V1'][a] if 'V1' in refs else pred
        meas=quality(c,inp.gt,pred,b0,b1,inp.ds=='GIST')
        h=meas[:,0];n=len(h)
        row=dict(version=v,dataset=inp.ds,top_c=pt['tc'],R=pt['r'],local_k=pt['lk'],target=pt['target'],hits=int(h.sum()),recall=h.mean()/10,
                 coverage=meas[:,1].mean()/10,rmse=rmse,total_rmse=bt,archive_hits=int(archive['hits']),archive_rmse=float(archive['rmse']),
                 bonus=int(meas[:,-1].sum()),resident=sum(inventory(idx).values()),id_sha=ah(ids.cpu().numpy()),candidate_sha=ah(pred[1].cpu().numpy()))
        if v in ('V0','V1') or v.startswith('PT'):
            assert row['hits']==row['archive_hits'] and abs(rmse-row['archive_rmse'])<1e-10,row
        for tag,ref,j in [('v0',b0,2),('v1',b1,5)]:
            delta=overlap(ref[0],inp.gt).cpu().numpy()-h
            lo,hi=ci(delta)
            row.update({tag+'_'+k:val for k,val in dict(lost=int(delta.sum()),loss_pp=10*delta.mean(),worse=int((delta>0).sum()),
                       better=int((delta<0).sum()),lo95=lo,hi95=hi,ci_strict=bool(hi<=.02),overlap10=meas[:,j].mean()/10,
                       overlapR=meas[:,j+1].mean()/pt['r'],rank_changed=int(meas[:,j+2].sum())).items()})
        goal=pt['target']
        row['quality']='PRESSURE' if goal is None else ('FAIL' if row['hits']<round(goal*10*n) or row['v0_lost']*200>n else ('STRICT' if row['v0_lost']*500<=n else 'LOOSE'))
        stats.append(row);preds.append(pred);per.append(meas)
    if v in ['V0','V1']:refs[v]=preds
    return stats,np.stack(per)

@torch.no_grad()
def validate(ds,extra=False):
    inp=inputs(ds)
    root=OUT/ds
    refs={};stats=[];fields={};details={};pred={}
    versions=['V0','V1','PTR3set','R3set','PTR2.6','R2.6'] if extra else VERS[:-1]+['PT41','V41']
    prefix='OPTIONAL_' if extra else ''
    for v in versions:
        exclusive();print('checking',ds,v,flush=True)
        c,cols,o,idx=build_fixed(inp,v,True)
        iv=checks(c,idx,o,cols,v,inp.meta)
        if v.startswith('PT') or v=='V1':ref=o
        if v not in ('V0','V1') and not v.startswith('PT'):
            fields[v]=audit_fields(c,o,ref)
            for k in ('head','mid','far','scale_mid','scale_far','bh','bt','bd','p'):
                assert torch.equal(idx[{'bh':'beta_head','bd':'beta_aux','bt':'beta_aux'}.get(k,k)],o[k] if (k=='p' or c.layout) else o[k][c.order]) if k not in (['bd'] if ds=='GIST' else ['bt']) else True
            print('diffs',[(k,e) for k,e in fields[v].items() if e['count']],flush=True)
            dump(root/(prefix+'DIFFS.json'),fields)
        if v=='V0':tag='G41_G41_P00'
        elif v in ('PT41','V41'):tag='G41_G41_P11'
        elif v.replace('PT','') in EXTRA:tag='M1_'+v.replace('PT','')+'_P11'
        else:tag='M1_CF_P11'
        q,values=quality_rows(inp,v,c,cols,o,idx,refs,tag)
        stats.extend(q);pred[v]=values
        details[v]=dict(inventory=iv,quality=all(r['quality'] in ('STRICT','PRESSURE') for r in q),
                        exact=not any(z['count'] for z in fields.get(v,{}).values()))
        print(v,[r['hits'] for r in q],q[0]['rmse'],flush=True)
        del c,cols,o,idx
        release()
        if v in POOL or v=='V41':
            cc,_,again,_=build_fixed(inp,v,True)
            repeated=audit_fields(cc,again,ref)
            assert repeated==fields[v]
            details[v]['repeat_comparison']=True
            del cc,again,_
            release()
        csv_write(root/(prefix+'QUALITY.csv'),stats)
        dump(root/(prefix+'CHECKS.json'),details)
    np.savez_compressed(root/(prefix+'PAIRED.npz'),**pred)
    assert all(d['exact'] for d in details.values()),'investigate numerical mismatch'
    assert all(details[v]['quality'] for v in ('V0','V1'))
if __name__=='__main__':execute('verify',validate)
