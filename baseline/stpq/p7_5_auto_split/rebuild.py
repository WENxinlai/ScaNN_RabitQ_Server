"""Timed builds are isolated from query loaders. Preserve only reproducibility state."""
from .select75 import *
from baseline.stpq.p6_build_profile.data import maps
import gc
def build(x,i,hw,p,way,s):
    if way=='cuVS':
        valid,zeros=maps(x)
        return native.Native(x[valid]),None,None,(valid,zeros)
    c=fresh(x,i)
    decision=None
    if way=='auto':
        decision=run(c,120,hw,p[p['main']],p['main'])
        s=decision['decision']['s']
    return encode(c,s) if s else None,c,decision,None
def snapshot(c,path):
    tmp=path.with_suffix('.tmp')
    import io
    f=io.BytesIO()
    np.savez(f,centers=c.c.cpu().numpy(),labels=c.labels.cpu().numpy().astype('int32'),p=c.p.cpu().numpy(),ev=c.ev)
    with f.getbuffer() as data:
        digest=hashlib.sha256(data).hexdigest()
        tmp.write_bytes(data)
    tmp.replace(path)
    return digest
def run_build(ds):
    prepare();p=lock75('FOLDS')['folds'][group(ds)]
    hw=lock75('PARAMETERS');base=load(ds);i=base.inp;x=base.x;del base
    work=CACHE/ds;work.mkdir(exist_ok=True,parents=True)
    for j in range(6):
        name=ds+'/BUILD_'+str(j)
        if (OUT/(name+'.json')).exists():lock75(name);continue
        records=[];s=None
        for way in [('cuVS','auto','manual'),('auto','manual','cuVS'),('auto','cuVS','manual')][j%3]:
            if way=='manual' and not s:continue
            gc.collect();torch.cuda.empty_cache();uuid=check()
            with Peak() as meter:
                t=sync_time()
                idx,c,z,mp=build(x,i,hw,p,way,s)
                dur=sync_time()-t
            mem=meter.result();mem['samples']=len(mem['samples'])
            row=dict(way=way,ready=idx is not None,seconds=dur,peak=mem)
            if way=='cuVS':
                row.update(labels=ah(idx.labels().cpu().numpy()),resident=sum(y['bytes'] for y in idx.inventory() if y['kind']=='index')+8*len(x))
                idx.close()
            else:
                if way=='auto':
                    s=z['decision']['s'];row.update(selection=z)
                    if j:row['state_hash']=snapshot(c,work/f'state_{j}.npz')
                row.update(s=s,labels=ah(c.lenc.cpu().numpy()),centers=ah(c.c.cpu().numpy()),pca=ah(c.p.cpu().numpy()))
                if idx:
                    row['resident']=sum(inventory(idx).values())
                    assert row['resident']<=i['meta']['cap_bytes']*120//100
                    row['hashes']={k:ah(a.cpu().numpy()) for k,a in idx.items() if torch.is_tensor(a)}
                if way=='auto' and j:
                    old=old7.select(c,120,hw)[0]
                    row['p7']=old['joint'];row['old_s']=old['seconds']
            records.append(row);del idx,c,z,mp
            check()
        seal(name,dict(uuid=uuid,trial=j,base=i['base_hash'],time=time.time(),paths=records))
        print(ds,j,s,[v['seconds'] for v in records],flush=True)
if __name__=='__main__':run_build(sys.argv[1])
