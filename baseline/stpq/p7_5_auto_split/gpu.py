from baseline.stpq.p7_auto_split import model as old7
from .common import *
from baseline.stpq.p7_auto_split.engine import gpu,torch,Context,init,encode,old,api,native,inventory
from baseline.stpq.p6_build_profile.instrument import Peak
def prepare():
    check();old.extension();api.extension('fp16')
def load(d,guard=True):
    inp=lock75(d+'/INPUT')
    files={Path(inp[k]).resolve() for k in ('base','base_ids','partition','pca') if k in inp}
    reads=set()
    if guard:
        def hook(event,args):
            if event!='open' or not isinstance(args[0],(str,bytes)) or not str(args[1]).startswith('r'):return
            p=Path(os.fsdecode(args[0])).absolute()
            if p.suffix in ('.npy','.npz','.pt','.bin','.fvecs'):
                if p.resolve() not in files:raise PermissionError(p)
                reads.add(str(p))
            if p.is_relative_to(ROOT/'V100') and not p.is_relative_to(OUT):raise PermissionError(p)
        sys.addaudithook(hook)
    raw=np.load(inp['base'],mmap_mode='r')
    if 'base_ids' in inp:
        ids=np.load(inp['base_ids']);assert ah(ids)==inp['base_ids_hash']
        x=torch.empty((len(ids),raw.shape[1]),device='cuda')
        for j in range(0,len(ids),32768):
            x[j:j+32768]=torch.nn.functional.normalize(gpu(raw[ids[j:j+32768]]),dim=1)
    else:x=gpu(raw)
    assert ah(x.cpu().numpy())==inp['base_hash']
    for k in ('partition','pca'):assert sha(inp[k])==inp[k+'_sha256']
    with np.load(inp['partition']) as a:c=Context(x,gpu(a['centers']),gpu(a['labels']).long())
    with np.load(inp['pca']) as z:c.p=gpu(z['p']);c.ev=z['eigenvalues'].astype(float)
    if guard:dump(OUT/d/('ACCESS_'+sys.argv[0].split('/')[-1]+'.json'),dict(pid=os.getpid(),files=sorted(reads),time=time.time()))
    return init(c,inp)
def fit(c):
    j=c.mapping[np.random.default_rng(100).choice(len(c.mapping),100000,replace=False)]
    x=(c.x[j]-c.c[c.labels[j]]).double()
    e,p=torch.linalg.eigh(x.T@x/len(x))
    c.p=p.flip(1).float();c.ev=e.flip(0).cpu().numpy()
    return c
def fresh(x,inp):
    nz=torch.where(x.square().sum(1)>0)[0]
    centers,l,_=native.partition(x[nz])
    labels=torch.zeros(len(x),device='cuda',dtype=torch.long);labels[nz]=l
    return fit(init(Context(x,centers,labels),inp))
def stable(ids,seed):
    x=ids.astype(np.uint64)+np.uint64(seed)+np.uint64(0x9e3779b97f4a7c15)
    x=(x^(x>>30))*np.uint64(0xbf58476d1ce4e5b9)
    x=(x^(x>>27))*np.uint64(0x94d049bb133111eb)
    return x^(x>>31)
def bins(x):
    return np.argsort(np.argsort(x,kind='stable'),kind='stable')*4//len(x)
def sample(c,n,seed,scheme):
    if scheme=='random':return old.samples(c,n,seed)
    ids=c.mapping.cpu().numpy()
    a=bins(c.offsets.diff()[c.lenc.long()].cpu().numpy())
    if scheme=='joint':
        v=torch.cat([(c.x[k]-c.c[c.labels[k]]).square().sum(1) for k in c.mapping.split(32768)])
        a=a*4+bins(v.cpu().numpy())
    ct=np.bincount(a);quota=ct*n//len(a)
    quota[np.argsort(-(ct*n%len(a)),kind='stable')[:n-quota.sum()]]+=1
    seq=[]
    for j,k in enumerate(quota):
        if k:
            row=ids[a==j];seq.extend(row[np.argsort(stable(row,seed),kind='stable')[:k]])
    assert len(set(seq))==n
    return gpu(np.array(seq))
def trace(c,ids,h,maxc=256):
    q=c.x[ids]
    t=sync_time();vals,g=old7.dense(c,q,ids);gt=g[:,:10]
    assert not (gt==ids[:,None]).any()
    tt=sync_time()-t
    z,data,times=old7.prefix(c,ids,q,gt,maxc,h)
    a=dict(ids=ids.cpu().tolist(),gt=ah(gt.cpu().numpy()),gaps=(vals[:,9]-vals[:,10]).cpu().tolist(),exact=tt,times=times,
        layers=[dict(h=h,C=C,R=R,**v) for (h,C,R),v in z.items()])
    return a
def traces(d):
    prepare();c=load(d);dest=OUT/d
    h=min(256,c.d-64);used=set();results=[]
    for n,seed,scheme in [(n,s,'random') for n in (64,128,256) for s in (100,42,2026)]+[(128,100,k) for k in ('size','joint')]:
        t=sync_time();ids=sample(c,n,seed,scheme);sample_time=sync_time()-t
        used.update(ids.tolist())
        a=trace(c,ids,h)
        results.append(dict(n=n,seed=seed,scheme=scheme,sampling=sample_time,**a))
        check()
    ref=set(results[1]['ids'])
    for a in results:a['overlap_256']=len(set(results[6]['ids'])&set(a['ids']))/len(a['ids'])
    hold=np.random.default_rng(302).choice(np.setdiff1d(c.mapping.cpu().numpy(),list(used)),256,replace=False)
    assert not set(hold)&used
    val=trace(c,gpu(hold),h)
    dump(dest/'TRACE.json',dict(samples=results,validation=val,uuid=check(),time=time.time()))
    print(d,'trace complete')
if __name__=='__main__':traces(sys.argv[1])
