from baseline.stpq.p7_auto_split import model as old7
from .common import *
from baseline.stpq.p7_auto_split.engine import gpu,torch,Context,init,encode,old,api,native,inventory
from baseline.stpq.p6_build_profile.instrument import Peak
def prepare():
    check();old.extension();api.extension('fp16')
def load(d,guard=True,only_base=False):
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
    if only_base:
        dump(OUT/d/"ACCESS_fresh.json",dict(pid=os.getpid(),files=sorted(reads),time=time.time()))
        return x,inp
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
