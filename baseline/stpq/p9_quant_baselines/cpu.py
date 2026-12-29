"""Official code adapters. Input-only planning, then timed builds, then held-out measurement."""
from common import *
import ctypes as ct, gc, threading, subprocess
import faiss
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_info
P=ct.c_void_p
def ptr(a):
    assert a.flags.c_contiguous
    return P(a.ctypes.data)
def cpp(name):
    lib=ct.CDLL(str(tmp/(name+'.so')))
    if name=='saq':
        lib.init.restype=P
        lib.test_saq.restype=ct.c_float
        lib.recon.restype=ct.c_double
    else:
        lib.init_m.restype=P
        lib.test_m.restype=ct.c_float
    return lib
def resident():
    return int(open('/proc/self/statm').read().split()[1])*4096
class Monitor:
    def __enter__(self):
        self.initial=self.peak=resident()
        self.done=threading.Event()
        def run():
            while not self.done.wait(.01):self.peak=max(self.peak,resident())
        self.t=threading.Thread(target=run);self.t.start()
        return self
    def __exit__(self,*_):
        self.done.set();self.t.join()
        self.peak=max(self.peak,resident())
def getbase(d):
    info=load('LOCK.json')['inputs'][d]
    path=ROOT/'V100/stpq/p8_5_transfer/run_20261227_01'/d/'INPUT.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==info['input']
    source=json.loads(path.read_text())['input']
    x=np.load(tmp/'db.npy' if d=='DBPEDIA' else source['base'],mmap_mode='r')
    assert digest(x)==info['base_hash']
    z=np.load(Path('/tmp/lwx_p85_20261227_01')/d/'P_1.npz')
    cc=z['centers'];labels=z['labels']
    mapping=np.flatnonzero(np.concatenate([np.any(t!=0,axis=1) for t in np.array_split(x,256)]))
    lab=labels[mapping].astype('i8')
    assert digest(cc)==info['centers'] and digest(lab)==info['labels']
    assert digest(mapping[lab.argsort(kind='stable')])==info['originals']
    return np.array(x) if len(x)==len(mapping) else x[mapping],cc,lab,mapping,info
def saq_inventory(plan,lab,total):
    n=len(lab);d=sum(k for k,b in plan)
    count=np.bincount(lab,minlength=2000)
    padded=((count+31)//32)*32
    align=lambda a:((a+63)//64)*64
    lng=sum(((k*max(0,b-1)//8+15)//16)*16 for k,b in plan)*count
    if len(plan)==1:lng=count*(d*max(0,plan[0][1]-1)//8)
    raw=dict(short=padded*(sum(k//8 for k,b in plan if b)+8*len(plan)),long=lng,
             extra=count*8*len(plan),ids=count*4)
    main={k:int(v.sum()) for k,v in raw.items()}
    return dict(**main,centroids=2000*d*4,rotation=sum(k*k*4 for k,b in plan),
        alignment=sum(int((align(v)-v).sum()) for v in raw.values()),
        route=2000*d*4,variance=d*4,pca=(d*d+d)*4,mapping=8*total if n<total else 0)
def saq_fit(x):
    tr=faiss.PCAMatrix(x.shape[1],x.shape[1]);tr.train(x)
    return tr
def saq_plan(lib,var,k):
    a=np.empty((len(var)//64,2),np.int32)
    count=lib.plan(len(var),ct.c_float(k),ptr(var),ptr(a))
    assert count and int(a[:count,0].sum())==len(var)
    return a[:count].tolist()
def choose(d,x,lab,info):
    file=d+'/SAQ_PLAN.json'
    if (out/file).exists():return load(file)
    t=time.perf_counter();tr=saq_fit(x)
    var=tr.apply(x).var(0)
    lib=cpp('saq');D=x.shape[1];rows=[]
    for j in range(D//64,13*D//64+1):
        bit=j*64/D
        plan=saq_plan(lib,var,bit)
        inv=saq_inventory(plan,lab,info['meta']['n'])
        rows.append(dict(b=bit,segments=plan,bytes=sum(inv.values())))
    best=max((r for r in rows if r['bytes']<=info['bytes']),key=lambda a:(a['bytes'],-a['b']),default=None)
    default=next(r for r in rows if r['b']==8)
    print('SAQ plan',d,best,default)
    save(file,best=best,default=default,grid=rows,variance=digest(var),seconds=time.perf_counter()-t)
    return load(file)
def mrq_fit(x,b):
    mat=PCA(n_components=x.shape[1]).fit(x[:1000000]).components_.T
    state=np.random.RandomState(0)
    rotation=np.linalg.qr(state.randn(b,b).astype('f'))[0].T
    return mat,rotation
def genbin(x,c,lab,rot):
    B=rot.shape[1];cp=c[:,:B]@rot
    # RESQ script/RESQ/resq.py. Chunking bounds the float64 sign product.
    binary=np.empty((len(x),B//64),np.uint64)
    x0=np.empty(len(x),'f');dist=np.empty_like(x0)
    for j in range(0,len(x),32768):
        sh=slice(j,j+32768)
        xh=x[sh,:B];l=lab[sh]
        dist[sh]=np.linalg.norm(xh-c[l,:B],axis=1)
        xp=(xh@rot)-cp[l]
        bits=xp>0
        with np.errstate(invalid='ignore',divide='ignore'):
            z=np.sum(xp*(2*bits-1)/B**.5,axis=1)/np.linalg.norm(xp,axis=1)
        z[~np.isfinite(z)]=.8
        x0[sh]=z
        binary[sh]=np.packbits(bits.reshape(-1,8,8)[:,::-1]).view('u8').reshape(-1,B//64)
    return cp,dist,x0,binary
def mrq_inv(x,lab,b,plus,total):
    n,d=x.shape
    return dict(code=n*b//8,packed=int(((np.bincount(lab)+31)//32).sum())*32*b//8,
        factors=n*16,dist_x0=n*8,ids=n*8,fp32_rerank=n*(d+int(plus))*4,offsets=2000*24,
        projected_centers=2000*b*4,rotation=b*b*4,pca=d*d*4,mean_var=8*d,u=b*4,
        mapping=8*total if total>n else 0)
def train(x,c,lab,m,b,b1,prev):
    lib=cpp('saq' if m.startswith('SAQ') else 'plus' if '+' in m else 'mrq')
    n,d=x.shape
    clk=time.perf_counter
    if m.startswith('SAQ'):
        label=lab.astype('u4')
        if b1:
            tr,var=prev
            obj=P(lib.init(n,d,ct.c_float(b),ptr(var)))
        t=clk()
        if not b1:tr=saq_fit(x)
        t1=clk()
        y=tr.apply(x);cc=tr.apply(c)
        t2=clk()
        if not b1:
            var=y.var(0)
            obj=P(lib.init(n,d,ct.c_float(b),ptr(var)))
        t3=clk()
        lib.build(obj,ptr(y),ptr(cc),ptr(label))
        end=clk()
        stages=dict(pca=t1-t,projection=t2-t1,variance_dp_rotation=t3-t2,construct=end-t3)
        state=(tr,var)
    else:
        if b1:mat,rot,mv=prev
        t=clk()
        if not b1:mat,rot=mrq_fit(x,b)
        t1=clk()
        y=x@mat
        if not b1:mv=np.stack([y[:1000000].mean(0),y[:1000000].var(0)])
        y-=mv[0];cc=c@mat-mv[0]
        t2=clk()
        cp,dist,x0,binary=genbin(y,cc,lab,rot)
        t3=clk()
        obj=P(lib.init_m(n,d,b,*map(ptr,[y,cp,dist,x0,lab,binary,mv])))
        assert obj
        end=clk()
        stages=dict(pca_qr=t1-t,projection_stats=t2-t1,binary=t3-t2,construct_pack_factors=end-t3)
        state=(mat,rot,mv)
    return lib,obj,state,stages,end-t
def query(m,state,q):
    if m.startswith('SAQ'):return state[0].apply(q),None
    mat,rot,mv=state
    y=q@mat-mv[0]
    return y,y[:,:len(rot)]@rot
def check(m,lib,obj,state,q):
    a,b=query(m,state,q[:3])
    e=lib.test_saq(obj,ptr(a)) if b is None else lib.test_m(obj,ptr(a),ptr(b))
    print(m,'native max delta',e)
    assert e==0,e
    return e
def smoke():
    x,c,lab,_,info=getbase(ds[0])
    sel=np.unique(np.r_[np.arange(32768),np.unique(lab,return_index=True)[1]])
    report={}
    for m,b in [('SAQ',8),('MRQ',128),('MRQ+',128)]:
        lib,obj,state,_,_=train(x[sel],c,lab[sel],m,b,False,None)
        report[m]=check(m,lib,obj,state,x[33000:33004])
        lib.drop(obj)
    save('SMOKE_CPU.json',rows=len(sel),max_difference=report,affinity=sorted(os.sched_getaffinity(0)),libraries=threadpool_info())
if __name__=='__main__' and sys.argv[1]=='smoke':smoke()

def evaluate(d,x,c,lab,mapping,m,b,lib,obj,state,info):
    inp=load(d+'/INPUT.json')
    with np.load(tmp/(d+'.npz')) as ex:
        q,g,cl,route,truth=[ex[k] for k in ('q','gt','cl','routed','truth')]
    for key,data in zip(['query','top100','route','routed','truth'],[q,g,cl,route,truth]):assert digest(data)==inp[key]
    L=len(q);n,D=x.shape;total=info['meta']['n']
    cl=cl.astype("i")
    native_err=check(m,lib,obj,state,q)
    y,yr=query(m,state,q)
    a,ids=pairs(L,total)
    assert digest(np.stack([a,ids]))==inp['random']
    u=np.r_[a,np.repeat(np.arange(L),100)];v=np.r_[ids,g.ravel()]
    inverse=np.full(total,-1,'i');inverse[mapping]=np.arange(n)
    v=inverse[v];order=u.argsort(kind='stable');order=order[v[order]>=0]
    counts=np.bincount(lab,minlength=2000);off=np.r_[0,counts.cumsum()].astype('i')
    bylist=lab.argsort(kind='stable').astype('i')
    req=np.zeros((L,2000),'i')
    req[np.arange(L)[:,None],cl]=1
    req[u[order],lab[v[order]]]=1
    ix=v[order];iq=np.r_[0,np.bincount(u[order],minlength=L).cumsum()].astype('i')
    outscore=np.full(len(order),np.nan,'f')
    ranking=np.full((L,256),-1,'i')
    lib.scan(obj,ptr(y),None if yr is None else ptr(yr),L,n,
        *map(ptr,[cl.astype('i',copy=False) if cl.dtype==np.int32 else cl,req,off,bylist,iq,ix,outscore,ranking]))
    assert np.isfinite(outscore).all() and ranking.min()>=0
    est=np.zeros(len(u),'f')
    est[order]=(.5*(1+(q*q).sum(1)[u[order]]-outscore))
    top=mapping[ranking]
    assert not np.any((q*q).sum(1)==0)
    if total!=n:
        # No zero base row can reach the Top256 if the 256th estimated IP stays positive.
        chosen=inverse[top[:,-1]].copy()
        tail=np.full(L,np.nan,'f')
        off2=np.arange(L+1,dtype='i')
        top2=np.empty_like(ranking)
        lib.scan(obj,ptr(y),None if yr is None else ptr(yr),L,n,
                 *map(ptr,[cl,req,off,bylist,off2,chosen,tail,top2]))
        assert np.array_equal(top2,ranking)
        assert np.all(1+(q*q).sum(1)>tail)
    r=retention(g,top,route);stats=errors(est.astype('d')-truth)
    rec=ori=plan=None
    details={}
    if m.startswith('SAQ'):
        tr,var=state;plan=saq_plan(lib,var,b)
        inv=saq_inventory(plan,lab,total)
        observed=np.zeros(6,'u8')
        lib.inspect_saq(obj,ptr(observed))
        assert observed.tolist()==list(inv.values())[:6],(observed,inv)
        cc=tr.apply(c);base=tr.apply(x)
        decoded=np.empty_like(base)
        delta=lib.recon(obj,ptr(base),ptr(cc),ptr(decoded))
        details['factor_max_delta']=delta
        del base
        if delta==0:
            num=den=original=0.
            for j in range(0,n,8192):
                sl=slice(j,j+8192)
                v=x[sl]
                num+=np.sum((tr.reverse_transform(decoded[sl])-v)**2,dtype='d')
                den+=np.sum((v-c[lab[sl]])**2,dtype='d')
                original+=np.sum(v**2,dtype='d')
            rec=num/den;ori=num/original
    else:inv=mrq_inv(x,lab,b,'+' in m,total)
    print('accuracy',d,m,stats['near100'],r[0])
    save(f'{d}/{m}.json',dataset=d,method=m,errors=stats,retention=r,inventory=inv,segments=plan,
         nominal=b,check=native_err,nmse=rec,original=ori,rank_sha=digest(top),**details)

def main(d,only=None):
    assert load('SMOKE_CPU.json')['max_difference']==dict(SAQ=0,MRQ=0,**{'MRQ+':0})
    assert sorted(os.sched_getaffinity(0))==list(range(24))
    x,c,lab,mapping,info=getbase(d)
    pl=choose(d,x,lab,info)
    if only=="plan":return
    config=[('SAQ8',8)]
    if pl['best'] and pl['best']['segments']!=pl['default']['segments']:config.append(('SAQfit',pl['best']['b']))
    config.extend([(f'MRQ{b}',b) for b in info['mrq']]+[('MRQ+',info['mrq'][0])])
    for m,b in config:
        if only and m!=only:continue
        prev=None
        # B2 first so already learned parameters are available for the B1-only runs.
        for window in [2,1]:
            for r in range(6):
                path=f'{d}/{m}_B{window}_{r}.json'
                score=window==2 and r==5 and not (out/d/(m+'.json')).exists()
                if (out/path).exists() and not score:continue
                if window==1 and prev is None:
                    if m.startswith('SAQ'):
                        tr=saq_fit(x);prev=tr,tr.apply(x).var(0)
                    else:
                        mat,rot=mrq_fit(x,b);y=x@mat
                        prev=mat,rot,np.stack([y.mean(0),y.var(0)]);del y
                gc.collect()
                with Monitor() as rss:
                    lib,obj,state,stages,elapsed=train(x,c,lab,m,b,window==1,prev)
                prev=state
                if m.startswith('SAQ'):assert digest(state[1])==pl['variance']
                if not (out/path).exists():
                    print(path,elapsed)
                    save(path,dataset=d,method=m,window=window,trial=r,device='CPU',order=0,seconds=elapsed,stages=stages,
                         rss_peak_mib=rss.peak/2**20,rss_before_mib=rss.initial/2**20)
                if score:evaluate(d,x,c,lab,mapping,m,b,lib,obj,state,info)
                lib.drop(obj)
if __name__=='__main__' and sys.argv[1]!='smoke':main(*sys.argv[1:])
