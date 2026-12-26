from .engine import *
def nnls(x,y):
    w=np.zeros(x.shape[1]);diag=(x*x).sum(0)
    for _ in range(2000):
        for k,a in enumerate(x.T):w[k]=max(0,w[k]+a@(y-x@w)/diag[k])
    return w,np.linalg.norm(x@w-y)
def run():
    u=check()
    old.extension();api.extension('fp16')
    start=sync_time();coeff={};micro=[];shapes_test=[]
    for d in range(32,1473,32):
        x=torch.randn((2048,d),device='cuda');flag=torch.zeros(1,device='cuda',dtype=torch.int32)
        for b in (8,4):
            code=torch.empty((len(x),d*b//8),device='cuda',dtype=torch.uint8)
            sc=torch.empty(len(x),device='cuda')
            v.cuda.run(x,b,code,sc,flag)
            if b==8:w=code.float()-127.5
            else:w=torch.stack([code&15,code>>4],2).flatten(1).float()-7.5
            assert not flag.item() and torch.isfinite(sc).all()
            coeff[f'{b}/{d}']=float((x-w*sc[:,None]).square().sum()/x.square().sum())
            assert (sc-(x*w).sum(1)/w.square().sum(1)).abs().max()<1e-5
            shapes_test.append([d,b,v.cuda.resource(d,b,1)])
    t=sync_time();rng=np.random.default_rng(100)
    for j in range(72):
        d=int(rng.choice([256,512,768,960,1536]));s=shapes(d)[int(rng.integers(len(shapes(d))))]
        h,m,f=s;tc=int(rng.choice([8,32,64,96,128,256]));l=int(rng.choice([16,32]));r=min(tc*l,int(rng.choice([32,64,128,256])))
        b=int(rng.choice([1000,10000]));size=int(rng.choice([128,256,500]));n=size*2000
        z=lambda *p,dt=torch.float32:torch.zeros(p,device='cuda',dtype=dt)
        q=torch.randn(b,d,device='cuda')
        c=torch.nn.functional.normalize(torch.randn(2000,d,device='cuda'))
        idx=dict(p=torch.eye(d,device='cuda'),dh=h,centers=c,center_norms=c.square().sum(1),mapping=torch.arange(n,device='cuda'),zeros=z(0,dt=torch.long),originals=torch.arange(n,device='cuda',dtype=torch.int32),offsets=torch.arange(2001,device='cuda',dtype=torch.int32)*size,
        head=torch.randn(n,h,device='cuda',dtype=torch.half),mid=z(n,m,dt=torch.uint8),far=z(n,f//2,dt=torch.uint8),scale_mid=z(n),scale_far=z(n),beta_head=z(n,dt=torch.half),beta_aux=z(n,dt=torch.half))
        def query():return api.search(idx,q,tc,r,l)
        query();times=[]
        for _ in range(3):
            a=sync_time();query();times.append(sync_time()-a)
        micro.append(dict(s=s,batch=b,C=tc,R=r,L=l,cluster_size=size,times=times,x=features(s,b,d,tc,r,l,size*tc,b*tc/2000)))
        del idx
    w,res=nnls(np.array([x['x'] for x in micro]),np.array([np.median(x['times']) for x in micro]))
    check();seal('DEVICE_MODEL',dict(uuid=u,coeff=coeff,weights=w,nnls_residual=res,calibration_s=t-start,hardware_s=sync_time()-t,micro=micro,resources=shapes_test))
if __name__=='__main__':run()
