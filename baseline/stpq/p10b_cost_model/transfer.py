"""Optional B3. No new hardware measurements without explicit authorization."""
import argparse,time
from .measure import state,choose,key
from .selection import select
from .core import *

def design():
    # Read shapes, never reference timings in the calibration target.
    data=read(P7/'DEVICE_MODEL.json')['micro']
    return [{k:r[k] for k in ('batch','s','C','R','L','cluster_size','x')} for r in data]

def calibrate():
    import torch
    from baseline.stpq.p7_auto_split.common import sync_time,configure
    from baseline.stpq.p4_mode_a import api
    if torch.cuda.device_count()!=1:raise RuntimeError('isolate one device by UUID')
    cap='.'.join(map(str,torch.cuda.get_device_capability()))
    os.environ['TORCH_CUDA_ARCH_LIST']=cap
    configure()
    api.extension('fp16')
    def measure(r):
        b=r['batch'];h,m,t=r['s'];D=h+m+t;size=r['cluster_size'];n=size*2000
        z=lambda *shape,dtype=torch.float32:torch.zeros(shape,device='cuda',dtype=dtype)
        q=torch.randn(b,D,device='cuda')
        c=torch.nn.functional.normalize(torch.randn(2000,D,device='cuda'))
        idx=dict(p=torch.eye(D,device='cuda'),dh=h,centers=c,center_norms=c.square().sum(1),
                 mapping=torch.arange(n,device='cuda'),zeros=z(0,dtype=torch.long),
                 originals=torch.arange(n,device='cuda',dtype=torch.int32),
                 offsets=torch.arange(2001,device='cuda',dtype=torch.int32)*size,
                 head=torch.randn(n,h,device='cuda',dtype=torch.half),mid=z(n,m,dtype=torch.uint8),
                 far=z(n,t//2,dtype=torch.uint8),scale_mid=z(n),scale_far=z(n),
                 beta_head=z(n,dtype=torch.half),beta_aux=z(n,dtype=torch.half))
        def run():return api.search(idx,q,r['C'],r['R'],r['L'])
        run();times=[]
        for _ in range(3):
            start=sync_time();run();times.append(sync_time()-start)
        return dict(**r,times=times)
    data=design();start=sync_time()
    micro=[measure(r) for r in data]
    fit_start=sync_time();cm=fit(micro)['CM-11']
    return dict(micro=micro,model=cm,seconds=sync_time()-start,fit_s=sync_time()-fit_start,
                hardware=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch=torch.__version__,arch=cap)

def evaluate(data,calibration=None):
    models={'direct':locked('MODELS')['CM-11']}
    if calibration:
        assert design()==[{k:r[k] for k in design()[0]} for r in calibration['micro']]
        models['refit']=fit(calibration['micro'])['CM-11']
    out=[]
    for d in DS:
        z=state(d)
        grid={tuple(x['s']):x for x in z['metrics']}
        replay=[dict(x,s=tuple(x['s'])) for x in z['replay']]
        actual={(tuple(x['s']),x['C'],x['R']):x for x in data if x['dataset']==d}
        if not actual:continue
        assert all(x['batch']==z['batch'] and x['L']==z['L'] and x['state']==z['state'] for x in actual.values())
        expected={(tuple(s),C,R) for s in z['pool'] for C in z['C'] for R in z['R'] if C*z['L']>=R}
        assert expected.issubset(actual)
        oracle=choose(z,list(actual.values()))['oracle']
        y=np.array([actual[key(x)]['median'] for x in replay])
        for name,m in models.items():
            est=np.array([predict(x['x'],m) for x in replay])
            pick=select({'targets':GOALS[d],'L':z['L']},grid,replay,{'CM-11':m},'CM-11')
            for j,r in enumerate(pick['points']):
                a=actual[pick['s'],r['C'],r['R']]
                ref=min((x['median'] for k,x in actual.items() if k[0]==oracle and x['recall']>=r['target']),default=None)
                ok=a['recall']>=r['target']
                out.append(dict(dataset=d,model=name,target=r['target'],shape=pick['s'],C=r['C'],R=r['R'],
                     median_APE_pct=100*np.median(abs(est/y-1)),p90_APE_pct=100*np.percentile(abs(est/y-1),90),
                     rho=rho(y,est),recall=a['recall'],passed=ok,qps=a['batch']/a['median'],
                     own_pool_oracle=oracle,discovery_retention=ref/a['median'] if ref and ok else None))
    if not out:raise ValueError('no eligible device data')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['calibrate','evaluate'])
    p.add_argument('--grid',type=Path);p.add_argument('--calibration',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    data=calibrate() if a.command=='calibrate' else evaluate(read(a.grid),read(a.calibration) if a.calibration else None)
    with a.out.open('x') as f:f.write(packed(data))
