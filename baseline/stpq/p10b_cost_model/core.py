"""P10-B. All fit inputs come from P7 synthetic workloads."""
from pathlib import Path
import csv,json,hashlib,math,os
from collections import defaultdict
import numpy as np
CODE=Path(__file__).resolve().parent
ROOT=CODE.parents[2]
V=ROOT/'V100/stpq'
P7=V/'p7_auto_split/run_20261223_01'
H=V/'p7_5_auto_split/run_20261226_01'
A4=V/'p10a_projection_reuse/run_20261229_01'
P95=V/'p9_5_single_budget/run_20261229_01'
P85=V/'p8_5_transfer/run_20261227_01'
OUT=V/'p10b_cost_model/run_20270102_01'
DS=['DEEP256','DBPEDIA','COHERE','GIST']
GOALS=dict(DEEP256=[.95,.97],DBPEDIA=[.95,.97],COHERE=[.96517],GIST=[.912])
MODELS={'CM-1':[4],'CM-5':[0,4,6,8,9],'CM-11':list(range(11))}
COLS=['constant','transform','route','probe','scan','local','merge','rank','mid','far','reuse']
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def write(k,data):
    p=OUT/(k+'.csv')
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in data for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(data)
    tmp.replace(p)
def packed(o):
    return json.dumps(o,default=lambda x:x.tolist(),sort_keys=True,allow_nan=False,indent=1)+'\n'
def seal(k,x):
    p=OUT/(k+'.json');p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():
        assert locked(k)==json.loads(packed(x)),k
        return
    tmp=p.with_suffix('.tmp');tmp.write_text(packed(x));tmp.replace(p)
    p.with_suffix('.sha256').write_text(sha(p)+'\n')
def locked(k):
    p=OUT/(k+'.json')
    assert sha(p)==p.with_suffix('.sha256').read_text().strip(),p
    return read(p)
def features(s,b,C,R,L,M,u):
    h,m,t=s;d=sum(s)
    return [1,b*d*d/1e9,b*d*2000/1e9,b*C/1e6,b*M*h/1e9,b*M*L/1e9,
            b*C*L/1e6,b*R*math.log2(C)/1e6,b*R*m/1e9,b*R*t/1e9,b*M*h/1e9/max(1,u)]
def fit(micro):
    from baseline.stpq.p7_auto_split.micro import nnls
    X=np.array([r['x'] for r in micro])
    y=np.array([np.median(r['times']) for r in micro])
    models={}
    for name,ix in MODELS.items():
        w,e=nnls(X[:,ix].copy(),y)
        w11=np.zeros(11);w11[ix]=w
        models[name]=dict(columns=ix,weights=w11.tolist(),residual=e,rank=int(np.linalg.matrix_rank(X[:,ix])))
    return models
def predict(x,model):
    return max(float(np.dot(model['weights'],x)),1e-10)
def ranks(v):
    _,idx,n=np.unique(np.asarray(v),return_inverse=True,return_counts=True)
    return (np.cumsum(n)-(n-1)/2)[idx]
def rho(x,y):
    if len(set(x))<2 or len(set(y))<2:return None
    return float(np.corrcoef(ranks(x),ranks(y))[0,1])
def audit_fit():
    from baseline.stpq.p7_auto_split.common import shapes
    z=read(P7/'DEVICE_MODEL.json')
    assert sha(P7/'DEVICE_MODEL.json')==(P7/'DEVICE_MODEL.sha256').read_text().strip()
    frozen=read(CODE.parent/'p9_5_single_budget/model.json')
    assert z['weights']==frozen['weights'] and z['coeff']==frozen['coeff']
    rng=np.random.default_rng(100)
    for r in z['micro']:
        pick=lambda a:int(rng.choice(a))
        D=pick([256,512,768,960,1536]);s=shapes(D)[int(rng.integers(len(shapes(D))))]
        C=pick([8,32,64,96,128,256]);L=pick([16,32]);R=min(C*L,pick([32,64,128,256]))
        b=pick([1000,10000]);n=pick([128,256,500])
        assert (s,b,C,R,L,n)==(tuple(r['s']),r['batch'],r['C'],r['R'],r['L'],r['cluster_size'])
        assert len(r['times'])==3 and features(s,b,C,R,L,C*n,b*C/2000)==r['x']
    assert len(z['micro'])==72
    m=fit(z['micro'])
    assert m['CM-11']['weights']==z['weights'] and m['CM-11']['residual']==z['nnls_residual']
    seal('MODELS',m)
    X=np.array([r['x'] for r in z['micro']])
    corr=np.corrcoef(X[:,1:].T)
    write('FEATURE_CORRELATION',[dict(a=COLS[i],b=COLS[j],pearson=corr[i-1,j-1]) for i in range(1,11) for j in range(i+1,11)])
    print(m)
if __name__=='__main__':audit_fit()
