import os, json, time, sys, hashlib, pathlib, numpy as np
from pathlib import Path
ROOT=Path('/home/lwx')
out=ROOT/'V100/stpq/p9_quant_baselines/run_20261228_01'
tmp=Path(os.environ['T'])
ds=['DEEP256','GIST','COHERE','DBPEDIA']
def save(path,**kw):
    path=out/path
    path.parent.mkdir(exist_ok=True,parents=True)
    with open(str(path)+'.tmp','w') as fp:json.dump(kw,fp,indent=2,allow_nan=False,default=lambda x:x.item())
    os.replace(str(path)+'.tmp',path)
def load(path):return json.loads((out/path).read_text())
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).view('u1')).hexdigest()
def metrics(x):
    a=x.astype('d'); b=np.abs(a)
    return dict(n=a.size,rmse=np.sqrt((a*a).mean()),bias=a.mean(),mae=b.mean(),p95=np.quantile(b,.95),p99=np.quantile(b,.99))
def pairs(q,n):
    rng=np.random.default_rng(100)
    return rng.integers(q,size=100000),rng.integers(n,size=100000)
def retention(gt,rank,routed):
    hits=(gt[:,:10,None]==rank[:,None,:]).any(axis=2)
    if not (hits<=routed).all():raise ValueError('candidate outside common routing')
    res=[]
    for k in [32,64,128,256]:
        a=(gt[:,:10,None]==rank[:,None,:k]).any(2)
        final=(gt[:,:10,None]==rank[:,None,:10]).any(2)
        res.append(dict(R=k,route=routed.mean(),retained=a.mean(),conditional=a.sum()/routed.sum(),
                        top10=final.mean(),hits=int(a.sum())))
    return res
def errors(e):
    a=e[100000:].reshape(-1,100)
    assert np.isfinite(e).all()
    return dict(random=metrics(e[:100000]),near10=metrics(a[:,:10]),near100=metrics(a))
