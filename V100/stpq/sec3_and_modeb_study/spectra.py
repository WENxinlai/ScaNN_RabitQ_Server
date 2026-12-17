import argparse
import os
import numpy as np
import torch
from .common import *

def nonzero_ids(base):
    ids=[];invalid=0
    for st in range(0,len(base),4096):
        a=np.asarray(base[st:st+4096],dtype=np.float32)
        finite=np.isfinite(a).all(1);good=finite & (np.square(a).sum(1)>0)
        invalid+=int((~finite).sum());ids.append(np.flatnonzero(good)+st)
    return np.concatenate(ids),invalid

@torch.no_grad()
def cluster(x,k=2000):
    k=min(k,len(x));init=np.random.default_rng(100).choice(len(x),k,replace=False)
    c=x[init].clone();labels=torch.empty(len(x),device=x.device,dtype=torch.long)
    for iteration in range(20):
        for st in range(0,len(x),4096):labels[st:st+4096]=(x[st:st+4096]@c.T).argmax(1)
        sums=torch.zeros_like(c);sums.index_add_(0,labels,x)
        norms=sums.norm(dim=1,keepdim=True);c=torch.where(norms>0,sums/norms.clamp_min(1e-30),c)
    for st in range(0,len(x),4096):labels[st:st+4096]=(x[st:st+4096]@c.T).argmax(1)
    return c,labels

def points(ev):
    cumulative=np.cumsum(ev)/np.sum(ev);d=len(ev)
    def at(n):return dict(dimension=int(n),dimension_fraction=float(n/d),cumulative_fraction=float(cumulative[n-1]))
    return dict(eigenvalues=ev.tolist(),cumulative=cumulative.tolist(),
        fraction_nodes=[dict(requested_fraction=f,**at(min(d,int(np.ceil(f*d))))) for f in [.1,.2,.25,.3,.4,.5,.6,.75,.9,1.]],
        aligned32_nodes=[at(n) for n in sorted(set(range(32,d+1,32))|{d})])

@torch.no_grad()
def run(ds):
    configure();spec=next(r for r in json.loads((OUT/'DATASET_INVENTORY.json').read_text())['selected_datasets'] if r['dataset']==ds)
    base=load_base(spec['path']);valid,invalid=nonzero_ids(base)
    sample=np.random.default_rng(100).choice(valid,min(100000,len(valid)),replace=False)
    x=torch.from_numpy(np.array(base[sample],dtype=np.float32)).cuda()
    if ds in DATASETS:
        c,l,provenance=sphere_partition(ds)
        manifest=json.loads((INPUT[ds]/'MANIFEST.json').read_text())
        actual=array_sha(base);assert actual==manifest['base_sha256']
        cn=torch.from_numpy(c).cuda();ln=torch.from_numpy(l[sample].astype(np.int64)).cuda()
        partition_type='archived_spherical_full_base'
    else:
        x=torch.nn.functional.normalize(x,dim=1)
        cn,ln=cluster(x);provenance=dict(k=len(cn),n_iters=20,seed=100,train_n=len(x),partition_type='new_spherical_sample',
            centers_sha256=array_sha(cn.cpu().numpy()),labels_sha256=array_sha(ln.cpu().numpy()))
        actual=file_sha(spec['path']);partition_type='fresh_spherical_sample'
    residual=(x-cn[ln]).double();mean=residual.mean(0);second=residual.T@residual/len(residual)
    covariance=second-mean[:,None]*mean[None,:]
    ev=torch.linalg.eigvalsh(covariance).flip(0).cpu().numpy();en=torch.linalg.eigvalsh(second).flip(0).cpu().numpy()
    assert np.min(ev)>-1e-9 and np.min(en)>-1e-9 and np.isfinite(ev).all()
    ev=ev.clip(0);en=en.clip(0)
    dest=OUT/'spectra';dest.mkdir(exist_ok=True);(CACHE/'spectra').mkdir(parents=True,exist_ok=True)
    np.save(CACHE/'spectra'/f'{ds}_sample_ids.npy',sample)
    row=dict(**spec,status='complete',valid_n=len(valid),nonfinite_rows=invalid,excluded_zero_rows=len(base)-len(valid)-invalid,
        n_sample=len(sample),sample_sha256=array_sha(sample),source_sha256=actual,source_hash_kind='array_bytes' if ds in DATASETS else 'file_bytes',
        partition_type=partition_type,partition_provenance=provenance,normalization='existing frozen FP32' if ds in DATASETS else 'FP32 L2 on sampled base vectors',
        residual_mean_vector_squared_norm=float(mean.square().sum()),residual_mean_squared_norm=float(second.trace()),residual_mean_norm=float(residual.norm(dim=1).mean()),
        centered_variance=points(ev),uncentered_energy=points(en),queries_read=False)
    dump(dest/f'{ds}.json',row);print(ds,'complete; half-dim variance',ev[:len(ev)//2].sum()/ev.sum(),flush=True)

if __name__=='__main__':
    os.sched_setaffinity(0,set(range(16,24)));p=argparse.ArgumentParser();p.add_argument('dataset');run(p.parse_args().dataset)
