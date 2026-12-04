"""Prepare newly authorized GIST/Deep ID controls with ordinary torch GPU KMeans."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'.cache/stpq/decoupled_v2/deps'))
import h5py
from decoupled_v2 import ROOT,CACHE,OUT,normalized
from offline_feasibility import dump,sha

@torch.no_grad()
def main(ds):
    torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
    CACHE.mkdir(parents=True,exist_ok=True)
    out=OUT/(ds+'_ID');out.mkdir(parents=True,exist_ok=True)
    path=CACHE/'downloads'/('gist.hdf5' if ds=='GIST' else 'deep.hdf5')
    with h5py.File(path,'r') as f:
        assert len(f['train'])>=1000000
        x=normalized(f['train'][:1000000]);q=normalized(f['test'][:10000])
        source=dict(train_shape=list(f['train'].shape),test_shape=list(f['test'].shape),attrs={k:str(v) for k,v in f.attrs.items()})
    np.save(CACHE/f'{ds}_base.npy',x);np.save(CACHE/f'{ds}_query.npy',q)
    gx=torch.from_numpy(x).cuda();rng=np.random.default_rng(100);sample=rng.choice(len(x),100000,replace=False)
    train=gx[sample];initial=rng.choice(len(train),2000,replace=False);c=train[initial].clone()
    def assign(z):
        labels=[];cn=(c*c).sum(1)
        for st in range(0,len(z),4096):
            labels.append(((z[st:st+4096]*z[st:st+4096]).sum(1)[:,None]+cn[None]-2*(z[st:st+4096]@c.T)).argmin(1))
        return torch.cat(labels)
    t=time.monotonic();shifts=[]
    for it in range(20):
        lab=assign(train);sums=torch.zeros_like(c);sums.index_add_(0,lab,train)
        cnt=torch.bincount(lab,minlength=2000);new=torch.where(cnt[:,None]>0,sums/cnt.clamp_min(1)[:,None],c)
        shifts.append(float((c-new).norm()));c=new
        dump(out/'PREPARE_PROGRESS.json',dict(iteration=it+1,elapsed_s=time.monotonic()-t))
    labels=assign(gx);torch.cuda.synchronize()
    cn=c.cpu().numpy();ln=labels.cpu().numpy()
    np.savez(CACHE/f'{ds}_partition.npz',centers=cn,labels=ln)
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    manifest=dict(dataset=ds,source=str(path),source_url='https://ann-benchmarks.com/'+('gist-960-euclidean.hdf5' if ds=='GIST' else 'deep-image-96-angular.hdf5'),source_sha256=h.hexdigest(),source_metadata=source,
                  base_rows=[0,1000000],query_rows=[0,len(q)],dimension=x.shape[1],normalized=True,metric='cosine',
                  partition='ordinary GPU PyTorch KMeans, independent engineering reference',K=2000,seed=100,training_samples=100000,iterations=20,
                  empty_cluster='keep previous center',full_final_assignment=True,training_sample_sha256=sha(sample),initial_ids_sha256=sha(sample[initial]),
                  base_sha256=sha(x),query_sha256=sha(q),centers_sha256=sha(cn),labels_sha256=sha(ln),shifts=shifts,partition_wall_s=time.monotonic()-t,
                  timing_note='preparation observation only; not a formal build benchmark; FP32 atomic sums may vary')
    dump(CACHE/f'{ds}_manifest.json',manifest);dump(out/'PREPARE.json',manifest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['GIST','DEEP'],required=True);main(p.parse_args().dataset)
