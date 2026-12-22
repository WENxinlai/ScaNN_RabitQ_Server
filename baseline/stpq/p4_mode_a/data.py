"""P4 input context; historical encoding methods reused without historical writes."""
from .common import *
import torch
from baseline.stpq.p3_template_tradeoff.data import Context as HistoricalContext,inventory,gpu

def data_dir(ds):return CACHE/'DBPEDIA' if ds=='DBPEDIA' else TMP/ds

def load_arrays(ds):
 d=data_dir(ds)
 if ds=='DBPEDIA':
  raw=np.load(d/'source_vectors.npy',mmap_mode='r');ids=np.load(d/'split_ids.npz');x=gpu(raw[ids['base']]);q=gpu(raw[ids['query']])
  x=torch.nn.functional.normalize(x,dim=1);q=torch.nn.functional.normalize(q,dim=1)
 else:x=gpu(np.load(d/'base.npy',mmap_mode='r'));q=gpu(np.load(d/'query.npy',mmap_mode='r'))
 return x,q

class Context(HistoricalContext):
 def __init__(self,ds):
  lock();self.ds=ds;self.dest=OUT/ds;self.dest.mkdir(exist_ok=True);dd=data_dir(ds)
  self.x,self.q=load_arrays(ds);self.n,self.d=self.x.shape
  a=np.load(dd/'partition.npz');self.c=gpu(a['centers']);self.labels=gpu(a['labels']).long()
  p=np.load(dd/'pca.npz');self.p=gpu(p['p']);self.ev=p['eigenvalues']
  self.mapping=torch.where(self.x.square().sum(1)>0)[0];self.zeros=torch.where(self.x.square().sum(1)==0)[0];self.lenc=self.labels[self.mapping]
  self.inverse=torch.full((self.n,),-1,device='cuda',dtype=torch.long);self.inverse[self.mapping]=torch.arange(len(self.mapping),device='cuda')
  self.order=torch.argsort(self.lenc,stable=True);counts=torch.bincount(self.lenc,minlength=len(self.c));self.offsets=torch.cat((torch.zeros(1,device='cuda',dtype=torch.long),counts.cumsum(0))).int()
  self.sorted_inverse=torch.empty_like(self.order);self.sorted_inverse[self.order]=torch.arange(len(self.order),device='cuda')
  self.cr=torch.empty(len(self.mapping),device='cuda',dtype=torch.float64)
  for st in range(0,len(self.mapping),4096):
   ids=self.mapping[st:st+4096];cc=self.c[self.labels[ids]];self.cr[st:st+len(ids)]=(cc.double()*(self.x[ids]-cc).double()).sum(1)
  self.eval_ids=np.random.default_rng(100).choice(len(self.mapping),10000,replace=False)
  g=np.load(dd/'gt.npz');self.gt=g['ids'][:,:10];rng=np.random.default_rng(100)
  self.pairs=dict(gt=g['ids'],random_db=rng.integers(0,self.n,100000),random_query=rng.integers(0,len(self.q),100000))
  self.meta=dict(n=self.n,nonzero_n=len(self.mapping),nclusters=len(self.c),eigenvalues=self.ev.tolist())
  self.hashes=read(self.dest/'DATA_AUDIT.json')['hashes']
  assert ah(self.x.cpu().numpy())==self.hashes['base'] and ah(self.q.cpu().numpy())==self.hashes['query']
  assert sha(dd/'partition.npz')==self.hashes['partition_file'] and sha(dd/'pca.npz')==self.hashes['pca_file'] and sha(dd/'gt.npz')==self.hashes['gt_file']
 def test(self):return None
