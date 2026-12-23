from .common import *
import torch
from baseline.stpq.p3_template_tradeoff.data import Context as HistoricalContext,inventory
def gpu(x):return torch.from_numpy(np.array(x)).cuda()
class Inputs:
 def __init__(self,ds):
  self.ds=ds;self.inp=read(OUT/'EXPERIMENT_LOCK.json')['inputs'][ds];i=self.inp
  if ds=='DBPEDIA':
   raw=np.load(i['base'],mmap_mode='r');ids=np.load(i['base_ids']);assert ah(ids)==i['base_ids_hash']
   self.x=torch.empty((len(ids),raw.shape[1]),device='cuda')
   for s in range(0,len(ids),32768):self.x[s:s+32768]=torch.nn.functional.normalize(gpu(raw[ids[s:s+32768]]),dim=1)
  else:self.x=gpu(np.load(i['base'],mmap_mode='r'))
  assert ah(self.x.cpu().numpy())==i['base_hash']
  assert sha(i['partition'])==i['partition_sha256'];z=np.load(i['partition']);self.c=gpu(z['centers']);self.l=gpu(z['labels']).long()
  assert sha(i['pca'])==i['pca_sha256'];self.p=gpu(np.load(i['pca'])['p'])
  if ds in ['GIST','COHERE']:
   root=ROOT/'.cache/e2e_final'/('stage2_local' if ds=='GIST' else 'stage2_text')/'input'/ds;self.q=gpu(np.load(root/'query.npy',mmap_mode='r')[:32])
  else:
   root=Path(i['partition']).parent
   if ds=='DBPEDIA':
    with np.load(root/'split_ids.npz') as z:qids=z['query'][:32]
    self.q=torch.nn.functional.normalize(gpu(raw[qids]),dim=1)
   else:self.q=gpu(np.load(root/'query.npy',mmap_mode='r')[:32])
  dump(OUT/ds/'INPUT_AUDIT.json',dict(base_hash=i['base_hash'],partition_sha=sha(i['partition']),pca_sha=sha(i['pca']),q32_sha=ah(self.q.cpu().numpy()),shape=list(self.x.shape),zero_rows=int((self.x.square().sum(1)==0).sum()),normalized=True))
def maps(x):
 nz=x.square().sum(1)>0;return torch.where(nz)[0],torch.where(~nz)[0]
class Context(HistoricalContext):
 def __init__(self,x,c,l,p=None):
  self.x=x;self.c=c;self.labels=l;self.p=p;self.n,self.d=x.shape
  self.mapping,self.zeros=maps(x);self.lenc=l[self.mapping]
  self.order=torch.argsort(self.lenc,stable=True);ct=torch.bincount(self.lenc,minlength=len(c));self.offsets=torch.cat((torch.zeros(1,device='cuda',dtype=torch.long),ct.cumsum(0))).int();self.cr=None
 def prepare_cr(self):
  self.cr=torch.empty(len(self.mapping),device='cuda',dtype=torch.float64)
  for s in range(0,len(self.mapping),16384):
   ids=self.mapping[s:s+16384];c=self.c[self.labels[ids]];self.cr[s:s+len(ids)]=(c.double()*(self.x[ids]-c).double()).sum(1)
def query(idx,q,ds):
 from baseline.stpq.p4_mode_a import api as p4
 from baseline.stpq.p1_method_validation import api as p1
 return (p1 if ds in ['GIST','COHERE'] else p4).search(idx,q,*BUDGET[ds],2 if ds=='GIST' else 0)[0]
def tensor_hashes(idx):return {k:ah(v.cpu().numpy()) for k,v in idx.items() if isinstance(v,torch.Tensor)}
