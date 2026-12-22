"""Separate base-only loader; formal test loading requires all selection locks."""
from .common import *
import torch
from baseline.stpq.p3_template_tradeoff.data import Context as HistoricalContext,inventory,gpu
class Context(HistoricalContext):
 def __init__(self,ds,selector=False):
  self.ds=ds;self.dest=OUT/ds;self.dest.mkdir(exist_ok=True)
  source=OUT/'SELECTOR_INPUTS.json';assert sha(source)==(OUT/'SELECTOR_INPUTS.sha256').read_text().strip()
  self.inp=read(source)['inputs'][ds];inp=self.inp;self.meta=inp['meta'];self.access=[]
  self.selector=selector
  self.x=gpu(self.load(inp['base'],mmap_mode='r')) if ds!='DBPEDIA' else None
  if ds=='DBPEDIA':
   raw=self.load(inp['base'],mmap_mode='r');ids=self.load(inp['base_ids']);assert ah(ids)==inp['base_ids_hash']
   self.x=torch.empty((len(ids),raw.shape[1]),device='cuda')
   for st in range(0,len(ids),32768):self.x[st:st+32768]=torch.nn.functional.normalize(gpu(raw[ids[st:st+32768]]),dim=1)
  assert ah(self.x.cpu().numpy())==inp['base_hash']
  assert sha(inp['partition'])==inp['partition_sha256'] and sha(inp['pca'])==inp['pca_sha256']
  with self.load(inp['partition']) as z:
   if 'centers_hash' in inp:assert ah(z['centers'])==inp['centers_hash'] and ah(z['labels'])==inp['labels_hash']
   self.c=gpu(z['centers']);self.labels=gpu(z['labels']).long()
  with self.load(inp['pca']) as z:self.p=gpu(z['p']);self.ev=z['eigenvalues'].copy()
  self.n,self.d=self.x.shape
  self.mapping=torch.where(self.x.square().sum(1)>0)[0];self.zeros=torch.where(self.x.square().sum(1)==0)[0];self.lenc=self.labels[self.mapping]
  self.inverse=torch.full((self.n,),-1,device='cuda',dtype=torch.long);self.inverse[self.mapping]=torch.arange(len(self.mapping),device='cuda')
  self.order=torch.argsort(self.lenc,stable=True);counts=torch.bincount(self.lenc,minlength=len(self.c));self.offsets=torch.cat((torch.zeros(1,device='cuda',dtype=torch.long),counts.cumsum(0))).int()
  self.sorted_inverse=torch.empty_like(self.order);self.sorted_inverse[self.order]=torch.arange(len(self.order),device='cuda')
  self.originals=self.mapping[self.order];self.offset_cpu=self.offsets.cpu().numpy();self.cr=None
  self.eval_ids=np.random.default_rng(100).choice(len(self.mapping),10000,replace=False)
  self.q=torch.empty((0,self.d),device='cuda');self.hashes=inp
  assert len(self.mapping)==self.meta['nonzero_n']
 def load(self,path,**kwargs):
  p=str(Path(path).resolve());allowed={str(Path(v).resolve()) for k,v in self.inp.items() if k in ['base','partition','pca','base_ids']}
  assert p in allowed,'Base-only loader denied '+p
  self.access.append(dict(path=p,time=time.time(),purpose='base-only'));return np.load(path,**kwargs)
 def prepare_cr(self):
  self.cr=torch.empty(len(self.mapping),device='cuda',dtype=torch.float64)
  for st in range(0,len(self.mapping),16384):
   ids=self.mapping[st:st+16384];c=self.c[self.labels[ids]];self.cr[st:st+len(ids)]=(c.double()*(self.x[ids]-c).double()).sum(1)
 def materialize(self,*args,**kwargs):
  if self.cr is None:self.prepare_cr()
  return super().materialize(*args,**kwargs)
 def test(self):
  assert not self.selector
  all_lock=OUT/'ALL_SELECTIONS_LOCK.json';assert all_lock.exists() and sha(all_lock)==(OUT/'ALL_SELECTIONS_LOCK.sha256').read_text().strip()
  if self.ds in ['COHERE','GIST']:
   from baseline.stpq.equal_bit_offline.common import verified_inputs
   arrays,_,_,self.pairs,h=verified_inputs(self.ds);self.q=gpu(arrays[1]);self.gt=np.array(arrays[2])[:,:10]
   assert np.array_equal(self.gt,np.array(self.pairs['gt'])[:,:10])
  else:
   from baseline.stpq.p4_mode_a.data import data_dir
   folder=data_dir(self.ds)
   if self.ds=='DBPEDIA':
    raw=np.load(folder/'source_vectors.npy',mmap_mode='r')
    with np.load(folder/'split_ids.npz') as z:ids=z['query']
    self.q=torch.nn.functional.normalize(gpu(raw[ids]),dim=1)
   else:self.q=gpu(np.load(folder/'query.npy',mmap_mode='r'))
   with np.load(folder/'gt.npz') as z:gt=z['ids']
   self.gt=gt[:,:10];rng=np.random.default_rng(100)
   self.pairs=dict(gt=gt,random_db=rng.integers(0,self.n,100000),random_query=rng.integers(0,len(self.q),100000))
   old=read(P4/self.ds/'DATA_AUDIT.json')['hashes'];assert ah(self.q.cpu().numpy())==old['query'];assert sha(folder/'gt.npz')==old['gt_file']
  dump(self.dest/'FORMAL_INPUT_AUDIT.json',dict(first_formal_read=time.time(),all_selections_lock_sha256=sha(all_lock),query_hash=ah(self.q.cpu().numpy()),gt_hash=ah(self.gt),nquery=len(self.q)))
