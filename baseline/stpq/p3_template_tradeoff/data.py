"""Base-only construction; test arrays are loaded only through explicit test()."""
import importlib.util,sys,time,gc
import torch
from .common import *
from baseline.stpq.equal_bit_offline.common import verified_inputs,archived
from baseline.stpq.equal_bit_offline.quantization import random_orthogonal
from baseline.stpq.equal_bit_p06.codec import encode,decode,dot,coordinates
from baseline.stpq.p2a_validation.allocator import resident
from baseline.stpq.fixed_cuvs_partition.ours import route

def gpu(a):return torch.as_tensor(np.array(a),device='cuda')
def inventory(idx):
 seen=set();out={}
 for k,t in idx.items():
  if isinstance(t,torch.Tensor):
   s=t.untyped_storage();key=(s.data_ptr(),s.nbytes())
   if key not in seen:out[k]=s.nbytes();seen.add(key)
 return out
class Context:
 def __init__(self,ds):
  self.ds=ds;self.dest=OUT/'inputs'/os.environ.get('STPQ_P3_WORKER_NAME','initial_shared')/ds;self.dest.mkdir(parents=True,exist_ok=True);self.hashes={};lock()
  if ds in PRIMARY:
   from baseline.stpq.pure_quant_comparison.common import partition
   root=ROOT/'.cache/e2e_final'/('stage2_text/input' if ds=='COHERE' else 'stage2_local/input')/ds
   bp=root/'base.npy';c,l,ph=partition(ds);self.hashes.update(ph)
   self.meta=read(ROOT/'V100/stpq/p2a_validation/SPECTRA_ONLY.json')[ds]
   pp=ROOT/'.cache/stpq/equal_bit_offline'/ds/'pca.npz'
  elif ds=='OPENAI':
   root=ROOT/'.cache/e2e_final/stage1/OPENAI';bp=root/'base.npy';z=np.load(root/'partition.npz');c,l=z['centers'],z['labels'];pp=root/'pca.npz'
  else:
   root=ROOT/'.cache/stpq/decoupled_v2';bp=root/'DEEP_base.npy';z=np.load(root/'DEEP_partition.npz');c,l=z['centers'],z['labels'];pp=ROOT/'.cache/stpq/p1_method_validation'/ds/'pca.npz'
  override=os.environ.get('STPQ_P3_PARTITION_OVERRIDE')
  if override:
   pp=Path(override);part=np.load(pp);c,l=part['centers'],part['labels']
  a=np.load(bp,mmap_mode='r');self.hashes.update(base_path=str(bp),base_sha256=ah(a),centers_sha256=ah(c),labels_sha256=ah(l))
  if ds in PRIMARY:
   ref=read(ROOT/'V100/stpq/fixed_cuvs_partition_ablation/partition'/ds/'RESULT.json')['input_manifest'];assert self.hashes['base_sha256']==ref['base_sha256']
  self.x=gpu(a);self.c=gpu(c);self.labels=gpu(l).long();self.n,self.d=self.x.shape
  self.mapping=torch.where(self.x.square().sum(1)>0)[0];self.zeros=torch.where(self.x.square().sum(1)==0)[0];self.lenc=self.labels[self.mapping]
  self.inverse=torch.full((self.n,),-1,device='cuda',dtype=torch.long);self.inverse[self.mapping]=torch.arange(len(self.mapping),device='cuda')
  self.order=torch.argsort(self.lenc,stable=True);counts=torch.bincount(self.lenc,minlength=len(c));self.offsets=torch.cat((torch.zeros(1,device='cuda',dtype=torch.long),counts.cumsum(0))).int()
  self.sorted_inverse=torch.empty_like(self.order);self.sorted_inverse[self.order]=torch.arange(len(self.order),device='cuda')
  assert pp.exists(), 'Frozen PCA must exist; regeneration prohibited'
  z=np.load(pp);self.p=gpu(z['p']);self.ev=z['eigenvalues'] if 'eigenvalues' in z else z['ev'];self.hashes.update(pca_path=str(pp),pca_sha256=sha(pp))
  if ds not in PRIMARY:self.meta=dict(n=self.n,nonzero_n=len(self.mapping),nclusters=len(c),eigenvalues=self.ev.tolist(),alignment=32)
  elif override:self.meta=dict(self.meta,eigenvalues=self.ev.tolist(),nclusters=len(c))
  self.cr=torch.empty(len(self.mapping),device='cuda',dtype=torch.float64)
  for st in range(0,len(self.mapping),16384):
   ids=self.mapping[st:st+16384];cc=self.c[self.labels[ids]];self.cr[st:st+len(ids)]=(cc.double()*(self.x[ids]-cc).double()).sum(1)
  self.q=torch.empty((0,self.d),device='cuda');self.eval_ids=np.random.default_rng(100).choice(len(self.mapping),10000,replace=False)
  dump(self.dest/'BASE_INPUTS.json',self.hashes)
 def progress(self,stage,**kw):print(self.ds,stage,kw,flush=True)
 def test(self):
  if self.ds in PRIMARY:
   arrays,c,l,self.pairs,h=verified_inputs(self.ds);self.q=gpu(arrays[1]);self.gt=np.array(arrays[2])[:,:10];self.hashes.update(h)
  else:
   if self.ds=='OPENAI':root=ROOT/'.cache/e2e_final/stage1/OPENAI';q=np.load(root/'test.npy');g=np.load(root/'test_gt.npz');gt=g['ids']
   else:root=ROOT/'.cache/stpq/decoupled_v2';q=np.load(root/'DEEP_query.npy');gt=np.load(root/'DEEP_ID_gt.npy')
   self.q=gpu(q);self.gt=gt[:,:10];g100=exact_gt(self,self.q)
   rng=np.random.default_rng(100);self.pairs=dict(gt=g100,random_query=rng.integers(0,len(q),100000),random_db=rng.integers(0,self.n,100000))
   self.hashes.update(query_sha256=ah(q),gt_sha256=ah(gt),pairs_gt_sha256=ah(g100))
  if os.environ.get('STPQ_P3_PARTITION_OVERRIDE'):
   self.hashes.update(centers_sha256=ah(self.c.cpu().numpy()),labels_sha256=ah(self.labels.cpu().numpy()),partition_override=os.environ['STPQ_P3_PARTITION_OVERRIDE'])
  dump(self.dest/'TEST_INPUTS.json',dict(**self.hashes,read_time=time.time(),experiment_lock_sha256=sha(OUT/'EXPERIMENT_LOCK.json')))
 @torch.no_grad()
 def materialize(self,config,rotation=True):
  start=sync_time();cols=[];reps=[];lo=0;n=len(self.mapping)
  for width,bits in zip(config['dims'],config['bits']):
   col=self.p[:,lo:lo+width].clone();lo+=width
   if width and bits not in (0,16) and rotation:col=col@random_orthogonal(width,'cuda')
   cols.append(col)
   if width==0 or bits==0:reps.append(None);continue
   raw=torch.empty((n,width),device='cuda')
   for st in range(0,n,16384):
    ids=self.mapping[st:st+16384];raw[st:st+len(ids)]=(self.x[ids]-self.c[self.labels[ids]])@col
   reps.append(raw.half() if bits==16 else encode(raw,bits)[0]);del raw
  p=torch.cat(cols,1);orth=float((p.double().T@p.double()-torch.eye(self.d,device='cuda')).abs().max());assert orth<1e-5
  h=config['stage1_dim'];head=torch.empty((n,h),device='cuda',dtype=torch.float16);pos=0
  for w,rep in zip(config['dims'][:config['active_segments']],reps):
   for st in range(0,n,16384):head[st:st+16384,pos:pos+w]=decode(rep,slice(st,st+16384)).half()
   pos+=w
  cp=[self.c.double()@col.double() for col in cols];ch=self.c.double()@p[:,:h].double();bh=torch.empty(n,device='cuda',dtype=torch.float16);bt=torch.empty_like(bh)
  for st in range(0,n,8192):
   sl=slice(st,min(n,st+8192));ll=self.lenc[sl];v=self.cr[sl].clone()
   for j,rep in enumerate(reps):
    if rep is None:continue
    if isinstance(rep,torch.Tensor):v-=(cp[j][ll]*rep[sl].double()).sum(1)
    else:v-=(cp[j][ll]*coordinates(rep,sl).double()).sum(1)*rep['scale'][sl].double()
   bt[sl]=v.half();bh[sl]=(self.cr[sl]-(ch[ll]*head[sl].double()).sum(1)).half()
  rep=dict(cols=cols,reps=reps,head=head,bh=bh,bt=bt,bd=(bt.float()-bh.float()).half(),p=p,orthogonality=orth,pstar_sha256=ah(p.cpu().numpy()),build_s=sync_time()-start)
  return rep
 def index(self,config,rep,mode=0,backend='packed'):
  o=self.order;rr=rep['reps'];n=len(o)
  idx=dict(centers=self.c,center_norms=self.c.square().sum(1),p=rep['p'],dh=config['stage1_dim'],offsets=self.offsets,originals=o.int(),mapping=self.mapping,zeros=self.zeros,beta_head=rep['bh'][o].contiguous(),beta_aux=(rep['bd'] if mode==0 else rep['bt'])[o].contiguous(),backend=backend)
  empty=lambda:torch.empty((n,0),dtype=torch.uint8,device='cuda')
  if config['bits'][0]==16:
   idx['head']=rep['head'][o].contiguous()
   idx.update(mid=rr[1]['code'][o].contiguous(),scale_mid=rr[1]['scale'][o].contiguous())
   idx.update(far=empty() if rr[2] is None else rr[2]['code'][o].contiguous(),scale_far=idx['scale_mid'] if rr[2] is None else rr[2]['scale'][o].contiguous())
  else:
   idx.update(code0=rr[0]['code'][o].contiguous(),scale0=rr[0]['scale'][o].contiguous(),d0=config['dims'][0],b0=config['bits'][0],b1=8)
   if config['active_segments']==2:
    idx.update(mid=rr[1]['code'][o].contiguous(),scale_mid=rr[1]['scale'][o].contiguous(),far=rr[2]['code'][o].contiguous(),scale_far=rr[2]['scale'][o].contiguous(),bf=7)
   else:
    idx.update(mid=empty(),scale_mid=idx['scale0'],far=empty() if rr[1] is None else rr[1]['code'][o].contiguous(),scale_far=idx['scale0'] if rr[1] is None else rr[1]['scale'][o].contiguous(),bf=4)
  expected=n*(sum((w*b+7)//8 for w,b in zip(config['dims'],config['bits']))+4*sum(w>0 and b not in (0,16) for w,b in zip(config['dims'],config['bits']))+4+4)+len(self.mapping)*8+len(self.zeros)*8+(len(self.c)+1)*4+len(self.c)*self.d*4+len(self.c)*4+self.d*self.d*4
  assert sum(inventory(idx).values())==expected,(inventory(idx),expected)
  return idx

@torch.no_grad()
def exact_gt(ctx,q,exclude=None,k=100):
 from baseline.stpq.equal_bit_offline.evaluate import topk
 out=[]
 for st in range(0,len(q),128):
  qq=q[st:st+128];bs=torch.empty((len(qq),0),device='cuda');bi=torch.empty_like(bs,dtype=torch.long)
  for j in range(0,ctx.n,32768):
   xx=ctx.x[j:j+32768];s=qq@xx.T;ids=torch.arange(j,j+len(xx),device='cuda').expand(len(qq),-1)
   if exclude is not None:s.masked_fill_(ids==exclude[st:st+len(qq),None],-torch.inf)
   vs,ix=s.topk(k,dim=1);ii=ids.gather(1,ix);bs,bi=topk(torch.cat((bs,vs),1),torch.cat((bi,ii),1),k)
  out.append(bi.cpu().numpy())
 return np.concatenate(out)
