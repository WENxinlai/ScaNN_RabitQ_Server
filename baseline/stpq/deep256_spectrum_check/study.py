"""Base-only diagnostic spectra, not retrieval or performance evaluation."""
from .common import *
import torch,csv

def exclusive():
 import pynvml as nv
 nv.nvmlInit();u=os.environ['CUDA_VISIBLE_DEVICES'];h=nv.nvmlDeviceGetHandleByUUID(u)
 other=[p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(h) if p.pid!=os.getpid()]
 assert not other,('Foreign GPU processes; stopping only this worker',other)

def describe(ev):
 ev=np.asarray(ev,dtype=np.float64);assert np.isfinite(ev).all() and ev.min()>-1e-9
 ev=np.maximum(ev,0);assert ev.sum()>0
 c=np.cumsum(ev)/ev.sum();d=len(ev)
 return dict(eigenvalues=ev.tolist(),trace=float(ev.sum()),cumulative=c.tolist(),
  fractions={str(f):float(c[min(d,int(np.ceil(d*f)))-1]) for f in [.1,.2,.25,.3,.4,.5,.6,.75,.9,1.]},
  aligned32={str(h):float(c[h-1]) for h in range(32,d+1,32)},
  widths={str(t):int(np.searchsorted(c,t)+1) for t in [.7,.9,.95,.99]})

def moments(x):
 z=x.double();mu=z.mean(0);second=z.T@z/len(z);cov=second-mu[:,None]*mu[None,:]
 cov=(cov+cov.T)/2;second=(second+second.T)/2
 e=torch.linalg.eigvalsh(cov).flip(0).cpu().numpy();m=torch.linalg.eigvalsh(second).flip(0).cpu().numpy()
 assert abs(e.sum()-float(cov.trace()))<1e-7*max(1,float(cov.trace()))
 return dict(centered=describe(e),uncentered=describe(m),mean_squared_norm=float(mu.square().sum()))

def spherical(x):
 ids=np.random.default_rng(100).choice(len(x),2000,replace=False);c=x[ids].clone()
 lab=torch.empty(len(x),device='cuda',dtype=torch.long)
 for it in range(20):
  exclusive()
  for st in range(0,len(x),2048):lab[st:st+2048]=(x[st:st+2048]@c.T).argmax(1)
  s=torch.zeros_like(c);s.index_add_(0,lab,x);norm=s.norm(dim=1,keepdim=True)
  c=torch.where(norm>0,s/norm.clamp_min(1e-30),c)
 for st in range(0,len(x),2048):lab[st:st+2048]=(x[st:st+2048]@c.T).argmax(1)
 assert float((c.norm(dim=1)-1).abs().max())<1e-5
 return c,lab,ids

def sources(include_deep=True):
 first=[]
 if include_deep:
  inventory=read(OUT/'SOURCE_INVENTORY.json');candidates=[r for r in inventory['members'] if r.get('dimension')==256 and r.get('rows')==1000000 and 'base' in r['member'].lower()]
  assert len(candidates)==1,inventory['members']
  first=[('DEEP256',Path(candidates[0]['path']),'CUHK GQR deep1M, paper-linked source')]
 return first+[
  ('DEEP96',ROOT/'.cache/stpq/decoupled_v2/DEEP_base.npy','ANN-Benchmarks deep-image-96-angular; frozen normalized 1M subset'),
  ('LAION_IMAGE',ROOT/'.cache/e2e_final/stage2_local/input/LAION/base.npy','Frozen normalized image base, 990448 rows; same-modality query split'),
  ('LAION_TEXT',ROOT/'LAION/text_emb_0.npy','Raw text embeddings; spectral analysis only, no query/GT split'),
  ('OPENAI_ARXIV',ROOT/'.cache/e2e_final/stage1/OPENAI/base.npy','Frozen normalized ArXiv OpenAI-v2 base; NOT SAQ DBpedia/OpenAI-3-large')]

@torch.no_grad()
def main():
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--existing-only',action='store_true');args=parser.parse_args()
 torch.set_num_threads(4);torch.manual_seed(100)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
 assert sha(OUT/'EXPERIMENT_LOCK.json')==(OUT/'EXPERIMENT_LOCK.sha256').read_text().strip()
 exclusive();torch.cuda.init()
 dump(OUT/f'ENVIRONMENT_{os.getpid()}.json',dict(gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],gpu_name=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,pid=os.getpid(),started=time.time(),performance_timing=False))
 selected=sources(include_deep=not args.existing_only)
 for name,path,provenance in selected:
  dest=OUT/(name+'.json')
  if dest.exists():
   assert read(dest)['file_sha256']==sha(path)
   continue
  print('START',name,flush=True);exclusive()
  if path.suffix=='.fvecs':
   d=int(np.fromfile(path,np.int32,count=1)[0]);n=path.stat().st_size//(4*(d+1))
   raw=np.memmap(path,np.float32,mode='r',shape=(n,d+1));assert (raw[:,0].view(np.int32)==d).all();a=raw[:,1:]
  else:a=np.load(path,mmap_mode='r',allow_pickle=False);n,d=a.shape
  ids=[];zeros=0;invalid=0;norm_sum=0.;norm_min=float('inf');norm_max=0.
  for st in range(0,n,4096):
   block=np.asarray(a[st:st+4096],dtype=np.float64);finite=np.isfinite(block).all(1);norm=np.linalg.norm(block,axis=1)
   invalid+=int((~finite).sum());zeros+=int((finite&(norm==0)).sum());valid=finite&(norm>0)
   ids.append(np.flatnonzero(valid)+st)
   if valid.any():
    ns=norm[valid];norm_sum+=float(ns.sum());norm_min=min(norm_min,float(ns.min()));norm_max=max(norm_max,float(ns.max()))
  assert invalid==0,(name,invalid)
  valid=np.concatenate(ids);sample=np.random.default_rng(100).choice(valid,min(100000,len(valid)),replace=False)
  x=torch.as_tensor(np.array(a[sample],dtype=np.float32),device='cuda')
  original=moments(x);x=torch.nn.functional.normalize(x,dim=1);normalized=moments(x)
  c,l,init=spherical(x);r=x-c[l];residual=moments(r)
  cp=CACHE/(name+'_diagnostic_partition.npz');np.savez(cp,centers=c.cpu().numpy(),labels=l.cpu().numpy(),sample_ids=sample,initial_sample_positions=init)
  result=dict(dataset=name,source=str(path),source_description=provenance,file_sha256=sha(path),rows=int(n),dimension=int(d),
   valid_rows=len(valid),zero_rows=zeros,nonfinite_rows=invalid,source_norm=dict(mean=norm_sum/len(valid),minimum=norm_min,maximum=norm_max),
   sample_count=len(sample),sample_sha256=ah(sample),partition=dict(type='Fresh diagnostic sample-only spherical KMeans',k=2000,iterations=20,seed=100,file=str(cp),sha256=sha(cp),centers_sha256=ah(c.cpu().numpy()),labels_sha256=ah(l.cpu().numpy())),
   source_vector=original,normalized_vector=normalized,normalized_spherical_residual=residual,
   queries_used=False,GT_used=False,quantization_measured=False,recall_measured=False,qps_measured=False,finished=time.time())
  dump(dest,result);print('DONE',name,'raw25',original['centered']['fractions']['0.25'],'residual25',residual['centered']['fractions']['0.25'],flush=True)
  del x,c,l,r;torch.cuda.empty_cache()
 exclusive();dump(OUT/('EXISTING_COMPLETE.json' if args.existing_only else 'COMPLETE.json'),dict(finished=time.time(),datasets=[n for n,p,s in selected],status='SPECTRA_COMPLETE'))
if __name__=='__main__':main()
