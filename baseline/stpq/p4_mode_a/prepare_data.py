"""Fresh native partition/PCA/GT for each frozen P4 split; untimed setup."""
from .common import *
from .data import data_dir,load_arrays,gpu
from .bench import exclusive
import torch,sys,gc
from baseline.stpq.equal_bit_offline.evaluate import topk
from baseline.stpq.fixed_cuvs_partition.native import Native

def fvecs(path):
 d=int(np.fromfile(path,np.int32,count=1)[0]);n=Path(path).stat().st_size//(4*(d+1));a=np.memmap(path,np.float32,mode='r',shape=(n,d+1));assert (a[:,0].view(np.int32)==d).all();return a[:,1:]

def norm_save(path,a,ids=None):
 n=len(a) if ids is None else len(ids);m=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(n,a.shape[1]));zeros=invalid=0
 for st in range(0,n,8192):
  z=gpu(a[st:st+8192] if ids is None else a[ids[st:st+8192]]);invalid+=int((~torch.isfinite(z)).any(1).sum());zeros+=int((z.square().sum(1)==0).sum());assert invalid==0
  m[st:st+len(z)]=torch.nn.functional.normalize(z,dim=1).cpu().numpy()
 m.flush();return dict(rows=n,zeros=zeros,nonfinite=invalid)

def duplicate_stats(x,q):
 # Full byte equality, with SHA256 as an index. Confirm equality for matching hashes.
 xa=x.cpu().numpy();qa=q.cpu().numpy();qh={}
 for i,row in enumerate(qa):qh.setdefault(hashlib.sha256(row.tobytes()).digest(),[]).append(i)
 counts=np.zeros(len(q),np.int64)
 for row in xa:
  ids=qh.get(hashlib.sha256(row.tobytes()).digest(),[])
  for i in ids:
   if np.array_equal(row,qa[i]):counts[i]+=1
 return counts

@torch.no_grad()
def gt_exact(x,q,k=100):
 out=[];sc=[]
 for st in range(0,len(q),128):
  exclusive();qq=q[st:st+128];bs=torch.empty(len(qq),0,device='cuda');bi=torch.empty_like(bs,dtype=torch.long)
  for j in range(0,len(x),32768):
   z=qq@x[j:j+32768].T;ids=torch.arange(j,min(j+32768,len(x)),device='cuda').expand(len(qq),-1)
   v,i=topk(z,ids,k);bs,bi=topk(torch.cat((bs,v),1),torch.cat((bi,i),1),k)
  out.append(bi.cpu().numpy());sc.append(bs.cpu().numpy())
 return np.concatenate(out),np.concatenate(sc)

@torch.no_grad()
def main():
 ds=sys.argv[1];configure();lock();exclusive();dd=data_dir(ds);dd.mkdir(parents=True,exist_ok=True);dest=OUT/ds;dest.mkdir(exist_ok=True)
 if (dest/'DATA_AUDIT.json').exists():print('Verified completed input checkpoint exists; Context rechecks hashes before use');return
 if ds=='DBPEDIA':assert (OUT/'DBPEDIA_DATA_READY.json').exists()
 elif not (dd/'split_ids.npz').exists():
  if ds=='DEEP256':
   inv=read(ROOT/'V100/stpq/deep256_spectrum_check/run_20261222_01/SOURCE_INVENTORY.json');b=next(v for v in inv['members'] if v['member'].endswith('_base.fvecs'));q=next(v for v in inv['members'] if v['member'].endswith('_query.fvecs'))
   assert sha(b['path'])==b['sha256'] and sha(q['path'])==q['sha256']
   norm_save(dd/'base.npy',fvecs(b['path']));norm_save(dd/'query.npy',fvecs(q['path']));np.savez(dd/'split_ids.npz',base=np.arange(1000000),query=np.arange(1000),separate_source_files=np.array(True))
  else:
   seed=int(ds.removeprefix('LAION_S'));a=np.load(ROOT/'LAION/img_emb_0.npy',mmap_mode='r');assert a.shape==(1000448,512)
   assert sha(ROOT/'LAION/img_emb_0.npy')==lock()['input_source_hashes'][str(ROOT/'LAION/img_emb_0.npy')]
   ids=np.random.Generator(np.random.PCG64(seed)).permutation(len(a));bi,qi=ids[:-10000],ids[-10000:]
   assert not np.intersect1d(bi,qi).size
   norm_save(dd/'base.npy',a,bi);norm_save(dd/'query.npy',a,qi);np.savez(dd/'split_ids.npz',base=bi,query=qi)
 x,q=load_arrays(ds);n,d=x.shape;assert torch.isfinite(x).all() and torch.isfinite(q).all();print('LOADED',ds,n,d,flush=True)
 counts=duplicate_stats(x,q);np.save(dest/'CROSS_SPLIT_DUPLICATE_COUNTS.npy',counts)
 if not (dd/'partition.npz').exists():
  print('NATIVE PARTITION',flush=True);obj=Native(x,2000,True,export=True);c=obj.export_centers;l=obj.export_labels
  assert torch.equal(l.long(),obj.labels().long())
  ss=torch.linspace(0,n-1,2048,device='cuda').long();dist=c.double().square().sum(1)[None]-2*x[ss].double()@c.double().T
  excess=dist.gather(1,l.long()[ss][:,None])[:,0]-dist.min(1).values;assert float(excess.max())<1e-5
  np.savez(dd/'partition.npz',centers=c.cpu().numpy(),labels=l.cpu().numpy())
  dump(dest/'PARTITION.json',dict(source='Native cuVS build export, K2000, 20 iterations, max train512000, native seed137',centers_sha256=ah(c.cpu().numpy()),labels_sha256=ah(l.cpu().numpy()),native_label_equality=True,fp64_assignment_max_excess=float(excess.max())))
  obj.close();del obj,c,l;gc.collect();torch.cuda.empty_cache()
 z=np.load(dd/'partition.npz');c=gpu(z['centers']);l=gpu(z['labels']).long()
 if not (dd/'pca.npz').exists():
  valid=torch.where(x.square().sum(1)>0)[0];sample=np.random.default_rng(100).choice(len(valid),100000,replace=False);sid=valid[gpu(sample).long()];z=(x[sid]-c[l[sid]]).double();cov=z.T@z/len(z);ev,p=torch.linalg.eigh(cov);p=p.flip(1).float();ev=ev.flip(0)
  orth=float((p.double().T@p.double()-torch.eye(d,device='cuda')).abs().max());assert orth<1e-5
  np.savez(dd/'pca.npz',p=p.cpu().numpy(),eigenvalues=ev.cpu().numpy(),sample_ids=sid.cpu().numpy());del z,cov,p;gc.collect();torch.cuda.empty_cache()
 if not (dd/'gt.npz').exists():
  print('EXACT GT',flush=True);ids,scores=gt_exact(x,q);np.savez(dd/'gt.npz',ids=ids,scores=scores)
 g=np.load(dd/'gt.npz');audit=[]
 # Eight full-base FP64 audits, independent of the FP32 GT computation.
 for qi in np.linspace(0,len(q)-1,8,dtype=int):
  ss=q[qi].double()@x.double().T;v,ix=topk(ss[None],torch.arange(n,device='cuda')[None],100)
  ref=gpu(g['ids'][qi]).long();err=float((ss[ref]-gpu(g['scores'][qi]).double()).abs().max())
  audit.append(dict(query=int(qi),top10_overlap=len(set(ix[0,:10].cpu().tolist())&set(g['ids'][qi,:10])),max_fp32_fp64_score_error=err,fp64_top10_ids=ix[0,:10].cpu().tolist()))
 ev=np.load(dd/'pca.npz')['eigenvalues'];widths=sorted(set([d//4,d//2]+[v['stage1_dim'] for v in CONFIGS[ds]]))
 result=dict(dataset=ds,n=n,d=d,nquery=len(q),hashes=dict(base=ah(x.cpu().numpy()),query=ah(q.cpu().numpy()),partition_file=sha(dd/'partition.npz'),pca_file=sha(dd/'pca.npz'),gt_file=sha(dd/'gt.npz'),split_ids=sha(dd/'split_ids.npz')),
  finite=True,zero_base=int((x.square().sum(1)==0).sum()),zero_query=int((q.square().sum(1)==0).sum()),duplicate_queries=int((counts>0).sum()),duplicate_query_rate=float((counts>0).mean()),duplicate_pairs=int(counts.sum()),
  partition='Native cuVS; not previous spherical diagnostic',pca=dict(kind='uncentered residual second moment',seed=100,sample=100000,coverage={str(h):float(ev[:h].sum()/ev.sum()) for h in widths}),
  gt=dict(k=100,metric='normalized FP32 cosine',tie='descending FP32 score, ascending original base ID',fp64_audit=audit,top1_quantiles={str(v):float(np.quantile(g['scores'][:,0],v)) for v in [0,.25,.5,.75,.9,.99,1]}),
  source_id_overlap=0 if ds!='DEEP256' else None,source_id_note='DEEP official distinct files; row IDs are separate namespaces' if ds=='DEEP256' else 'Disjoint split of frozen source-row IDs',finished=time.time(),gpu_uuid=exclusive())
 dump(dest/'DATA_AUDIT.json',result);print('DATA COMPLETE',ds,flush=True)
if __name__=='__main__':main()
