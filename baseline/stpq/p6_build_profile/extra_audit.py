"""Outside formal windows. Check instrumented codec, host/ID and fresh native replay."""
from .worker import *
from baseline.stpq.fixed_cuvs_partition.native import Native as Old

def main(ds):
 root=OUT/ds
 assert exclusive()==read(root/'ENVIRONMENT_formal.json')['gpu_uuid']
 inp=Inputs(ds)
 assert not (root/'EXTRA_AUDIT.json').exists()
 n=inp.x.norm(dim=1);nz=n>0
 err=float((n[nz]-1).abs().max())
 assert torch.isfinite(n).all()
 if ds=='LAION_S100':
  src=np.load(ROOT/'LAION/img_emb_0.npy',mmap_mode='r')
  ids=np.load(Path(inp.inp['base']).parent/'split_ids.npz')['base']
  from baseline.stpq.p3_template_tradeoff.data import gpu
  for i in range(0,len(ids),8192):
   y=torch.nn.functional.normalize(gpu(src[ids[i:i+8192]]),dim=1)
   assert torch.equal(y.float(),inp.x[i:i+8192])
  dump(root/'NORMALIZATION.json',dict(source=str(src.dtype),normalized_in=str(y.dtype),stored=str(inp.x.dtype),rows=len(ids),fully_replayed=True,id_hash=ah(ids),outside_1e4=int(((n-1).abs()>1e-4).sum())))
 rec=Recorder()
 clear();t=sync();out=operation(inp,'STPQ','C',rec=rec);elapsed=sync()-t
 stages=rec.result();ctx=out['ctx'];idx=out['idx']
 assert torch.equal(ctx.lenc[ctx.order],torch.repeat_interleave(torch.arange(2000,device='cuda'),ctx.offsets.diff()))
 assert all(bool(torch.isfinite(idx[k]).all()) for k in ['head','beta_head','beta_aux'])
 result=validate(inp,'STPQ','C',out,None,True)
 diag=dict(norm_max_abs_error=err,norm_check_1e4='PASS' if err<1e-4 else 'FAIL',seconds=elapsed,stages=stages,partition_times=out['partition_times'],audit=result,gpu_uuid=exclusive())
 del ctx,idx
 release(out)
 mp,z=maps(inp.x);xx=inp.x[mp]
 fresh=Old(xx,2000,False,export=True)
 assert torch.equal(fresh.labels().long(),fresh.export_labels.long())
 a=native.query(fresh,inp.q,mp,z,BUDGET[ds][0])
 c=fresh.export_centers;l=fresh.export_labels;fresh.close()
 replica=native.Native(xx,c,l)
 b=native.query(replica,inp.q,mp,z,BUDGET[ds][0])
 same=torch.equal(a.sort(1).values,b.sort(1).values)
 vectors=torch.equal(inp.x[a],inp.x[b])
 diffs=[dict(row=i,original=a[i].tolist(),replica=b[i].tolist(),identical_vectors=torch.equal(inp.x[a[i]],inp.x[b[i]])) for i in torch.where((a!=b).any(1))[0].tolist()]
 diag.update(native_fresh_replay=dict(centers=ah(c.cpu().numpy()),labels=ah(l.cpu().numpy()),same_top10_sets=same,same_vectors=vectors,diffs=diffs,reordered_rows=len(diffs),native_internal_encode_s=float(fresh.encode_seconds)),status='PASS' if same and vectors else 'REPLAY_MISMATCH')
 replica.close();exclusive()
 dump(root/'EXTRA_AUDIT.json',diag)

if __name__=='__main__':main(os.environ['P6_DATASET'])
