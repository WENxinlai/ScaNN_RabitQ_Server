"""Re-run B in full. Keep original partial warm-up and unusable timings intact."""
from .worker import *
from baseline.stpq.fixed_cuvs_partition.native import Native as Old

def main():
 ds='GIST';root=OUT/ds
 assert exclusive()==read(root/'ENVIRONMENT_formal.json')['gpu_uuid']
 assert all(d['same_set'] and d['same_vectors'] for i in read(root/'ORDER_DIAGNOSIS.json') for d in i['diff'])
 inp=Inputs(ds);path=root/'REPAIRED_B.json'
 rows=read(path) if path.exists() else []
 for trial in range(-1,5):
  for order,method in enumerate(['STPQ','cuVS individual'] if trial%2==0 else ['cuVS individual','STPQ']):
   if any(r['trial']==trial and r['method']==method for r in rows):continue
   exclusive();clear()
   t=sync();out=operation(inp,method,'B');seconds=sync()-t;exclusive()
   audit=validate(inp,method,'B',out,None,reference=trial==-1 and method=='STPQ')
   if method!='STPQ':
    mp,z=out['mp'],out['zeros'];old=Old(inp.x[mp],2000,False,inp.c,inp.l[mp].to(torch.uint32))
    a,b=[native.query(i,inp.q,mp,z,64) for i in (out['idx'],old)]
    assert torch.equal(a.sort(1).values,b.sort(1).values) and torch.equal(inp.x[a],inp.x[b])
    audit.update(equivalent_unchanged_path=True,different_order_rows=int((a!=b).any(1).sum()),canonical_ids_sha=ah(a.sort(1).values.cpu().numpy()))
    old.close()
   rows.append(dict(dataset=ds,window='B',method=method,trial=trial,order=order,seconds=seconds,vectors_per_second=len(inp.x)/seconds,gpu_uuid=exclusive(),time=time.time(),**audit))
   dump(path,rows);print(trial,method,seconds,flush=True);release(out)
 dump(root/'RECOVERY.json',dict(status='PASS',excluded='initial B: interrupted warm-up',replacement=path.name,records=len(rows)))
 run(ds,'profile')

if __name__=='__main__':main()
