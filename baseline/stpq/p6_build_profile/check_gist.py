from .worker import *
from baseline.stpq.fixed_cuvs_partition.native import Native as Old

def compare(idx,old,q,mp,z,tc):
 a=native.query(idx,q,mp,z,tc)
 b=native.query(old,q,mp,z,tc)
 v=[]
 for i in torch.where((a!=b).any(1))[0].tolist():
  j=a[i];k=b[i]
  v.append(dict(row=i,ours=j.tolist(),old=k.tolist(),same_set=sorted(j.tolist())==sorted(k.tolist()),same_vectors=torch.equal(inp.x[j],inp.x[k]),score_a=(inp.x[j].double()@q[i].double()).tolist(),score_b=(inp.x[k].double()@q[i].double()).tolist()))
 return v

if __name__=='__main__':
 exclusive();inp=Inputs('GIST');mp,z=maps(inp.x);xx=inp.x[mp];ll=inp.l[mp].to(torch.uint32)
 rows=[]
 for j in range(6):
  exclusive()
  old=Old(xx,2000,False,inp.c,ll)
  for mode in ['A','B','old']:
   idx=Old(xx,2000,False,inp.c,ll) if mode=='old' else native.Native(xx,inp.c,ll,prepare=mode=='A')
   if mode=='A':idx.encode(xx,inp.c);idx.finish()
   d=compare(idx,old,inp.q,mp,z,64)
   rows.append(dict(pair=j,mode=mode,diff=d))
   print(j,mode,len(d),str(d[:1])[:650],flush=True)
   idx.close()
  old.close()
 dump(OUT/'GIST'/'ORDER_DIAGNOSIS.json',rows)
