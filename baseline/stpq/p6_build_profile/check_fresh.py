"""GIST, repeated export/replay diagnostic only, no performance samples."""
from .worker import *
from baseline.stpq.fixed_cuvs_partition.native import Native as Old
def main():
 exclusive();inp=Inputs('GIST');mp,z=maps(inp.x);xx=inp.x[mp]
 rows=[]
 for trial in range(6):
  exclusive()
  fresh=Old(xx,2000,False,export=True)
  assert torch.equal(fresh.labels().long(),fresh.export_labels.long())
  a=native.query(fresh,inp.q,mp,z,64)
  c=fresh.export_centers;l=fresh.export_labels;fresh.close()
  for name in ['old','new']:
   idx=Old(xx,2000,False,c,l) if name=='old' else native.Native(xx,c,l)
   b=native.query(idx,inp.q,mp,z,64)
   diffs=[]
   for i in torch.where((a!=b).any(1))[0].tolist():
    j=a[i];k=b[i]
    diffs.append(dict(row=i,original=j.tolist(),replay=k.tolist(),same_set=torch.equal(j.sort().values,k.sort().values),same_vectors=torch.equal(inp.x[j],inp.x[k]),max_ip_delta=float(((inp.x[j]-inp.x[k]).double()@inp.q[i].double()).abs().max())))
   rows.append(dict(trial=trial,replay=name,labels_sha=ah(l.cpu().numpy()),diffs=diffs));idx.close()
  dump(OUT/'GIST/FRESH_COMPARISONS.json',rows)
if __name__=='__main__':main()
