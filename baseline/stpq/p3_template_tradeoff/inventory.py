"""Read-only supplementary data availability, without synthesizing test splits."""
from .common import *

def main():
 rows=[]
 roots=[ROOT/'LAION',ROOT/'.cache/e2e_final',ROOT/'.cache/stpq']
 files=[]
 for root in roots:
  if root.exists():
   for p in root.rglob('*'):
    if p.is_file() and p.suffix in ('.npy','.npz','.json','.fbin','.ibin'):
     name=str(p).lower()
     if any(k in name for k in ['laion_text','laion-text','laiontext','text_emb','/openai/','/deep']):files.append(p)
 for p in sorted(set(files)):
  row=dict(path=str(p),size=p.stat().st_size)
  if p.suffix=='.npy':
   try:
    a=np.load(p,mmap_mode='r');row.update(shape=list(a.shape),dtype=str(a.dtype))
   except Exception as e:row['error']=repr(e)
  rows.append(row)
 dump(OUT/'SUPPLEMENTARY_DATA_INVENTORY.json',dict(files=rows,
  LAION_TEXT='Only base embedding file and spectral artifacts found unless an independent query/GT pair appears in file list. No new split constructed.',
  scope='Existing LAION and project cache roots; no download; NPY headers only'))
 write_csv(OUT/'SUPPLEMENTARY_DATA_INVENTORY.csv',rows)
 print('files',len(rows))

if __name__=='__main__':main()
