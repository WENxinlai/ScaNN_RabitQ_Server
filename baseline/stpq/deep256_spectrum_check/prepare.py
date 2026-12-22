"""Download the paper-linked archive; inspect metadata without evaluating queries."""
from .common import *
import tarfile,struct,shutil
def main():
 OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
 lock=OUT/'EXPERIMENT_LOCK.json'
 if not lock.exists():
  dump(lock,dict(created=time.time(),start_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
   scope='User selected data and spectra only; no Recall/RMSE/QPS, no new quantization',url=URL,
   samples=100000,seed=100,diagnostic_partition=dict(method='spherical kmeans on the same 100K base sample',k=2000,iterations=20),
   spectra=['raw centered covariance','L2-normalized centered covariance','normalized spherical residual centered covariance','normalized spherical residual uncentered second moment'],
   comparison=['DEEP256','DEEP96','LAION_IMAGE','LAION_TEXT','OPENAI_ARXIV'],
   validation='No query or GT values used in spectra; archive members hashed and shapes inventoried only',
   caution='OpenAI-ArXiv is not the DBpedia OpenAI dataset in SAQ; residual partition differs from frozen native cuVS experiments'))
  (OUT/'EXPERIMENT_LOCK.sha256').write_text(sha(lock)+'\n')
  status=subprocess.check_output(['git','status','--porcelain=v1','-uno'],text=True)
  names=subprocess.check_output(['git','ls-files','-z'],text=True).split('\0')
  protected={p:sha(ROOT/p) for p in names if p and (p.startswith(('baseline/stpq/','V100/stpq/')) or p in ['scann_indexing.py','gemini_quantize.py','integration_copy.py','PROJECT_MEMORY.md','HANDOFF_STATE.md'])}
  dump(OUT/'START_STATE.json',dict(status=status,protected=protected))
 archive=CACHE/'deep1M.tar.gz'
 if not archive.exists():
  partial=CACHE/'deep1M.tar.gz.part'
  subprocess.run(['curl','-fL','--retry','3','--connect-timeout','30','--max-time','1800','-C','-','-o',str(partial),URL],check=True)
  partial.rename(archive)
 subprocess.run(['gzip','-t',str(archive)],check=True)
 members=[]
 with tarfile.open(archive,'r:gz') as tf:
  total=0
  for item in tf:
   if not item.isfile():continue
   total+=item.size
   assert total<5*2**30,'Unexpected archive expansion'
   name=Path(item.name);assert not name.is_absolute() and '..' not in name.parts
   dest=CACHE/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True)
   if not dest.exists():
    with tf.extractfile(item) as src,dest.open('xb') as dst:shutil.copyfileobj(src,dst,8<<20)
   assert dest.stat().st_size==item.size
   row=dict(member=item.name,path=str(dest),bytes=item.size,sha256=sha(dest))
   if dest.suffix in ['.fvecs','.ivecs']:
    with dest.open('rb') as f:dim=struct.unpack('<i',f.read(4))[0]
    assert dim>0 and item.size%(4*(dim+1))==0
    row.update(rows=item.size//(4*(dim+1)),dimension=dim)
   members.append(row)
 dump(OUT/'SOURCE_INVENTORY.json',dict(url=URL,archive_path=str(archive),archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),gzip_crc_verified=True,members=members))
 print(json.dumps(members,indent=2),flush=True)
if __name__=='__main__':main()
