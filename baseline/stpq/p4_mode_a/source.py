"""Shard-at-a-time frozen DBpedia extraction; no index or query timing."""
from .common import *
import gzip,sys,shutil
from concurrent.futures import ThreadPoolExecutor

def main():
 lock();CACHE.mkdir(parents=True,exist_ok=True);dest=CACHE/'DBPEDIA';dest.mkdir(exist_ok=True)
 spec=read(OUT/'DBPEDIA_SOURCE_LOCK.json');rp=OUT/'DBPEDIA_DOWNLOAD.json';done=read(rp) if rp.exists() else []
 path=dest/'source_vectors.npy';m=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype=np.float32,shape=(1000000,1536))
 import pyarrow.parquet as pq
 def fetch(j):
  entry=spec['files'][j];temp=TMP/'download';temp.mkdir(parents=True,exist_ok=True)
  prior=dest/(Path(entry['path']).name+'.part');part=prior if prior.exists() else temp/(Path(entry['path']).name+'.part')
  if not part.exists() or part.stat().st_size!=entry['size']:
   if shutil.disk_usage(part.parent).free<entry['size']+128*2**20:raise RuntimeError('Insufficient disk for bounded shard prefetch')
   direct_mirror=os.environ.get('STPQ_P4_DIRECT_MIRROR')=='1'
   host='https://hf-mirror.com' if direct_mirror else 'https://huggingface.co'
   url=host+'/datasets/'+spec['repo']+'/resolve/'+spec['revision']+'/'+entry['path']
   with (OUT/f'download_shard_{j:02d}.log').open('ab') as f:
    subprocess.run(['curl']+(['--noproxy','*'] if direct_mirror else [])+['--http1.1','-L','--fail','--retry','8','--retry-all-errors','--retry-delay','3','--connect-timeout','30','--max-time','1800','-C','-','-o',str(part),url],stdout=f,stderr=f,check=True)
   dump(OUT/f'download_shard_{j:02d}_transport.json',dict(url=url,direct_connection=direct_mirror,revision=spec['revision'],required_official_sha256=entry['lfs']['oid']))
  return part
 pool=ThreadPoolExecutor(max_workers=3);futures={}
 start=len(done)
 for j in range(start,min(start+3,len(spec['files']))):futures[j]=pool.submit(fetch,j)
 for j in range(start,len(spec['files'])):
  entry=spec['files'][j];st=sum(r['rows'] for r in done);part=futures.pop(j).result()
  assert part.stat().st_size==entry['size'] and sha(part)==entry['lfs']['oid'],'Downloaded shard hash mismatch'
  pf=pq.ParquetFile(part);at=st;ids_path=dest/f'source_ids_{j:02d}.jsonl.gz'
  with gzip.open(ids_path,'wt') as out:
   for batch in pf.iter_batches(batch_size=2048,columns=[spec['source_id'],spec['embedding']]):
    v=np.asarray(batch.column(spec['embedding']).to_pylist(),dtype=np.float32);ids=batch.column(spec['source_id']).to_pylist()
    assert v.shape==(len(ids),1536) and at+len(v)<=len(m)
    m[at:at+len(v)]=v
    for i,sid in enumerate(ids):out.write(json.dumps([at+i,sid],ensure_ascii=False)+'\n')
    at+=len(v)
  m.flush();row=dict(path=entry['path'],sha256=entry['lfs']['oid'],rows=at-st,start_row=st,end_row=at,vector_array_sha256=ah(m[st:at]),source_ids=str(ids_path),source_ids_sha256=sha(ids_path),finished=time.time())
  done.append(row);dump(rp,done);part.unlink();print('EXTRACTED',j,at,flush=True)
  if j+3<len(spec['files']):futures[j+3]=pool.submit(fetch,j+3)
 pool.shutdown(wait=True)
 assert sum(r['rows'] for r in done)==1000000
 rng=np.random.Generator(np.random.PCG64(100));qi=rng.choice(1000000,1000,replace=False);mask=np.ones(1000000,bool);mask[qi]=False;bi=np.flatnonzero(mask)
 np.savez(dest/'split_ids.npz',base=bi,query=qi)
 dump(OUT/'DBPEDIA_DATA_READY.json',dict(source=str(path),sha256=sha(path),shape=list(m.shape),split=str(dest/'split_ids.npz'),split_sha256=sha(dest/'split_ids.npz'),source_revision=spec['revision'],source_rows=1000000,base_rows=999000,query_rows=1000,seed=100,generator='NumPy PCG64',source_ids_files=[r['source_ids'] for r in done],author_query_ids_reproduced=False))
if __name__=='__main__':main()
