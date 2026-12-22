"""Resume a slow source transfer using validated HTTP byte ranges."""
from .common import *
from concurrent.futures import ThreadPoolExecutor
import shutil,signal
def main():
 # Stop only the two specifically recorded download/continuation processes.
 for fn,module in [('CONTINUATION_PROCESS.json','deep256_spectrum_check.finish')]:
  pid=read(OUT/fn)['pid'];p=Path('/proc')/str(pid)/'cmdline'
  if p.exists() and module.encode() in p.read_bytes():os.kill(pid,signal.SIGTERM)
 parent=read(OUT/'PREPARE_PROCESS.json')['pid']
 children=subprocess.check_output(['ps','--ppid',str(parent),'-o','pid='],text=True).split()
 stopped=[]
 for s in children:
  pid=int(s);cp=Path('/proc')/s/'cmdline'
  if cp.exists() and b'curl' in cp.read_bytes() and str(CACHE/'deep1M.tar.gz.part').encode() in cp.read_bytes():
   os.kill(pid,signal.SIGTERM);stopped.append(pid)
 time.sleep(2)
 prefix=CACHE/'deep1M.tar.gz.part';start=prefix.stat().st_size;total=1237118624
 assert 0<start<total
 spans=[(start+(total-start)*i//4,start+(total-start)*(i+1)//4-1) for i in range(4)]
 dump(OUT/'DOWNLOAD_RECOVERY.json',dict(reason='Single connection slowed; preserve prefix and use four HTTP206 ranges',stopped_own_curl_pids=stopped,prefix_bytes=start,total_bytes=total,ranges=spans,started=time.time()))
 def get(pair):
  lo,hi=pair;dest=CACHE/f'range_{lo}_{hi}.part';headers=OUT/f'HTTP_RANGE_{lo}.headers'
  cmd=['curl','-fL','--retry','3','--connect-timeout','30','--max-time','600','--range',f'{lo}-{hi}','-D',str(headers),'-o',str(dest),'-w','%{http_code}',URL]
  r=subprocess.run(cmd,capture_output=True,text=True)
  (OUT/f'range_{lo}.log').write_text(r.stderr+'\nHTTP '+r.stdout+'\n')
  assert r.returncode==0 and r.stdout.strip()=='206',(pair,r.returncode,r.stdout)
  assert dest.stat().st_size==hi-lo+1
  assert f'content-range: bytes {lo}-{hi}/{total}' in headers.read_text().lower()
  print('RANGE COMPLETE',lo,hi,flush=True);return dest
 with ThreadPoolExecutor(max_workers=4) as pool:parts=list(pool.map(get,spans))
 target=CACHE/'deep1M.tar.gz.assembling'
 with target.open('xb') as out:
  for f in [prefix]+parts:
   with f.open('rb') as src:shutil.copyfileobj(src,out,8<<20)
 assert target.stat().st_size==total;target.rename(CACHE/'deep1M.tar.gz')
 print('ASSEMBLED',total,flush=True)
 subprocess.run([str(PY),'-m','baseline.stpq.deep256_spectrum_check.prepare'],cwd=ROOT,check=True)
 subprocess.run([str(PY),'-m','baseline.stpq.deep256_spectrum_check.finish'],cwd=ROOT,check=True)
if __name__=='__main__':main()
