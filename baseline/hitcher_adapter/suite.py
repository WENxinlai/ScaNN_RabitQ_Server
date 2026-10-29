"""Serial T2I 1M grid with persistent Hitcher index and process monitoring."""
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
from common import ROOT,NPROBES,ini,read_fbin,sha,write,quality,timing,source_hashes,check_sources
PY=ROOT/'.conda/envs/TCR/bin/python'
BIN=ROOT/'.cache/similarity_join_20261029/check_build/hitcher_formal'

def gpu_processes(uuid):
 text=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True)
 out=[]
 for line in text.splitlines():
  s=[v.strip() for v in line.split(',')]
  if s and s[0]==uuid:out.append(dict(pid=int(s[1]),memory_mib=int(s[2]) if s[2].isdigit() else None))
 return out

def wait_free(uuid, seconds, path):
 if not gpu_processes(uuid):return
 start=time.monotonic();stable=0
 while time.monotonic()-start<seconds:
  processes=gpu_processes(uuid);stable=stable+1 if not processes else 0
  write(path,dict(status='waiting_for_exclusive_gpu',gpu_uuid=uuid,processes=processes,waited_s=time.monotonic()-start))
  if stable>=2:
   write(path,dict(status='gpu_available',gpu_uuid=uuid));return
  time.sleep(15)
 raise RuntimeError('GPU occupied; exclusive window unavailable')

def main():
 p=argparse.ArgumentParser();p.add_argument('--gpu',required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--approved',action='store_true');p.add_argument('--resume-from',type=Path);p.add_argument('--wait-seconds',type=int,default=0);a=p.parse_args();assert a.approved,'Needs explicit grid approval'
 a.cache=a.cache.resolve();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
 assert not (a.output/'STATUS.json').exists(),'Use a new output directory; no overwrite'
 check=json.loads((a.output.parent/'bridge_check/CORRECTNESS.json').read_text());assert check['status']=='passed' and check['binary_sha256']==sha(BIN) and check['library_sha256']==sha(ROOT/'.cache/similarity_join_20261029/Hitcher/build_v100/faiss/libfaiss.so')
 uuid=subprocess.check_output(['nvidia-smi','-i',a.gpu,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 cpus=sorted(os.sched_getaffinity(0))[:24];assert len(cpus)==24
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu,LD_LIBRARY_PATH=str(ROOT/'.conda/envs/TCR/lib'),OMP_NUM_THREADS='24',OPENBLAS_NUM_THREADS='24',MKL_NUM_THREADS='24',HITCHER_1M_APPROVED='T2I_V1',PYTHONPATH=str(ROOT),PATH=str(ROOT/'.conda/envs/TCR/bin')+':'+os.environ['PATH'],CUDA_HOME=str(ROOT/'.conda/envs/TCR'),TORCH_CUDA_ARCH_LIST='7.0',MAX_JOBS='4')
 data=json.loads((a.output.parent/'DATA.json').read_text())
 for name,record in data['files'].items():assert sha(a.cache/name)==record['sha256'], 'Prepared data changed'
 hashes=source_hashes();write(a.output/'SOURCE_HASHES.json',hashes)
 # The runner may acquire checkpoint support; numerical implementation must not change.
 prior=None
 if a.resume_from:
  a.resume_from=a.resume_from.resolve();prior=json.loads((a.resume_from/'STATUS.json').read_text())
  assert prior['gpu_uuid']==uuid and prior['cpu_affinity']==cpus,'Resume must use the same GPU and CPU affinity'
  old_hashes=json.loads((a.resume_from/'SOURCE_HASHES.json').read_text())
  for name,h in old_hashes.items():
   if name!='baseline/hitcher_adapter/suite.py':assert sha(ROOT/name)==h,'Measurement implementation changed: '+name

 r=dict(status='running',gpu=a.gpu,gpu_uuid=uuid,cpu_affinity=cpus,protocol_sha256=sha(ROOT/'baseline/hitcher_adapter/FORMAL_PROTOCOL.md'),authorization='User requested next million-scale validation after correctness; unchanged previously proposed T2I grid',runs=[],measurements=[]);write(a.output/'STATUS.json',r)
 if prior:
  r['measurements']=prior['measurements']
  keep={f"hitcher_b{v['batch_size']}_p{v['nprobe']}" for v in r['measurements']}
  old_ours=json.loads((a.resume_from/'OURS.json').read_text()) if (a.resume_from/'OURS.json').exists() else {}
  ours_runs=[v for v in prior['runs'] if v['tag']=='ours']
  if old_ours.get('status')=='complete' and ours_runs and not any(v['interference'] for v in ours_runs):
   shutil.copyfile(a.resume_from/'OURS.json',a.output/'OURS.json');keep.add('ours')
  r['runs']=[v for v in prior['runs'] if v['tag'] in keep and v['exit_code']==0 and not v['interference']]
  r['resume']=dict(source=str(a.resume_from),status_sha256=sha(a.resume_from/'STATUS.json'),excluded_runs=[v for v in prior['runs'] if v not in r['runs']],numerical_sources_unchanged=True)
  write(a.output/'STATUS.json',r)
 def run(tag,cmd,gpu=True,timeout=7200):
  check_sources(hashes)
  if gpu:wait_free(uuid,a.wait_seconds,a.output/'WAIT.json')
  logfile=a.output/(tag+'.log');mon=a.output/(tag+'.monitor.jsonl');start=time.monotonic();peakrss=0;peakhwm=0;peakgpu=0;interference=False
  with logfile.open('x') as f,mon.open('x') as mf:
   proc=subprocess.Popen(['taskset','-c',','.join(map(str,cpus)),*map(str,cmd)],env=env,stdout=f,stderr=subprocess.STDOUT)
   while True:
    code=proc.poll();sample=dict(elapsed_s=time.monotonic()-start,pid=proc.pid)
    try:
     status=Path(f'/proc/{proc.pid}/status').read_text()
     for line in status.splitlines():
      if line.startswith(('VmRSS:','VmHWM:')):sample[line.split(':')[0]+'_bytes']=int(line.split()[1])*1024
    except FileNotFoundError:pass
    processes=gpu_processes(uuid);sample['gpu_processes']=processes
    if any(v['pid']!=proc.pid for v in processes):interference=True
    peakrss=max(peakrss,sample.get('VmRSS_bytes',0));peakhwm=max(peakhwm,sample.get('VmHWM_bytes',0));peakgpu=max(peakgpu,max([v['memory_mib'] or 0 for v in processes if v['pid']==proc.pid]+[0]))
    mf.write(json.dumps(sample)+'\n');mf.flush()
    if code is not None:break
    if sample['elapsed_s']>timeout:proc.terminate();proc.wait(timeout=30);raise RuntimeError('Worker timeout '+tag)
    time.sleep(2)
  item=dict(tag=tag,exit_code=code,wall_seconds=time.monotonic()-start,cpu_rss_sample_peak_bytes=peakrss,cpu_hwm_max_observed_bytes=peakhwm,gpu_process_sample_peak_mib=peakgpu,interference=interference,log=str(logfile),monitor=str(mon));r['runs'].append(item);write(a.output/'STATUS.json',r)
  assert code==0,f'{tag} failed, inspect {logfile}'
  if gpu:assert not interference,'GPU competition invalidates '+tag
  check_sources(hashes);return item
 try:
  prefix=a.cache/'hitcher_n1000';manifest=a.cache/'hitcher_index_manifest.json'
  if manifest.exists():
   m=json.loads(manifest.read_text());assert m['base_sha256']==sha(a.cache/'base.fbin') and m['train_ids_sha256']==sha(a.cache/'train_ids.i64')
   for name,h in m['files'].items():assert sha(name)==h
   r['index_reused']=True
  else:
   run('hitcher_prepare',[BIN,'prepare',a.cache/'base.fbin',prefix,1000,a.cache/'train_ids.i64',24],gpu=False)
   m=dict(base_sha256=sha(a.cache/'base.fbin'),train_ids_sha256=sha(a.cache/'train_ids.i64'),prepare=json.loads(Path(str(prefix)+'.build.json').read_text()),files={str(prefix)+s:sha(str(prefix)+s) for s in ['.index','.id','.vec']});write(manifest,m);r['index_reused']=False
  r['hitcher_index']=m;write(a.output/'STATUS.json',r)
  if not (a.output/'OURS.json').exists():run('ours',[PY,ROOT/'baseline/hitcher_adapter/ours_formal.py','--cache',a.cache,'--output',a.output/'OURS.json'])
  x=read_fbin(a.cache/'base.fbin');q=read_fbin(a.cache/'query_10000.fbin');gt=np.load(a.cache/'gt.npy')
  raw=a.cache/'hitcher_outputs'/a.output.name;raw.mkdir(parents=True,exist_ok=False)
  for batch in [1000,10000]:
   for probe in NPROBES:
    if any(z['batch_size']==batch and z['nprobe']==probe for z in r['measurements']):continue
    tag=f'hitcher_b{batch}_p{probe}';cfg=raw/(tag+'.ini');ini(cfg,prefix,a.cache/f'query_{batch}.fbin',batch,probe);out=raw/tag
    assert not Path(str(out)+'.timings.jsonl').exists(),'Refusing to overwrite raw query measurements'
    run(tag,[BIN,'query',cfg,out]);lines=[json.loads(s) for s in Path(str(out)+'.timings.jsonl').read_text().splitlines()]
    row=dict(batch_size=batch,nprobe=probe,config=str(cfg),config_sha256=sha(cfg),load_prepare=lines[0],trials=[])
    for trial in lines[1:]:
     stem=str(out)+f"_{trial['rep']}";ids=np.fromfile(stem+'.ids',dtype='int64').reshape(batch,10);scores=np.fromfile(stem+'.scores',dtype='float32').reshape(batch,10);quality_row=quality(ids,gt[:batch],len(x));assert quality_row['valid']
     # Chunk reference calculation to bound host temporary memory.
     err=0.
     for start in range(0,batch,128):
      stop=min(start+128,batch);selected=x[ids[start:stop]].astype('float64');dist=((selected-q[start:stop,None,:].astype('float64'))**2).sum(2);err=max(err,float(np.max(np.abs(dist-scores[start:stop]))))
     assert err<3e-5 and np.isfinite(scores).all(),'Hitcher result score mismatch'
     row['trials'].append(dict(**trial,**quality_row,max_score_abs_error=err,ids_path=stem+'.ids',ids_sha256=sha(stem+'.ids'),scores_sha256=sha(stem+'.scores')))
    actual=[z for z in row['trials'] if z['rep']>=0];stats=timing([z['seconds'] for z in actual]);row.update(timing=stats,qps=batch/stats['median_s'],recall_at_10=float(np.mean([z['recall_at_10'] for z in actual])))
    r['measurements'].append(row);write(a.output/'STATUS.json',r);write(a.output/(tag+'.json'),row)
    print('HITCHER',batch,probe,round(row['qps']),row['recall_at_10'],flush=True)
  r['status']='complete';check_sources(hashes);write(a.output/'STATUS.json',r)
 except BaseException as e:
  r.update(status='failed',error=repr(e));write(a.output/'STATUS.json',r);raise
if __name__=='__main__':main()
