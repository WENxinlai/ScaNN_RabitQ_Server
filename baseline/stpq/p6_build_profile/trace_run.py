from .common import *
import argparse,shutil
def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);a=p.parse_args();ds=a.dataset
 for method in ['STPQ','cuVS individual']:
  name=ds+'_'+method.replace(' ','_');dest=CACHE/'traces'/name;dest.parent.mkdir(exist_ok=True)
  if (OUT/ds/(name+'_NSYS_DONE.json')).exists():continue
  assert shutil.disk_usage(ROOT).free>8*2**30,'Trace safety margin'
  cmd=['nsys','profile','--trace=cuda,nvtx,osrt','--sample=none','--cpuctxsw=none','--capture-range=cudaProfilerApi','--capture-range-end=stop','--output='+str(dest),str(PY),'-m','baseline.stpq.p6_build_profile.trace','--dataset',ds,'--method',method]
  with (OUT/'logs'/(name+'_nsys.log')).open('w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
  if r.returncode:dump(OUT/ds/(name+'_NSYS_FAILURE.json'),dict(command=cmd,exit=r.returncode));continue
  rep=dest.with_suffix('.nsys-rep');sql=dest.with_suffix('.sqlite')
  subprocess.run(['nsys','export','--type=sqlite','--output='+str(sql),str(rep)],check=True,stdout=subprocess.DEVNULL)
  dump(OUT/ds/(name+'_NSYS_DONE.json'),dict(command=cmd,report=str(rep),report_sha256=sha(rep),sqlite=str(sql),time=time.time(),bytes=rep.stat().st_size))
if __name__=='__main__':main()
