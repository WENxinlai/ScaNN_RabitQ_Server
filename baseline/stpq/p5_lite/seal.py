"""All choices are sealed before any formal evaluator may load query/GT."""
from .common import *
def main():
 result={}
 for ds in DATASETS:
  p=OUT/ds/'selection/SELECTION_LOCK.json';assert p.exists(),ds
  assert sha(p)==p.with_suffix('.sha256').read_text().strip()
  a=read(p);result[ds]=dict(path=str(p),sha256=sha(p),time=a['time'],decisions=a['decisions'])
 p=OUT/'ALL_SELECTIONS_LOCK.json'
 assert not p.exists(),'Existing aggregate selection lock must not change'
 dump(p,dict(time=time.time(),choices=result,experiment_lock_sha256=sha(OUT/'EXPERIMENT_LOCK.json')))
 p.with_suffix('.sha256').write_text(sha(p)+'\n')
 print({ds:{b:(v['selected']['dims'] if v['selected'] else 'REJECT') for b,v in r['decisions'].items()} for ds,r in result.items()})
if __name__=='__main__':main()
