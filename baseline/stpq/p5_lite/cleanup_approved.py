"""Apply only the 83 explicitly approved old semantic-dedup cache entries."""
from .common import *
from .disk_audit import command
import shutil,subprocess
def main():
 dest=OUT/'disk';proposal=read(dest/'ADDITIONAL_CLEANUP_PROPOSAL.json')
 approved=[r for r in proposal['files'] if '/.cache/semantic_dedup_incremental/' in r['path']]
 assert len(approved)==83
 inputs=read(OUT/'SELECTOR_INPUTS.json')['inputs'];current={str(Path(v).resolve()) for x in inputs.values() for k,v in x.items() if k in ['base','partition','pca','base_ids']}
 tracked=set(subprocess.check_output(['git','ls-files'],text=True).splitlines());rows=[]
 before=shutil.disk_usage(ROOT).free
 for r in approved:
  p=Path(r['path']);s=p.lstat();reason=None
  if p.is_symlink() or p.resolve()!=p or s.st_nlink!=1 or s.st_uid!=os.getuid():reason='link/owner check'
  if str(p.relative_to(ROOT)) in tracked or str(p) in current:reason='tracked/current input'
  if p.suffix.lower() in ['.json','.csv','.md','.png','.pdf','.log','.py','.cu','.cpp']:reason='protected artifact suffix'
  busy=command(['lsof','-t','--',str(p)])
  if busy['returncode']!=1 or busy['stdout'].strip():reason='open file or lsof uncertainty'
  rows.append(dict(path=str(p),bytes=s.st_size,allocated_bytes=s.st_blocks*512,inode=s.st_ino,nlink=s.st_nlink,uid=s.st_uid,reason=reason,sha256=None if reason else sha(p),lsof=busy,deleted=False))
 dump(dest/'SEMANTIC_PREDELETE.json',dict(approval='User approved ONLY old semantic-dedup caches, approximately21.22GiB',free_before=before,files=rows))
 for r in rows:
  if r['reason']:continue
  p=Path(r['path']);s=p.lstat();assert s.st_ino==r['inode'] and s.st_size==r['bytes'] and s.st_nlink==1
  p.unlink();r['deleted']=True
 dump(dest/'SEMANTIC_CLEANUP.json',dict(time=time.time(),free_before=before,free_after=shutil.disk_usage(ROOT).free,deleted_bytes=sum(r['bytes'] for r in rows if r['deleted']),deleted_allocated_bytes=sum(r['allocated_bytes'] for r in rows if r['deleted']),files=rows,other_proposed_files_deleted=False))
 print(json.dumps(dict(deleted_files=sum(r['deleted'] for r in rows),deleted_gib=sum(r['allocated_bytes'] for r in rows if r['deleted'])/2**30,free_gib=shutil.disk_usage(ROOT).free/2**30,skipped=[r['path'] for r in rows if not r['deleted']]),indent=2))
if __name__=='__main__':main()
