"""Exact-path, authorized DEEP-96 cleanup; other cache files are suggestions only."""
from .common import *
import subprocess,stat,shutil,argparse
DEEP_FILES=[
 '.cache/stpq/decoupled_v2/DEEP_base.npy',
 '.cache/stpq/decoupled_v2/DEEP_query.npy',
 '.cache/stpq/decoupled_v2/DEEP_ID_gt.npy',
 '.cache/stpq/decoupled_v2/DEEP_partition.npz',
 '.cache/stpq/p1_method_validation/DEEP/pca.npz',
 '.cache/stpq/p1_method_validation/DEEP/pseudo_neighbors.npz',
 '.cache/stpq/deep256_spectrum_check/run_20261222_01/DEEP96_diagnostic_partition.npz']
def command(args):
 p=subprocess.run(args,text=True,capture_output=True);return dict(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
def main(delete=False):
 dest=OUT/'disk';dest.mkdir(parents=True,exist_ok=True)
 tracked=set(subprocess.check_output(['git','ls-files'],text=True).splitlines())
 before=shutil.disk_usage(ROOT).free;manifest=read(ROOT/'.cache/stpq/decoupled_v2/DEEP_manifest.json')
 assert manifest['dimension']==96 and manifest['source_url'].endswith('deep-image-96-angular.hdf5')
 rows=[]
 for rel in DEEP_FILES:
  p=ROOT/rel
  if not p.exists():continue
  s=p.lstat();assert not p.is_symlink() and p.resolve()==p and s.st_nlink==1 and s.st_uid==os.getuid() and rel not in tracked
  z=np.load(p,mmap_mode='r');shapes={k:list(z[k].shape) for k in z.files} if hasattr(z,'files') else {'array':list(z.shape)}
  if rel.endswith('DEEP_base.npy'):assert z.shape==(1000000,96) and ah(z)==manifest['base_sha256']
  elif rel.endswith('DEEP_query.npy'):assert z.shape==(10000,96) and ah(z)==manifest['query_sha256']
  elif 'partition' in p.name:assert z['centers'].shape[1]==96
  elif p.name=='pca.npz':assert z['p'].shape==(96,96)
  elif p.name=='DEEP_ID_gt.npy':assert z.shape==(10000,10)
  elif p.name=='pseudo_neighbors.npz':assert z['neighbors'].shape==(3072,100)
  if hasattr(z,'close'):z.close()
  del z
  busy=command(['lsof','-t','--',str(p)]);assert busy['returncode']==1 and not busy['stdout'].strip(),busy
  rows.append(dict(path=str(p),realpath=str(p.resolve()),bytes=s.st_size,allocated_bytes=s.st_blocks*512,uid=s.st_uid,nlink=s.st_nlink,inode=s.st_ino,shapes=shapes,sha256=sha(p),lsof=busy,provenance=str(ROOT/'.cache/stpq/decoupled_v2/DEEP_manifest.json'),recoverable=True,deleted=False))
 dump(dest/'DEEP96_PREDELETE.json',dict(timestamp=time.time(),free_before=before,rows=rows,source_raw_already_absent=not Path(manifest['source']).exists()))
 if delete:
  for r in rows:
   p=Path(r['path']);s=p.lstat();assert s.st_ino==r['inode'] and s.st_size==r['bytes'] and s.st_nlink==1 and not p.is_symlink()
   p.unlink();r['deleted']=True
 dump(dest/'DEEP96_CLEANUP.json',dict(timestamp=time.time(),free_before=before,free_after=shutil.disk_usage(ROOT).free,deleted_bytes=sum(r['bytes'] for r in rows if r['deleted']),rows=rows,other_files_deleted=False))
 suggestions=[]
 for p in (ROOT/'.cache').rglob('*'):
  if not p.is_file() or p.is_symlink():continue
  s=p.stat()
  if s.st_size<100*2**20:continue
  rel=str(p.relative_to(ROOT));current=any(x in rel for x in ['e2e_final','p4_mode_a','fixed_cuvs_partition','equal_bit_offline','deep256_spectrum_check'])
  suggestions.append(dict(path=str(p),gib=s.st_size/2**30,bytes=s.st_size,allocated_bytes=s.st_blocks*512,nlink=s.st_nlink,owner=s.st_uid,git_tracked=rel in tracked,kind='rebuildable index/cache' if p.suffix in ['.pt','.usearch','.npz'] else 'vector/source copy',current_input_or_protected=current,proposed=bool('semantic_dedup_incremental' in rel and any(x in rel for x in ['20261022_calibration_v1','20261022_formal_v1','20261112_laion_image_dual_tau_v1']) and p.suffix in ['.npy','.npz','.pt','.usearch'] and s.st_nlink==1 and rel not in tracked),deleted=False))
 suggestions.sort(key=lambda r:-r['bytes']);csv_write(dest/'CLEANUP_SUGGESTIONS.csv',suggestions)
 dump(dest/'DISK_AUDIT.json',dict(df=command(['df','-h']),inodes=command(['df','-i']),lsblk=command(['lsblk','-o','NAME,SIZE,FSTYPE,MOUNTPOINTS']),quota='quota command unavailable; no user quota value verified',proposed_bytes=sum(r['bytes'] for r in suggestions if r['proposed']),proposed_count=sum(r['proposed'] for r in suggestions),additional_deletion_authorized=False))
 print(json.dumps(dict(deleted_gib=sum(r['bytes'] for r in rows if r['deleted'])/2**30,free_gib=shutil.disk_usage(ROOT).free/2**30,proposed_gib=sum(r['bytes'] for r in suggestions if r['proposed'])/2**30,proposed_count=sum(r['proposed'] for r in suggestions)),indent=2))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--delete-deep96',action='store_true');main(a.parse_args().delete_deep96)
