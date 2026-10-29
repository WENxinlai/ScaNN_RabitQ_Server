"""Materialize the paper's Zenodo archive and apply an explicit local patch."""
import argparse,hashlib,json,shutil,subprocess,tempfile,zipfile
from pathlib import Path
SHA256='250cb6dedd1df82cd09a3a8d598d74b6f3ad34828e0b596899a3ce124ae751a0'
HERE=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True)
 p.add_argument('--pristine',type=Path,required=True);p.add_argument('--work',type=Path,required=True)
 p.add_argument('--manifest',type=Path,required=True);a=p.parse_args()
 assert hashlib.sha256(a.archive.read_bytes()).hexdigest()==SHA256,'Unexpected archive version'
 a.pristine.mkdir(parents=True,exist_ok=True);a.work.mkdir(parents=True,exist_ok=True)
 original={}
 with zipfile.ZipFile(a.archive) as z:
  prefix=z.namelist()[0].split('/')[0]+'/'
  for name in z.namelist():
   rel=Path(name[len(prefix):])
   if name.endswith('/') or str(rel)=='.':continue
   assert not rel.is_absolute() and '..' not in rel.parts
   data=z.read(name);dest=a.pristine/rel;dest.parent.mkdir(parents=True,exist_ok=True)
   if dest.exists():assert dest.read_bytes()==data,'Pristine archive was edited'
   else:dest.write_bytes(data)
   original[str(rel)]=hashlib.sha256(data).hexdigest()
 with tempfile.TemporaryDirectory(prefix='hitcher_patched_',dir=a.work.parent) as tmp:
  staged=Path(tmp)
  for rel in original:
   dest=staged/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(a.pristine/rel,dest)
  patch=HERE/'result_completion.patch'
  subprocess.run(['patch','--batch','-p1','-i',str(patch)],cwd=staged,check=True)
  modified={}
  for rel,h in original.items():
   data=(staged/rel).read_bytes();dest=a.work/rel;dest.parent.mkdir(parents=True,exist_ok=True)
   if not dest.exists() or dest.read_bytes()!=data:dest.write_bytes(data)
   modified[rel]=hashlib.sha256(data).hexdigest()
 manifest=dict(source='https://doi.org/10.5281/zenodo.18065757',resolved_version='https://doi.org/10.5281/zenodo.18065758',
  archive_sha256=SHA256,patch_sha256=hashlib.sha256(patch.read_bytes()).hexdigest(),
  original_sha256=original,working_sha256=modified,changed_files=[r for r in original if original[r]!=modified[r]],
  policy='Canonical source is the Zenodo archive; GitHub HEAD is not used to select a version.')
 a.manifest.parent.mkdir(parents=True,exist_ok=True);a.manifest.write_text(json.dumps(manifest,indent=2)+'\n')
 print('Verified',len(original),'archive files; explicit changes:',manifest['changed_files'])
if __name__=='__main__':main()
