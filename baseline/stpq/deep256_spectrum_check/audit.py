from .common import *
def main():
 checks=[]
 def check(name,value,details=None):checks.append(dict(name=name,status='PASS' if value else 'FAIL',details=details))
 start=read(OUT/'START_STATE.json')
 changed=[p for p,h in start['protected'].items() if not (ROOT/p).exists() or sha(ROOT/p)!=h]
 check('Protected historical files',not changed,changed)
 status=subprocess.check_output(['git','status','--porcelain=v1','-uno'],text=True)
 status=''.join(x for x in status.splitlines(keepends=True) if not x[3:].startswith(('baseline/stpq/deep256_spectrum_check/','V100/stpq/deep256_spectrum_check/')))
 check('Existing user modifications unchanged',status==start['status'])
 check('Locked spectral protocol',sha(OUT/'EXPERIMENT_LOCK.json')==(OUT/'EXPERIMENT_LOCK.sha256').read_text().strip())
 unit=read(OUT/'UNIT_TESTS.json')
 check('CPU covariance reference tests',unit['cpu_covariance_reference']=='PASS' and unit['second_moment_trace']=='PASS' and unit['centered_vs_uncentered_trace_identity']=='PASS')
 labels=read(OUT/'SOURCE_LABELS.json')
 check('LAION source label and P3 hash match',labels['LAION']['matches_P3_input_hashes'] and labels['LAION']['modality']=='image-to-image')
 for p,h in labels['reference_files'].items():check('Provenance reference '+p,sha(p)==h)
 inv=read(OUT/'SOURCE_INVENTORY.json')
 check('Gzip CRC verified',inv['gzip_crc_verified'])
 check('Archive SHA256',sha(inv['archive_path'])==inv['archive_sha256'])
 for f in inv['members']:check('Member SHA256 '+f['member'],sha(f['path'])==f['sha256'])
 base=[f for f in inv['members'] if 'base' in f['member'] and f.get('dimension')==256]
 query=[f for f in inv['members'] if 'query' in f['member'] and f.get('dimension')==256]
 check('Paper DEEP base shape',len(base)==1 and base[0]['rows']==1000000)
 check('Paper DEEP supplied query shape',len(query)==1 and query[0]['rows']==1000)
 for name in ['DEEP256','DEEP96','LAION_IMAGE','LAION_TEXT','OPENAI_ARXIV']:
  r=read(OUT/(name+'.json'));check(name+' source hash',sha(r['source'])==r['file_sha256'])
  check(name+' valid sample',r['sample_count']==100000 and r['nonfinite_rows']==0)
  check(name+' no query/GT or benchmark',not any(r[k] for k in ['queries_used','GT_used','qps_measured','recall_measured','quantization_measured']))
  p=r['partition'];check(name+' diagnostic partition hash',sha(p['file'])==p['sha256'])
  z=np.load(p['file']);check(name+' sample IDs',ah(z['sample_ids'])==r['sample_sha256'] and len(np.unique(z['sample_ids']))==100000)
  check(name+' cluster IDs',len(z['centers'])==2000 and z['labels'].min()>=0 and z['labels'].max()<2000)
  for kind in ['source_vector','normalized_vector','normalized_spherical_residual']:
   for stat in ['centered','uncentered']:
    v=r[kind][stat];e=np.array(v['eigenvalues']);c=np.cumsum(e)/e.sum()
    check(name+' '+kind+' '+stat,len(e)==r['dimension'] and np.isfinite(e).all() and (e>=0).all() and (np.diff(e)<=0).all() and np.allclose(c,v['cumulative'],rtol=0,atol=1e-12) and abs(c[-1]-1)<1e-12)
 import pynvml as nv
 nv.nvmlInit();own=[]
 for i in range(nv.nvmlDeviceGetCount()):
  for p in nv.nvmlDeviceGetComputeRunningProcesses(nv.nvmlDeviceGetHandleByIndex(i)):
   cp=Path('/proc')/str(p.pid)/'cmdline'
   if cp.exists() and b'baseline.stpq.deep256_spectrum_check.study' in cp.read_bytes():own.append(p.pid)
 check('Spectral GPU workers released',not own,own)
 result=dict(status='PASS' if all(x['status']=='PASS' for x in checks) else 'FAIL',checks=checks,
  code_sha256={str(p.relative_to(ROOT)):sha(p) for p in CODE.glob('*.py')},finished=time.time(),
  scope='Metadata/hashes and base-only diagnostic spectra; no formal retrieval evaluation',query_gt_content_use='Only download integrity/header inventory; spectrum worker loads base files exclusively')
 dump(OUT/'AUDIT.json',result);print(result['status'],len(checks),[x for x in checks if x['status']=='FAIL'])
if __name__=='__main__':main()
