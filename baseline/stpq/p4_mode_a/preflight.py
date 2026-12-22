"""Read-only preflight, source/version lock and disk planning; no benchmarks."""
from .common import *
import urllib.request,shutil
REPO='Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M'
def get(u):return json.load(urllib.request.urlopen(u,timeout=60))
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='main'
 assert subprocess.run(['git','merge-base','--is-ancestor','ea91b5714b6ba677fe524cfe4ad2def4281bee8f','HEAD']).returncode==0
 start=OUT/'START_STATE.json'
 if not start.exists():
  names=subprocess.check_output(['git','ls-files','-z'],text=True).split('\0')
  protected={n:sha(ROOT/n) for n in names if n and (ROOT/n).is_file() and (n.startswith(('baseline/stpq/','V100/stpq/','baseline/spherical_cuda_p3b/','cuvs_rabitq/')) or n in ['scann_indexing.py','gemini_quantize.py','integration_copy.py','AGENTS.md','PROJECT_MEMORY.md','HANDOFF_STATE.md'])}
  dump(start,dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),status=subprocess.check_output(['git','status','--porcelain','-uno'],text=True),staged=subprocess.check_output(['git','diff','--cached','--name-only'],text=True),protected=protected,created=time.time()))
 meta=OUT/'DBPEDIA_SOURCE_LOCK.json'
 if not meta.exists():
  info=get('https://huggingface.co/api/datasets/'+REPO);rev=info['sha']
  tree=get('https://huggingface.co/api/datasets/'+REPO+'/tree/'+rev+'?recursive=true&expand=false')
  files=sorted([r for r in tree if r['path'].endswith('.parquet')],key=lambda r:r['path'])
  assert len(files)==26 and all('lfs' in x for x in files)
  dump(meta,dict(repo=REPO,revision=rev,files=files,total_download_bytes=sum(x['size'] for x in files),shard_order='lexicographic',source_id='_id',embedding='text-embedding-3-large-1536-embedding',query_split='PCG64 seed100 choice(1000000,1000,replace=False); base retains remaining source row order',author_query_ids_available=False))
 files=read(meta)['files'];gib=2**30
 # One disk memmap; encode/index pools kept only in host RAM/GPU, not on disk.
 plan=dict(home_free_bytes=shutil.disk_usage(ROOT).free,tmp_free_bytes=shutil.disk_usage('/tmp').free,
 home_peak_new_bytes=6144000128+max(x['size'] for x in files)+128*2**20+512*2**20,
 tmp_peak_new_bytes=3*1000448*512*4+1001000*256*4+512*2**20,
 strategy='DBpedia one FP32 source-order memmap on home; one downloaded parquet at a time then remove after validated extraction. DEEP256 and three LAION normalized splits in independent /tmp cache. No on-disk index pools or score matrices. CPU/GPU index pools ephemeral.',
 old_deep96_deletions=[],cleanup_required=False)
 plan['fits_without_old_cleanup']=plan['home_peak_new_bytes']<=plan['home_free_bytes'] and plan['tmp_peak_new_bytes']<=plan['tmp_free_bytes']
 plan['cleanup_required']=not plan['fits_without_old_cleanup'];dump(OUT/'DISK_PLAN.json',plan)
 rows=[]
 for ds in CONFIGS:
  assert len(grid(ds))==(485 if ds=='DEEP256' else 434 if ds=='DBPEDIA' else 126)
  rows.extend(dict(dataset=ds,**p) for p in grid(ds))
 assert len(rows)==1297;write_csv(OUT/'GRID.csv',rows)
 lock=OUT/'EXPERIMENT_LOCK.json'
 if not lock.exists():
  inv=ROOT/'V100/stpq/deep256_spectrum_check/run_20261222_01/SOURCE_INVENTORY.json'
  dump(lock,dict(created=time.time(),status='CANDIDATES_LOCKED_TIMING_AWAITING_CONFIRMATION',configs=CONFIGS,budgets=BUDGET,top_c=TCS,memory_caps=CAPS,
   input_source_hashes={str(inv):sha(inv),str(meta):sha(meta),str(OLD/'EXPERIMENT_LOCK.json'):sha(OLD/'EXPERIMENT_LOCK.json'),str(ROOT/'LAION/img_emb_0.npy'):sha(ROOT/'LAION/img_emb_0.npy')},
   seeds=[100,101,102],pca_seed=100,pca_sample=100000,pca='uncentered residual second moment FP64',rotation='historical per-segment seed100 QR',quantization='41 cosine-optimal midrise clips, FP32 LS; FP16 beta_head and beta_delta',
   metric='FP32 L2-normalized cosine; exact FP32 exhaustive Top100, descending score then ascending base row ID at ties',
   timing=dict(rounds=5,directions=['forward','reverse'],warmup=2,repeats=3,aggregate='median/IQR of ten group means',boundary='GPU FP32 query to GPU original Top10 IDs; all query work included; no build,JIT,transfer,GT'),
   main_targets={'DEEP256':[.95,.97],'DBPEDIA':[.95,.97],'LAION':[.95,.95814,.97]},exploratory_targets=[.9,.98],bootstrap=2000,
   figures=['PNG','PDF'],no_allocator_updates=True,no_production_changes=True))
  (OUT/'EXPERIMENT_LOCK.sha256').write_text(sha(lock)+'\n')
 dump(OUT/'STATUS.json',dict(state='PREFLIGHT_COMPLETE_AWAITING_TIMING_APPROVAL',grid_points=len(rows),disk_plan=plan,updated=time.time()))
 print(json.dumps(plan,indent=2));print('GRID',len(rows),'source revision',read(meta)['revision'])
if __name__=='__main__':main()
