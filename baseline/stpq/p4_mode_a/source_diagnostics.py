"""CPU source identities, duplicates, historical mapping and metric evidence."""
from .common import *
import gzip

def main():
 inv=read(ROOT/'V100/stpq/deep256_spectrum_check/run_20261222_01/SOURCE_INVENTORY.json');f=next(x for x in inv['members'] if x['member'].endswith('_groundtruth.ivecs'))
 assert sha(f['path'])==f['sha256'];official=np.fromfile(f['path'],np.int32).reshape(1000,101);assert (official[:,0]==100).all();gt=np.load(TMP/'DEEP256/gt.npz')['ids']
 overlap=np.array([len(set(a[:10])&set(b[:10])) for a,b in zip(official[:,1:],gt)])
 dump(OUT/'DEEP256_ORIGINAL_GT_NOTE.json',dict(original_file=f['path'],sha256=f['sha256'],official_metric='Not explicitly stated on GQR download page; SAQ uses squared Euclidean distance',original_gt_retained=True,project_gt='Recomputed on FP32 L2-normalized vectors with cosine, Top100',top10_overlap_with_supplied_gt=float(overlap.mean()/10),not_used_for_project_recall=True))
 if (OUT/'DBPEDIA_DATA_READY.json').exists():
  seen=set();dup=0;source_rows=0
  for part in read(OUT/'DBPEDIA_DOWNLOAD.json'):
   with gzip.open(part['source_ids'],'rt') as f:
    for line in f:
     row,sid=json.loads(line);assert row==source_rows;source_rows+=1
     if sid in seen:dup+=1
     seen.add(sid)
  dump(OUT/'DBPEDIA_ID_AUDIT.json',dict(source_rows=source_rows,unique_source_ids=len(seen),repeated_source_id_rows=dup,split_unit='unique source row index; identical semantic IDs remain present if supplied',source_version=read(OUT/'DBPEDIA_SOURCE_LOCK.json')['revision']))
 # No old-file cleanup was necessary. Only new disposable transfer shards removed.
 dump(OUT/'CLEANUP.json',dict(old_deep96_deleted=[],old_files_deleted=[],reason='Two-filesystem peak plan fits; no historical cleanup needed',task_temporary_shards='Each new DBpedia parquet deleted only after official LFS SHA256 and extraction checkpoint; source hashes preserved',disk_before=read(OUT/'DISK_PLAN.json'),actual_prefetch_limit=3,additional_tmp_peak_bound_bytes=3*max(x['size'] for x in read(OUT/'DBPEDIA_SOURCE_LOCK.json')['files'])))
if __name__=='__main__':main()
