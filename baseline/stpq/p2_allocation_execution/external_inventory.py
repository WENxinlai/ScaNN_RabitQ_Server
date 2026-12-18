"""Read-only metadata inventory after A4 locking; no new split or download."""
from .common import *
def main():
 assert all((OUT/'p2_1'/ds/'SELECTION_LOCK.json').exists() for ds in DATASETS)
 source=ROOT/'V100/stpq/sec3_and_modeb_study/DATASET_INVENTORY.json';old=read(source);rows=[]
 for item in old['discovered_candidates']:
  path=Path(item['path']);row=dict(item,exists_now=path.exists())
  if path.exists():
   row['sibling_names']=[p.name for p in path.parent.iterdir()][:200]
  row['independent_external_status']='NOT_VERIFIED: supplementary arrays lack an established independent query/GT contract' if item.get('status')=='supplementary_embedding' else 'Previously inspected project dataset; not a new independent external set'
  rows.append(row)
 dump(OUT/'p2_4/EXTERNAL_INVENTORY.json',dict(status='PENDING_EXTERNAL_VALIDATION',checked_at=time.time(),source=str(source),source_sha256=sha(source),rows=rows,reason='No verified unseen dataset with independent base/query/GT among checked inventory. No retrospective split, no download.',limitations='Metadata inventory of known server roots, not a claim that no other inaccessible dataset exists'))
if __name__=='__main__':main()
