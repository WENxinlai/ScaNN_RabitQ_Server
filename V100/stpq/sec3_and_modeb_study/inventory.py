"""Filename discovery + non-pickle array headers; never downloads data."""
import subprocess
from .common import *

def main():
    roots=[ROOT/'LAION',ROOT/'SIFT',ROOT/'Text2Image',ROOT/'.cache/stpq/decoupled_v2',
           ROOT/'.cache/e2e_final/stage1',ROOT/'.cache/e2e_final/stage2_local/input',ROOT/'.cache/e2e_final/stage2_text/input',
           ROOT/'datasets',ROOT/'data',ROOT/'benchmarks',Path('/data'),Path('/mnt')]
    roots=[p for p in roots if p.is_dir()]
    cmd=['rg','--files','-uuu','-g','*.npy','-g','*.fbin','-g','*.fvecs','-g','*.hdf5','-g','*.h5','-g','*.parquet',*[str(p) for p in roots]]
    result=subprocess.run(cmd,capture_output=True,text=True)
    (OUT/'SCAN_ERRORS.txt').write_text(result.stderr)
    known={ds:str(INPUT[ds]/'base.npy') for ds in DATASETS}
    known.update(OPENAI_ARXIV=str(ROOT/'.cache/e2e_final/stage1/OPENAI/base.npy'),
                 DEEP=str(ROOT/'.cache/stpq/decoupled_v2/DEEP_base.npy'),
                 SIFT=str(ROOT/'.cache/e2e_final/stage2_local/input/SIFT/base.npy'),
                 TEXT2IMAGE=str(ROOT/'Text2Image/base.1M.fbin'),LAION_TEXT=str(ROOT/'LAION/text_emb_0.npy'))
    candidates=[];supp={};seen=set()
    for name in sorted(set(result.stdout.splitlines())|set(known.values())):
        p=Path(name);low=name.lower()
        if any(v in low for v in ['/site-packages/','/deps/','/__pycache__/','/node_modules/']):continue
        key=p.name.lower()
        is_candidate=('base' in key or 'emb' in key or 'feature' in low or 'gemma' in key or 'clip-vit' in key)
        if not is_candidate or any(v in key for v in ['query','groundtruth','_gt','centroid','codes','train_20','val_']):continue
        if not p.is_file():continue
        row=dict(path=name,bytes=p.stat().st_size,status='discovered_not_selected')
        if p.suffix in ['.npy','.fbin']:
            try:
                a=load_base(p);row.update(shape=list(a.shape),dtype=str(a.dtype))
                eligible=a.ndim==2 and a.dtype.kind=='f' and a.shape[0]>=2000 and 32<=a.shape[1]<=4096
                if eligible and ('gemma' in key or 'clip-vit' in key) and p.name not in seen:
                    ds='SUPP_'+p.stem;supp[ds]=name;seen.add(p.name);row['status']='supplementary_embedding'
            except Exception as e:row.update(status='header_error',error=repr(e))
        candidates.append(row)
    selected=[]
    for ds,path in {**known,**supp}.items():
        if not Path(path).is_file():continue
        a=load_base(path)
        selected.append(dict(dataset=ds,path=path,resolved_path=str(Path(path).resolve()),shape=list(a.shape),dtype=str(a.dtype),
            group='primary' if ds in DATASETS else ('supplementary_embedding' if ds.startswith('SUPP_') else 'additional_standard_or_modality'),
            partition='archived_P2B_spherical_K2000' if ds in DATASETS else 'fresh_sample_spherical',
            planned_sample_rows=min(100000,len(a))))
    present=[r['path'].lower() for r in candidates]
    targets={s:[p for p in present if s.lower() in p] for s in ['MSMARCO','BGE','DEEP','SIFT','OpenAI','Cohere','GIST']}
    dump(OUT/'DATASET_INVENTORY.json',dict(scan_roots=list(map(str,roots)),scan_returncode=result.returncode,
         scan_errors_file='SCAN_ERRORS.txt',discovered_candidates=candidates,selected_datasets=selected,
         named_dataset_matches=targets,downloads=False,scope='Accessible common directories only; inaccessible paths recorded, no claim of exhaustive private-directory access.'))
    csv_write(OUT/'DATASET_INVENTORY.csv',selected)
    print('Selected',len(selected),'datasets; discovered',len(candidates),'candidate files')
    for r in selected:print(r['dataset'],r['shape'],r['path'])

if __name__=='__main__':main()
