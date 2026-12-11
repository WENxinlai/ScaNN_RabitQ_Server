import csv
from pathlib import Path
from baseline.stpq.equal_bit_offline import common as p0

ROOT=p0.ROOT
HERE=ROOT/'baseline/stpq/equal_bit_p05'
OUT=ROOT/'V100/stpq/equal_bit_p05'
CACHE=ROOT/'.cache/stpq/equal_bit_p05'
PYTHON=p0.PYTHON
DATASETS=p0.DATASETS
DIMS={'LAION':512,'COHERE':768,'GIST':960}
NS={'LAION':990448,'COHERE':1000000,'GIST':1000000}
FROZEN=p0.FROZEN
HEADS={'LAION':[128,160],'COHERE':[192],'GIST':[160]}
dump,file_sha,array_sha,configure,archived=p0.dump,p0.file_sha,p0.array_sha,p0.configure,p0.archived

def write_csv(path,rows,fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fields,lineterminator='\n');w.writeheader();w.writerows(rows)
    tmp.replace(path)

def sources():
    return {str(p.relative_to(ROOT)):file_sha(p) for p in sorted(HERE.glob('*')) if p.suffix in ('.py','.md')}

def protected():
    files=set(p0.protected_files())
    for directory in ('baseline/stpq/equal_bit_offline','V100/stpq/equal_bit_offline'):
        files.update(p for p in (ROOT/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return {str(p.relative_to(ROOT)):file_sha(p) for p in sorted(files)}

def segments(cfg,d):
    h=cfg['dh']
    if cfg['experiment']=='E1':
        return [(0,h,8,cfg['caq_rounds']),(h,d,cfg['tail_bits'],cfg['caq_rounds'])]
    m=cfg['d_mid']
    return [(0,h,16,0),(h,h+m,8,0),(h+m,d,cfg['far_bits'],0)]

def inventory(ds,cfg):
    n=NS[ds];nn=n-(10 if ds=='GIST' else 0);d=DIMS[ds];rows=[]
    for j,(lo,hi,b,_) in enumerate(segments(cfg,d)):
        size=hi-lo
        if size and b:
            rows.append(dict(name=f'segment_{j}_codes',bytes=nn*((size*b+7)//8)))
            if b!=16:rows.append(dict(name=f'segment_{j}_factor_fp32',bytes=nn*4))
    for name,size in dict(originals=nn*4,offsets=2001*4,centers=2000*d*4,center_norms=2000*4,
                          rotation=d*d*4,physical_to_original=nn*8,zero_ids=(n-nn)*8).items():
        rows.append(dict(name=name,bytes=size))
    total=sum(r['bytes'] for r in rows)
    return rows,dict(resident_bytes=total,resident_mib=total/2**20,
        effective_bits_per_dim=total*8/(n*d),
        code_bits_per_dim=sum((hi-lo)*b for lo,hi,b,_ in segments(cfg,d))/d,
        mem_ratio_vs_rabitq=(total/2**20)/archived(ds,'rabitq_individual')['resident_mib'])

def identity(cfg):
    if cfg['experiment']=='E1':return f'E1_H{cfg["dh"]}_B8_{cfg["tail_bits"]}_CAQ{cfg["caq_rounds"]}'
    return f'E2_H{cfg["dh"]}_M{cfg["d_mid"]}_F{cfg["d_far"]}_B{cfg["far_bits"]}'

def grid(ds):
    d=DIMS[ds];all_rows=[]
    for tb,caq in ((8,0),(4,0),(8,4)):
        all_rows.append(dict(experiment='E1',dh=FROZEN[ds],tail_bits=tb,caq_rounds=caq,d_mid=0,d_far=0,far_bits=0))
    for h in HEADS[ds]:
        for mid in range(0,d-h+1,32):
            far=d-h-mid
            for bits in ((4,2,0) if far else (0,)):
                all_rows.append(dict(experiment='E2',dh=h,d_mid=mid,d_far=far,far_bits=bits,caq_rounds=0,tail_bits=0))
    accepted=[];excluded=[]
    for cfg in all_rows:
        _,storage=inventory(ds,cfg)
        row=dict(dataset=ds,config_id=identity(cfg),**cfg,**storage)
        if cfg['experiment']=='E1':
            assert storage['mem_ratio_vs_rabitq']<=1,(ds,cfg,storage)
            accepted.append(row)
        elif storage['mem_ratio_vs_rabitq']<=1:accepted.append(row)
        else:excluded.append(row)
    return accepted,excluded
