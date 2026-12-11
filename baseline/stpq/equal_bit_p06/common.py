from pathlib import Path
from baseline.stpq.equal_bit_p05 import common as p05
from baseline.stpq.equal_bit_offline import common as p0

ROOT=p05.ROOT;HERE=ROOT/'baseline/stpq/equal_bit_p06';OUT=ROOT/'V100/stpq/equal_bit_p06'
CACHE=ROOT/'.cache/stpq/equal_bit_p06';PYTHON=p05.PYTHON
DATASETS=p05.DATASETS;DIMS=p05.DIMS;NS=p05.NS
dump,file_sha,array_sha,configure,archived,write_csv=p05.dump,p05.file_sha,p05.array_sha,p05.configure,p05.archived,p05.write_csv
HEADS={'LAION':[64,96,128],'COHERE':[192,160,128],'GIST':[160,128]}
FAR_BITS={'LAION':[6,5],'COHERE':[4,5],'GIST':[4,2]}
RETRIEVAL={'LAION':(32,128,32),'COHERE':(96,128,32),'GIST':(64,64,16)}

def sources():
    return {str(p.relative_to(ROOT)):file_sha(p) for p in sorted(HERE.glob('*')) if p.suffix in ('.py','.md')}

def protected():
    result=p05.protected()
    for folder in ('baseline/stpq/equal_bit_p05','V100/stpq/equal_bit_p05'):
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:result[str(p.relative_to(ROOT))]=file_sha(p)
    return result

def make(line,dims,bits,rotation=True,beta_bits=32,phase='grid'):
    return dict(line=line,dims=list(dims),bits=list(bits),rotation=rotation,beta_bits=beta_bits,phase=phase)

def identity(cfg):
    shape='_'.join(f'D{d}B{b}' for d,b in zip(cfg['dims'],cfg['bits']))
    return f'{cfg["phase"]}_{cfg["line"]}_{shape}_rot{int(cfg["rotation"])}_beta{cfg["beta_bits"]}'

def segments(cfg):
    start=0;out=[]
    for d,b in zip(cfg['dims'],cfg['bits']):
        out.append((start,start+d,b,cfg['rotation'] and b!=16));start+=d
    return out

def inventory(ds,cfg):
    n=NS[ds];nn=n-(10 if ds=='GIST' else 0);d=DIMS[ds];rows=[]
    assert sum(cfg['dims'])==d
    for j,(size,bits) in enumerate(zip(cfg['dims'],cfg['bits'])):
        if size:
            rows.append(dict(name=f'segment_{j}_codes',bytes=nn*((size*bits+7)//8)))
            if bits!=16:rows.append(dict(name=f'segment_{j}_scale_fp32',bytes=nn*4))
    if cfg['beta_bits']:rows.append(dict(name='beta',bytes=nn*cfg['beta_bits']//8))
    for name,size in dict(originals=nn*4,offsets=2001*4,centers=2000*d*4,center_norms=2000*4,
                          rotation=d*d*4,physical_to_original=nn*8,zero_ids=(n-nn)*8).items():
        rows.append(dict(name=name,bytes=size))
    total=sum(r['bytes'] for r in rows)
    return rows,dict(resident_bytes=total,resident_mib=total/2**20,
        effective_bits_per_dim=total*8/(n*d),code_bits_per_dim=sum(a*b for a,b in zip(cfg['dims'],cfg['bits']))/d,
        mem_ratio_vs_rabitq=total/2**20/archived(ds,'rabitq_individual')['resident_mib'])

def grid(ds):
    d=DIMS[ds];configs=[]
    for h in HEADS[ds]:
        for m in range(0,d-h+1,32):
            f=d-h-m
            for b in (FAR_BITS[ds] if f else FAR_BITS[ds][:1]):configs.append(make('A',[h,m,f],[16,8,b]))
    if ds=='LAION':configs += [make('B',[256,256],[9,7]),make('B',[128,128,256],[10,8,7])]
    accepted=[];excluded=[]
    for cfg in configs:
        _,storage=inventory(ds,cfg)
        row=dict(dataset=ds,config_id=identity(cfg),**cfg,**storage)
        (accepted if storage['mem_ratio_vs_rabitq']<=1 else excluded).append(row)
    return accepted,excluded

def variant(ds,cfg,phase,rotation=None,beta_bits=None):
    c=make(cfg['line'],cfg['dims'],cfg['bits'],cfg['rotation'] if rotation is None else rotation,
           cfg['beta_bits'] if beta_bits is None else beta_bits,phase)
    _,storage=inventory(ds,c);assert storage['mem_ratio_vs_rabitq']<=1
    return dict(dataset=ds,config_id=identity(c),**c,**storage)
