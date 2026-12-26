from .common import *
from baseline.stpq.p6_build_profile.common import DIMS
def freeze():
    arch=lock()
    src=read(P5/'SELECTOR_INPUTS.json')['inputs']
    pools={};total=0;extra=0;inputs={};rows=[]
    for ds in DATASETS:
        meta=src[ds]['meta'];n=meta['d']
        audit=read(P5/ds/'FORMAL_INPUT_AUDIT.json')
        xs={tuple(x['dims']) for x in arch['references'][ds]}
        xs.update(tuple(json.loads(x['dims'])) for x in table(P5/'SELECTION_SUMMARY.csv') if x['dataset']==ds and x['dims'])
        if ds in DIMS:xs.add(tuple(DIMS[ds]))
        pool=[]
        for s in shapes(n):
            b=resident(meta,s)
            rows.append(dict(dataset=ds,dims=s,bytes=b,ref=s in xs,cap100=b<=meta['cap_bytes'],cap120=b<=meta['cap_bytes']*6//5))
            if s in xs and b<=meta['cap_bytes']*6//5:pool.append(s)
        pools[ds]=pool
        grid=sum(t*LK[ds]>=r for t in TCS for r in RS[ds])
        total+=len(pool)*grid+len(TCS);extra+=2*grid
        inp=dict(**src[ds],targets=TARGETS[ds],L=LK[ds],C=TCS,R=RS[ds],batch=audit['nquery'],mode=2 if ds=='GIST' else 0)
        inputs[ds]=inp
        seal(ds+'/BASE',inp)
    csv_write(OUT/'SHAPES.csv',rows)
    seal('EXPERIMENT_LOCK',dict(time=time.time(),approved=True,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        protocol=sha(OUT/'PROTOCOL.md'),inputs=inputs,formal={d:read(P5/d/'FORMAL_INPUT_AUDIT.json') for d in DATASETS},reference=pools,
        lower=total,upper=total+extra,shapes=sha(OUT/'SHAPES.csv'),p5=sha(P5/'EXPERIMENT_LOCK.json'),p6=sha(P6/'EXPERIMENT_LOCK.json'),
        encoder=sha(CODE.parent/'p6_3bc_fused/encoder.cu'),binary=sha(CACHE/'encoder.so')))
    print(total,total+extra,{k:len(v) for k,v in pools.items()})
if __name__=='__main__':freeze()
