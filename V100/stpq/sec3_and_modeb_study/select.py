"""Base-only selection: imports no query/GT readers and no torch."""
from .common import *

def storage(meta,dims,bits):
    n=meta['n'];nn=meta['nonzero_n'];d=sum(dims);k=meta['nclusters']
    payload=nn*sum((w*b+7)//8+(4 if b not in (0,16) and w else 0) for w,b in zip(dims,bits))
    # Two FP16 biases; full square transform retained to match the P1 audit.
    total=payload+nn*4+nn*4+(k+1)*4+k*d*4+k*4+d*d*4+nn*8+(n-nn)*8
    return dict(resident_bytes=total,resident_mib=total/2**20,effective_bits_per_dim=8*total/(n*d),
                code_bits_per_dim=sum(w*b for w,b in zip(dims,bits))/d,mem_ratio_vs_rabitq=total/meta['cap_bytes'])

def describe(ds,meta,dims,bits,active,c):
    ev=np.array(meta['eigenvalues']);prefix=np.r_[0,ev.cumsum()];off=0;error=0.
    for w,b in zip(dims,bits):
        energy=prefix[off+w]-prefix[off];error+=energy*(1 if b==0 else (0 if b==16 else c[b]*4.**-b));off+=w
    uniform=c[8]*prefix[-1]*4.**-8
    key='_'.join(f'D{w}B{b}' for w,b in zip(dims,bits))+f'_S{active}'
    return dict(dataset=ds,config_id=key,dims=list(dims),bits=list(bits),active_segments=active,stage1_dim=sum(dims[:active]),
        stage1_energy_fraction=float(prefix[sum(dims[:active])]/prefix[-1]),theoretical_distortion=float(error),
        theoretical_ratio_vs_uniform8=float(error/uniform),**storage(meta,dims,bits))

def main():
    path=ROOT/'V100/stpq/p2a_validation/SPECTRA_ONLY.json';spectra=json.loads(path.read_text())
    lockpath=ROOT/'V100/stpq/p2a_validation/allocator/SELECTION_LOCK.json';old=json.loads(lockpath.read_text());c={int(k):v for k,v in old['constants'].items()}
    rows=[];configs={}
    for ds,meta in spectra.items():
        d=len(meta['eigenvalues']);pools={}
        for name,bits in [('B840',[8,4,0]),('A1684',[16,8,4])]:
            pool=[]
            for h in range(32,d+1,32):
                for m in range(0 if name=='B840' else 32,d-h+1,32):
                    f=d-h-m
                    if name=='A1684' and f<32:continue
                    pool.append(describe(ds,meta,[h,m,f],bits,1,c))
            pools[name]=pool
        specs=[('B840',b,.7,t) for b in [8.,7.5,7.,6.] for t in ['allow','keep','drop']]
        specs += [('A1684',b,e,'all_positive') for b in ([8.,8.5,9.,9.5] if ds=='LAION' else [8.]) for e in [0.,.7]]
        for scheme,budget,eta,tail in specs:
            pool=[r for r in pools[scheme] if r['code_bits_per_dim']<=budget+1e-12 and r['stage1_energy_fraction']+1e-15>=eta
                  and (tail!='keep' or r['dims'][2]==0) and (tail!='drop' or r['dims'][2]>=32)]
            row=dict(dataset=ds,scheme=scheme,budget=budget,eta=eta,tail_constraint=tail,n_feasible=len(pool),status='selected' if pool else 'infeasible')
            if pool:
                chosen=min(pool,key=lambda r:(r['theoretical_distortion'],r['resident_bytes'],r['dims']));row.update(chosen);configs[(ds,chosen['config_id'])]=chosen
            rows.append(row)
        auto=next(r for r in old['selections'] if r['dataset']==ds and r['eta']==.7)
        controls=[('B107_auto',auto['dims'],[10,8,7],2),('Uniform8',[d,0,0],[8,0,0],1)]
        frozen={'LAION':([128,128,256],[10,8,7],2),'COHERE':([192,192,384],[16,8,4],1),'GIST':([160,448,352],[16,8,4],1)}[ds]
        controls.append(('deployed_v3',*frozen))
        for name,dims,bits,active in controls:
            chosen=describe(ds,meta,dims,bits,active,c);configs[(ds,chosen['config_id'])]=chosen
            rows.append(dict(scheme=name,status='selected',budget=None,eta=None,tail_constraint='control',**chosen))
    result=dict(status='locked',rows=rows,unique_configs=list(configs.values()),source_sha256={str(path):file_sha(path),str(lockpath):file_sha(lockpath)},
        constants=c,queries_or_gt_read=False,zero_bit_distortion='full omitted energy; no codes/scales allocated',
        cap_definition='code bits per dimension, not total resident; ratios reported without silently filtering',
        selection_before_query_validation=True)
    dump(OUT/'SELECTION_LOCK.json',result);(OUT/'SELECTION_LOCK.sha256').write_text(file_sha(OUT/'SELECTION_LOCK.json')+'\n')
    csv_write(OUT/'SELECTED_GRID.csv',rows)
    print('Locked',len(rows),'labeled rows,',len(configs),'unique configs; infeasible',sum(r['status']=='infeasible' for r in rows))
    for ds in DATASETS:print(ds,len([r for r in configs.values() if r['dataset']==ds]))

if __name__=='__main__':main()
