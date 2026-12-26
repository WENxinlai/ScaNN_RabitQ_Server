"""Independent CPU audit of fresh partitions. No candidate scores or query labels."""
from .gpu import bins,stable
from .common import *

def pick(ids,a):
    n=128
    count=np.bincount(a)
    quota=count*n//len(ids)
    quota[np.argsort(-(count*n%len(ids)),kind='stable')[:n-quota.sum()]]+=1
    out=[]
    for j,k in enumerate(quota):
        row=ids[a==j]
        out.extend(row[np.argsort(stable(row,100),kind='stable')[:k]])
    return np.asarray(out,dtype='int64')

def stats_for(x,ids,labels,centers,indices):
    sizes=bins(np.bincount(labels[ids])[labels[ids]])
    dist=[]
    for j in range(0,len(ids),4096):
        r=ids[j:j+4096]
        rows=x[r] if indices is None else x[indices[r]]
        if indices is not None:
            rows=rows/np.maximum(np.linalg.norm(rows,axis=1,keepdims=True),1e-12)
        delta=rows-centers[labels[r]]
        dist.append(np.einsum('ij,ij->i',delta,delta))
    return {'size':pick(ids,sizes),'joint':pick(ids,4*sizes+bins(np.concatenate(dist)))}

def audit():
    lock75('SELECTOR_LOCK')
    rows=[]
    for d in DATASETS:
        i=lock75(d+'/INPUT')
        x=np.load(i['base'],mmap_mode='r')
        indices=np.load(i['base_ids']) if 'base_ids' in i else None
        ids=np.arange(i['meta']['n'])
        if i['meta']['nonzero_n']!=len(ids):
            ids=ids[np.flatnonzero(np.any(x,axis=1))]
        assert len(ids)==i['meta']['nonzero_n']
        old=read(OUT/d/'TRACE.json')
        samples={z['scheme']:np.asarray(z['ids']) for z in old['samples'] if z['n']==128 and z['seed']==100}
        assert np.array_equal(samples['random'],ids[np.random.default_rng(100).choice(len(ids),512,replace=False)[:128]])
        pca_ids=ids[np.random.default_rng(100).choice(len(ids),100000,replace=False)]
        with np.load(i['partition']) as z:labels=z['labels'].astype('int64');centers=z['centers']
        with np.load(i['pca']) as z:p=z['p'];ev=z['eigenvalues']
        for j in range(6):
            if j:
                path=CACHE/d/f'state_{j}.npz'
                build=next(r for r in lock75(d+f'/BUILD_{j}')['paths'] if r['way']=='auto')
                assert sha(path)==build['state_hash']
                with np.load(path) as z:
                    b=z['labels'].astype('int64');c=z['centers'];proj=z['p'];sp=z['ev']
                assert ah(c)==build['centers'] and ah(proj)==build['pca']
            else:b=labels;c=centers;proj=p;sp=ev
            cross=(p.T@proj)**2
            joint=np.bincount(2000*labels[ids]+b[ids],minlength=4000000).reshape(2000,2000)
            got=stats_for(x,ids,b,c,indices)
            row=dict(dataset=d,trial=j,random128_hash=ah(samples['random']),pca_sample_hash=ah(pca_ids),random_overlap=1.,
                label_purity=joint.max(1).sum()/len(ids),reverse_purity=joint.max(0).sum()/len(ids),
                spectral_change=np.linalg.norm(sp-ev)/np.linalg.norm(ev),axis_overlap=np.diag(cross).mean())
            for k,v in got.items():row[k+'_overlap']=len(set(samples[k])&set(v))/128
            for h in [32,96,128,192,224]:
                row['subspace_'+str(h)]=cross[:h,:h].sum()/h
                row['gap_'+str(h)]=(sp[h-1]-sp[h])/max(sp[h-1],1e-30)
            rows.append(row)
        print(d,rows[-6]['size_overlap'],rows[-6]['joint_overlap'],flush=True)
    csv_write(OUT/'SAMPLE_DRIFT.csv',rows)
if __name__=='__main__':audit()
