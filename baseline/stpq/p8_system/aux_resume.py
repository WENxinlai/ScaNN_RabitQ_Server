"""Standalone archive appendix. Same GPU-resident auxiliary timing as FINAL_STAGE2."""
import os,sys
ENV="/home/lwx/.conda/envs/cuvs_env"
if __name__=="__main__" and sys.prefix!=ENV:
    os.execv(ENV+"/bin/python",[ENV+"/bin/python","-Bu","-m",__spec__.name,*sys.argv[1:]])
from .common import *
import gc,itertools,traceback

def run(d):
    locked('SELECTOR_LOCK')
    i=locked(d+'/INPUT')['input']
    if d in ('COHERE','GIST'):
        import csv
        src=ROOT/'V100/e2e_final'/('stage2_text' if d=='COHERE' else 'stage2_local')
        source=src/'ALL_QUERY_POINTS.csv'
        rows=[r for r in csv.DictReader(source.open()) if r['dataset']==d and int(r['batch'])==i['batch'] and r['method'] in ('cagra','flat','pq')]
        assert len(rows)==129
        proof=locked(d+'/TEST')
        assert proof['query']==locked('EXPERIMENT_LOCK')['formal'][d]['query_hash']
        seal(d+'/AUX',dict(source=str(source),sha=sha(source),rows=rows,history=True))
        return
    import cupy as cp
    import rmm
    from rmm.allocators.cupy import rmm_cupy_allocator
    from cuvs.neighbors import ivf_flat,ivf_pq,cagra
    cp.cuda.set_allocator(rmm_cupy_allocator)
    path=CACHE/d
    if d=='DBPEDIA':
        x=np.load(path/'base.npy',mmap_mode='r')
        q=np.load(path/'queries.npy')
    else:
        x=np.load(i['base'],mmap_mode='r')
        q=np.load(Path(i['partition']).parent/'query.npy')
    g=np.load(Path(i['partition']).parent/'gt.npz')['ids'][:,:10]
    form=locked('EXPERIMENT_LOCK')['formal'][d]
    assert ah(x)==i['base_hash'] and ah(q)==form['query_hash'] and ah(g)==form['gt_hash']
    x=cp.asarray(x);q=cp.asarray(q)
    def sync():
        cp.cuda.runtime.deviceSynchronize()
        return time.perf_counter()
    def check():
        uuid=os.environ['CUDA_VISIBLE_DEVICES']
        ps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        assert all(int(x.split(',')[1])==os.getpid() for x in ps.splitlines() if uuid in x)
    records=[]
    for label,module in [('flat',ivf_flat),('pq',ivf_pq),('cagra',cagra)]:
        target=d+'/AUX_'+label
        if (OUT/(target+'.json')).exists():
            records.extend(locked(target)['rows']);continue
        check()
        if label=='cagra':
            build=dict(metric='inner_product',intermediate_graph_degree=64,graph_degree=32,build_algo='nn_descent',nn_descent_niter=20)
            grid=[dict(itopk_size=t,max_iterations=m,search_width=w) for t,m,w in itertools.product([32,64,128,256,512,1024],[16,32,64,128,0],[1,2,4])]
        else:
            build=dict(metric='inner_product',n_lists=2000,kmeans_n_iters=20,add_data_on_build=True)
            if label=='pq':
                build.update(kmeans_trainset_fraction=.5,pq_bits=8,pq_dim=x.shape[1],codebook_kind='subspace',force_random_rotation=False)
                grid=[dict(n_probes=c,lut_dtype=t,internal_distance_dtype='float32',coarse_search_dtype='float32',max_internal_batch_size=4096) for t in ['float32','float16'] for c in TCS]
            else:
                build.update(kmeans_trainset_fraction=1.,adaptive_centers=False)
                grid=[dict(n_probes=c) for c in TCS]
        rows=[dict(dataset=d,method=label,batch=len(q),parameters=o,times=[],hits=[]) for o in grid]
        for k,row in enumerate(rows):
            prior=d+'/slots/'+label+'_'+str(k)+'_'
            for slot in (0,1):
                checkpoint=prior+str(slot)
                if (OUT/(checkpoint+'.json')).exists():
                    saved=locked(checkpoint)
                    assert saved['parameters']==row['parameters']
                    row.update(saved)
        idx=None
        try:
            idx=module.build(module.IndexParams(**build),x);sync()
            for dr in (1,-1):
                check()
                for k in (range(len(rows)) if dr==1 else reversed(range(len(rows)))):
                    row=rows[k]
                    if len(row['hits'])>(0 if dr==1 else 1) or 'error' in row:continue
                    checkpoint=d+'/slots/'+label+'_'+str(k)+'_'+str(int(dr<0))
                    print(d,label,k,dr,round(time.time(),3),flush=True)
                    try:
                        def query():
                            pars=module.SearchParams(**{k:(getattr(np,v) if k.endswith('_dtype') else v) for k,v in row['parameters'].items()})
                            dist,ids=module.search(pars,idx,q,10)
                            return cp.asarray(ids),cp.asarray(dist)
                        for _ in range(2):query()
                        sync()
                        for _ in range(3):
                            start=time.perf_counter()
                            for _ in range(3):query()
                            row['times'].append((sync()-start)/3)
                        ids=cp.asnumpy(query()[0])
                        assert ((ids>=0)&(ids<len(x))).all()
                        row['hits'].append(int((ids[:,:,None]==g[:,None,:]).any(2).sum()))
                    except Exception as e:row['error']=str(e)[:300]
                    seal(checkpoint,row)
        except Exception:
            for row in rows:row['error']=traceback.format_exc()[-500:]
        finally:
            del idx;gc.collect()
        for row in rows:
            if 'error' not in row:row.update(qps=len(q)/np.mean(row['times']),recall=np.mean(row['hits'])/g.size)
        check();seal(target,dict(build=build,rows=rows))
        records.extend(rows)
    seal(d+'/AUX',dict(rows=records,history=False,uuid=os.environ['CUDA_VISIBLE_DEVICES']))
if __name__=='__main__':run(sys.argv[1])
