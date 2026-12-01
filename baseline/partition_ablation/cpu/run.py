"""Official ScaNN partition quality; CPU only. No query-speed benchmark."""
import argparse, json, os, time, hashlib
from pathlib import Path
import numpy as np
from google.protobuf import text_format
import scann
from scann.proto import scann_pb2, partitioning_pb2
from scann.partitioning import partitioner_pb2
from baseline.partition_ablation.common import load_data, dump, sha, ROOT

RUN=ROOT/'V100/partition_ablation/20261201_cpu_t2i_v1'
CACHE=ROOT/'.cache/partition_ablation/20261201_cpu_t2i_v1'
METHODS=['ordinary','spherical','avq']  # installed GREEDY_BALANCED aborts; see audit

def build(x,method,k,iters,folder):
    eta=(.1**2)*(x.shape[1]-1)/(1-.1**2)
    builder=scann.scann_ops_pybind.builder(x,10,'dot_product').tree(k,min(8,k),
        training_sample_size=len(x),training_iterations=iters,
        spherical=method=='spherical',avq=eta if method=='avq' else None,
        quantize_centroids=False,random_init=True).score_brute_force(False)
    config=scann_pb2.ScannConfig();text_format.Parse(builder.create_config(),config)
    config.partitioning.clustering_seed=100
    if method=='balanced':config.partitioning.balancing_type=partitioning_pb2.PartitioningConfig.GREEDY_BALANCED
    start=time.perf_counter()
    s=scann.scann_ops_pybind.create_searcher(x,text_format.MessageToString(config),8)
    elapsed=time.perf_counter()-start
    folder.mkdir(parents=True,exist_ok=True);s.serialize(str(folder))
    p=partitioner_pb2.SerializedPartitioner();p.ParseFromString((folder/'serialized_partitioner.pb').read_bytes())
    root=p.kmeans.kmeans_tree.root
    assert len(root.centers)==k and len(root.children)==k
    c=np.empty((k,x.shape[1]),dtype=np.float32)
    for center,child in zip(root.centers,root.children):
        assert not child.children and 0<=child.leaf_id<k
        c[child.leaf_id]=list(center.float_dimension or center.dimension)
    labels=np.load(folder/'datapoint_to_token.npy').astype(np.int64)
    assert labels.shape==(len(x),) and labels.min()>=0 and labels.max()<k
    assert np.isfinite(c).all()
    np.savez(folder/'partition.npz',centers=c,labels=labels)
    (folder/'config.pbtxt').write_text(text_format.MessageToString(config))
    return s,c,labels,dict(preparation_s=elapsed,centers_sha256=sha(c),labels_sha256=sha(labels),
        eta=eta if method=='avq' else None,config=text_format.MessageToString(config),
        cluster_min=int(np.bincount(labels,minlength=k).min()),cluster_max=int(np.bincount(labels,minlength=k).max()))

def route(q,c):
    return np.argsort(-(q@c.T),axis=1,kind='stable')

def recall(a,b):
    return np.mean([len(set(u)&set(v))/10 for u,v in zip(a,b)])

def smoke():
    rng=np.random.default_rng(100);x=rng.normal(size=(2048,32)).astype('float32');x/=np.linalg.norm(x,axis=1)[:,None]
    q=rng.normal(size=(19,32)).astype('float32');q/=np.linalg.norm(q,axis=1)[:,None]
    records=[];alllabels={}
    for method in METHODS:
        s,c,labels,meta=build(x,method,8,4,CACHE/'smoke'/method)
        order=route(q,c);scores=q@x.T
        for budget in [2,8]:
            ids,ds=s.search_batched(q,leaves_to_search=budget)
            mask=np.any(labels[None,:,None]==order[:,:budget][:,None,:],axis=2)
            oracle=np.where(mask,scores,-np.inf)
            ref=np.argsort(-oracle,axis=1)[:,:10]
            assert recall(ids,ref)==1.,(method,budget,recall(ids,ref))
            assert np.max(np.abs(np.take_along_axis(scores,ids,1)-ds))<3e-6
        alllabels[method]=labels
        records.append(dict(method=method,**meta,official_vs_exported_recall=1.))
    dump(RUN/'SMOKE.json',dict(status='passed',records=records,
        ordinary_avq_equal_labels=bool(np.array_equal(alllabels['ordinary'],alllabels['avq']))))

def quality(x,q,gt,c,labels,budgets,out):
    # Full FP32 scores are an independent quality oracle, outside build timing.
    # Reuse top1024 exact scores, certified sufficient for each candidate set;
    # fall back to full candidate scoring whenever fewer than10 survive.
    oracle_path=CACHE/'oracle_top1024.npz'
    if oracle_path.exists():z=np.load(oracle_path);oi=z['ids'];assert str(z['query_sha256'])==sha(q) and str(z['base_sha256'])==sha(x)
    else:
        oi=np.empty((len(q),1024),dtype=np.int32)
        for a in range(0,len(q),16):
            scores=q[a:a+16]@x.T
            idx=np.argpartition(-scores,1023,axis=1)[:,:1024]
            vals=np.take_along_axis(scores,idx,1)
            oi[a:a+len(scores)]=np.take_along_axis(idx,np.argsort(-vals,axis=1),axis=1)
            if a%512==0: print('oracle',a,flush=True)
        np.savez(oracle_path,ids=oi,base_sha256=sha(x),query_sha256=sha(q))
    ranks=np.empty((len(q),len(c)),dtype=np.int32)
    orders=route(q,c);ranks[np.arange(len(q))[:,None],orders]=np.arange(len(c))[None,:]
    gt_ranks=np.take_along_axis(ranks,labels[gt[:,:10]],axis=1)
    oracle_ranks=np.take_along_axis(ranks,labels[oi],axis=1)
    counts=np.bincount(labels,minlength=len(c));scan=np.cumsum(counts[orders],axis=1)
    rows=[];fall=0
    for budget in budgets:
        rec=np.empty(len(q));pred=np.empty((len(q),10),dtype=np.int32)
        for i in range(len(q)):
            choices=oi[i][oracle_ranks[i]<budget][:10]
            if len(choices)<10:
                valid=np.flatnonzero(ranks[i,labels]<budget);vals=x[valid]@q[i]
                choices=valid[np.argsort(-vals)[:10]];fall+=1
            assert len(choices)==10
            pred[i]=choices;rec[i]=len(set(choices)&set(gt[i,:10]))/10
        np.save(CACHE/out.stem/f'neighbors_c{budget}.npy',pred)
        for batch in [1000,10000]:
            rows.append(dict(batch=batch,top_c=budget,recall=float(rec[:batch].mean()),
                candidate_coverage=float((gt_ranks[:batch]<budget).mean()),
                scanned_mean=float(scan[:batch,budget-1].mean()),scanned_p95=float(np.quantile(scan[:batch,budget-1],.95))))
        dump(out,dict(status='running',rows=rows,oracle_fallbacks=fall));print('quality',budget,flush=True)
    return rows,fall

def main():
    a=argparse.ArgumentParser();a.add_argument('--smoke',action='store_true');a.add_argument('--method',choices=METHODS);args=a.parse_args()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8]);CACHE.mkdir(parents=True,exist_ok=True)
    if args.smoke:smoke();return
    x,q,gt,_,meta=load_data();out=RUN/f'{args.method}.json';assert not out.exists()
    dump(out,dict(status='building',method=args.method,input=meta))
    s,c,l,buildmeta=build(x,args.method,2000,100,CACHE/args.method)
    dump(RUN/f'{args.method}_build.json',dict(method=args.method,**buildmeta))
    del s
    budgets=sorted({r['top_c'] for r in json.loads((ROOT/'V100/partition_ablation/20261201_t2i_v1/ALL_QUERY_POINTS.json').read_text())})
    rows,fall=quality(x,q,gt,c,l,budgets,out)
    dump(out,dict(status='complete',method=args.method,input=meta,build=buildmeta,rows=rows,oracle_fallbacks=fall))

if __name__=='__main__':main()
