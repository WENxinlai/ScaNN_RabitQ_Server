"""Probe-density, center-distance and partition-only coverage statistics."""
import argparse
import os
import torch
from .common import *
from baseline.stpq.equal_bit_offline.common import verified_inputs
from baseline.stpq.equal_bit_offline.evaluate import gpu
from baseline.stpq.fixed_cuvs_partition.ours import route

def summaries(values):
    a=np.asarray(values,dtype=np.float64)
    return dict(count=len(a),mean=float(a.mean()) if len(a) else None,
        median=float(np.median(a)) if len(a) else None,
        p90=float(np.percentile(a,90)) if len(a) else None,
        p99=float(np.percentile(a,99)) if len(a) else None,
        maximum=float(a.max()) if len(a) else None)

def partitions(ds,c,l,hashes):
    yield 'fixed_native',c,l,dict(kind='original_native_cuvs',centers_sha256=array_sha(c),labels_sha256=array_sha(l))
    cc,ll,meta=sphere_partition(ds);yield 'P2B_spherical',cc,ll,meta
    if ds!='GIST':
        path=SPHERICAL/ds/'cuvs/partition.npz';z=np.load(path)
        ref=ROOT/'V100/e2e_dedup_v3/runs'/f'{ds}_ours_cuvs'/'BUILD.json';j=json.loads(ref.read_text())
        for key in ['centers','labels']:assert array_sha(z[key])==j[key+'_sha256']
        yield 'P2B_euclidean',z['centers'],z['labels'],dict(path=str(path),source=str(ref),source_sha256=file_sha(ref),
            centers_sha256=array_sha(z['centers']),labels_sha256=array_sha(z['labels']),metadata=j['partition_metadata'])

@torch.no_grad()
def main(ds):
    configure();dest=OUT/'observations'/ds;dest.mkdir(parents=True,exist_ok=True)
    arrays,native_c,native_l,pairs,hashes=verified_inputs(ds)
    x,q=map(gpu,arrays[:2]);gt=np.asarray(arrays[2])[:,:10];gtt=gpu(gt).long()
    top1=(q*x[gtt[:,0]]).sum(1).cpu().numpy();zero=(x.square().sum(1)==0).cpu().numpy()
    out=[]
    for name,cc,ll,provenance in partitions(ds,native_c,native_l,hashes):
        print(ds,name,flush=True);c=gpu(cc);labels=gpu(ll).long();sizes=np.bincount(ll,minlength=len(c))
        # Include the ten zero rows in raw partition geometry, separately report
        # the nonzero-only geometry and the actually encoded candidate workload.
        encoded_sizes=np.bincount(np.asarray(ll)[~zero],minlength=len(c))
        s1=s2=n1=n2=0.;count=0
        for st in range(0,len(x),16384):
            en=min(len(x),st+16384);r=x[st:en].double()-c[labels[st:en]].double();norm=r.square().sum(1).sqrt()
            mask=torch.as_tensor(~zero[st:en],device='cuda');s1+=float(norm.sum());s2+=float(norm.square().sum())
            n1+=float(norm[mask].sum());n2+=float(norm[mask].square().sum());count+=int(mask.sum())
        geometry=dict(mean_residual_norm=s1/len(x),mean_squared_residual_norm=s2/len(x),
            nonzero_mean_residual_norm=n1/count,nonzero_mean_squared_residual_norm=n2/count,
            all_rows=len(x),nonzero_rows=count)
        cl,_=route(c,c.square().sum(1),q,96);cl=cl.cpu().numpy()
        gt_centers=c[labels[gtt[:,0]]];nearest=c[gpu(cl[:,0]).long()]
        dist_gt=(q.double()-gt_centers.double()).square().sum(1).sqrt().cpu().numpy()
        dist_nearest=(q.double()-nearest.double()).square().sum(1).sqrt().cpu().numpy()
        distances=[];sharing=[]
        for nq in ([1000] if ds=='GIST' else [1000,10000]):
            for group,mask in [('all',np.ones(nq,bool)),('top1_similarity_ge_0.90',top1[:nq]>=.90)]:
                distances.append(dict(query_count=nq,group=group,gt_top1_cluster=summaries(dist_gt[:nq][mask]),
                    nearest_L2_center=summaries(dist_nearest[:nq][mask])))
            for tc in [32,64,96]:
                # Re-evaluate each exact route budget to retain topk's boundary
                # and tie behavior, rather than truncating an unspecified order.
                selected,_=route(c,c.square().sum(1),q[:nq],tc);selected=selected.cpu().numpy()
                hits=np.bincount(selected.ravel(),minlength=len(c));active=hits>0
                work=hits.astype(np.int64)*sizes;encoded_work=hits.astype(np.int64)*encoded_sizes
                gt_labels=np.asarray(ll)[gt[:nq]];covered=(selected[:,:,None]==gt_labels[:,None,:]).any(1)
                hot=[]
                for threshold in [16,32,64]:
                    mask=hits>=threshold
                    hot.append(dict(threshold=threshold,clusters=int(mask.sum()),
                        fraction_of_active_clusters=float(mask.sum()/active.sum()),
                        fraction_of_all_clusters=float(mask.mean()),
                        fraction_of_logical_vector_work=float(work[mask].sum()/work.sum()),
                        fraction_of_encoded_vector_work=float(encoded_work[mask].sum()/encoded_work.sum())))
                sharing.append(dict(query_count=nq,top_c=tc,total_probes=int(hits.sum()),active_clusters=int(active.sum()),
                    queries_per_active_cluster=summaries(hits[active]),logical_scanned_vectors=int(work.sum()),
                    mean_scanned_vectors_per_query=float(work.sum()/nq),encoded_scanned_vectors=int(encoded_work.sum()),
                    candidate_gt10_hits=int(covered.sum()),candidate_gt10_coverage=float(covered.mean()),
                    hot_clusters=hot,query_hits_by_cluster=hits.tolist(),route_sha256=array_sha(selected)))
        out.append(dict(partition=name,provenance=provenance,geometry=geometry,
            cluster_sizes=sizes.tolist(),encoded_cluster_sizes=encoded_sizes.tolist(),distances=distances,sharing=sharing))
        del c,labels,gt_centers,nearest
    pairs_out=[]
    a=next(p for p in out if p['partition']=='P2B_spherical')
    b=next(p for p in out if p['partition']==('fixed_native' if ds=='GIST' else 'P2B_euclidean'))
    for aa,bb in zip(a['sharing'],b['sharing']):
        assert (aa['query_count'],aa['top_c'])==(bb['query_count'],bb['top_c'])
        pairs_out.append(dict(dataset=ds,query_count=aa['query_count'],top_c=aa['top_c'],
            comparison_scope='cross_round_uncontrolled' if ds=='GIST' else 'same_round_P2B_paired',
            spherical_gt10_coverage=aa['candidate_gt10_coverage'],euclidean_gt10_coverage=bb['candidate_gt10_coverage'],
            coverage_difference_pp=100*(aa['candidate_gt10_coverage']-bb['candidate_gt10_coverage']),
            spherical_mean_scanned_vectors=aa['mean_scanned_vectors_per_query'],euclidean_mean_scanned_vectors=bb['mean_scanned_vectors_per_query'],
            spherical_mean_residual_norm=a['geometry']['mean_residual_norm'],euclidean_mean_residual_norm=b['geometry']['mean_residual_norm']))
    archives=[]
    for path in [ROOT/'V100/e2e_dedup_v3/PARTITION_ABLATION.csv',ROOT/'V100/spherical_cuda_p3b/QUALITY_CHECK.csv']:
        rows=list(csv.DictReader(path.open()));archives.append(dict(path=str(path),sha256=file_sha(path),rows=[r for r in rows if r.get('dataset')==ds]))
    dump(dest/'RESULT.json',dict(dataset=ds,hashes=hashes,partitions=out,partition_comparison=pairs_out,archive_context=archives,
        distinction='Cluster query counts are not block occupancy, physical DRAM reads or measured throughput.',
        zero_vector_rule='Raw cluster sizes include zero rows; encoded work excludes them. Candidate coverage does not model global zero merge.'))
    csv_write(dest/'PARTITION_COMPARISON.csv',pairs_out)
    dump(dest/'COMPLETE.json',dict(status='complete',dataset=ds,source_sha256=file_sha(Path(__file__))))

if __name__=='__main__':
    os.sched_setaffinity(0,set(range(16,24)));p=argparse.ArgumentParser();p.add_argument('dataset');main(p.parse_args().dataset)
