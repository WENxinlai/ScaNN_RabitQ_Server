import numpy as np, cupy as cp, torch, json
from cuml.cluster import KMeans
from cuml.internals.input_utils import input_to_cuml_array
root='/home/lwx/'
a=np.load(root+'.cache/semantic_dedup_incremental/20261112_sift_nemo_cached_v1/nemo_k4000/partition_metadata.npz')
b=np.load(root+'.cache/semantic_dedup_incremental/20261022_calibration_v1/SIFT/base.npy',mmap_mode='r')
r=KMeans(n_clusters=4000,output_type='cupy'); r.cluster_centers_=input_to_cuml_array(cp.asarray(a['centers']),order='C').array; r.n_features_in_=128
m={x:[] for x in ['cupy','torch']}
for lo in range(0,len(b),16384):
    x=cp.asarray(np.asarray(b[lo:lo+16384]))
    for name in m:
        if name=='torch':
            t=torch.Tensor(x); z=cp.asarray(t/torch.norm(t,dim=1,keepdim=True))
        else:z=x/cp.linalg.norm(x,axis=1,keepdims=True)
        labels=cp.asnumpy(r.predict(z,convert_dtype=False))
        ids=np.flatnonzero(labels!=a['labels'][lo:lo+len(x)])
        m[name].extend([{'id':int(lo+i),'saved':int(a['labels'][lo+i]),'restored':int(labels[i])} for i in ids])
print(json.dumps(m))
