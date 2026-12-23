"""Replay two ATen FP32 reduction orders on the saved 768D rows using NumPy."""
from .common import *

def tree(a,width):
    # Reduce.cuh set_block_dimension, input_vectorized_thread_reduce_impl, block_x_reduce.
    groups=a.reshape(len(a),-1,width,4)
    s=np.zeros_like(groups[:,0])
    for block in groups.transpose(1,0,2,3):
        s+=block
    y=((s[:,:,0]+s[:,:,1])+s[:,:,2])+s[:,:,3]
    if width==64:
        y=y[:,:32]+y[:,32:]
    while y.shape[1]>1:
        y=y[:,0::2]+y[:,1::2]
    return y[:,0]

def main():
    f=read(OUT/'REGRESSION_VECTORS.json')
    seg=next(x for x in f['segments'] if x['d']==768)
    x=np.asarray(seg['input'],np.float32)
    cp=np.asarray(seg['center'],np.float32)[f['labels']]
    packed=np.asarray(seg['expected'],np.uint8)
    code=np.stack([packed&15,packed>>4],axis=2).reshape(x.shape)
    w=code.astype(np.float32)-7.5
    results={}
    for width in [32,64]:
        a=tree(w*x,width)/tree(w*w,width)
        t=tree(w*cp,width)*a
        results[width]=dict(scale=a,term=t)
    short=read(OUT/'ROW_COUNT_DIAGNOSTIC.json')[0]['diffs']
    for k in ('scale','term'):
        expected=np.asarray(seg['terms' if k=='term' else k],np.float32)
        assert np.array_equal(results[32][k],expected)
        diff=results[64][k]-expected
        assert np.count_nonzero(diff)==short[k]['n'] and np.max(abs(diff))==short[k]['max_abs']
        assert np.flatnonzero(diff)[0]==short[k]['first']
    header=PY.parent.parent/'lib/python3.10/site-packages/torch/include/ATen/native/cuda/Reduce.cuh'
    dump(OUT/'REDUCTION_REPLAY.json',dict(source=str(header),header_sha=sha(header),lane_widths=results,
        matching_fields=['32 lanes reproduce production reference','64 vs 32 reproduces small-batch count, maximum and first index']))
if __name__=='__main__':main()
