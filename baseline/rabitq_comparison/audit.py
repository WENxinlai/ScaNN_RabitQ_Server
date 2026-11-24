"""CPU FP64 representation audit. No performance timing and no Recall claims."""
import numpy as np
from .common import dump


def distribution(values):
    values=np.asarray(values,dtype=np.float64)
    if not len(values): return None
    assert np.isfinite(values).all()
    return dict(mean=float(values.mean()),min=float(values.min()),max=float(values.max()),
                p50=float(np.quantile(values,.5)),p95=float(np.quantile(values,.95)),p99=float(np.quantile(values,.99)))


def audit(prefix,base,centers,labels,samples,queries,method):
    prefix=str(prefix)
    n,d=map(int,np.fromfile(base,'<i4',count=2)); D=(d+63)//64*64
    ids=np.fromfile(samples,'<u4')
    allx=np.memmap(base,dtype='<f4',offset=8,shape=(n,d),mode='r')
    allc=np.fromfile(centers,'<f4').reshape(-1,d); labels=np.fromfile(labels,'<u4')
    x=np.pad(allx[ids].astype(np.float64),((0,0),(0,D-d)))
    c=np.pad(allc[labels[ids]].astype(np.float64),((0,0),(0,D-d)))
    q=np.pad(np.load(queries,allow_pickle=False)[:len(ids)].astype(np.float64),((0,0),(0,D-d)))
    P=np.fromfile(prefix+'.rotation.f32','<f4').reshape(D,D).astype(np.float64)
    codes=np.fromfile(prefix+'.codes.u8','u1').reshape(len(ids),D); y=codes.astype(np.float64)-127.5
    factors=np.fromfile(prefix+'.factors.f32','<f4').reshape(len(ids),2).astype(np.float64)
    actual_rotated=np.fromfile(prefix+'.rotated.f32','<f4').reshape(len(ids),D)
    rotation_error=float(np.max(np.abs(actual_rotated-x@P)))
    assert rotation_error<3e-5, ('rotation convention',rotation_error)
    orthogonal_error=float(np.max(np.abs(P.T@P-np.eye(D))))
    assert orthogonal_error<3e-5, orthogonal_error
    r=(x-c)@P; L=np.linalg.norm(r,axis=1); valid=L>1e-8
    o=np.divide(r,L[:,None],out=np.zeros_like(r),where=valid[:,None])
    g=np.sum(y*o,axis=1); ynorm=np.linalg.norm(y,axis=1)
    assert (g[valid]>0).all() and np.isfinite(factors).all()
    ip_yq=np.sum(y*(q@P),axis=1)
    if method.startswith('cuvs'):
        # Exactly the native full-code L2 algebra, converted to IP for shared audit.
        distance=factors[:,0]+np.sum((q-c)**2,axis=1)+factors[:,1]*ip_yq
        estimated=(np.sum(x*x,axis=1)+np.sum(q*q,axis=1)-distance)/2
        expected_rescale=np.divide(-2*L,g,out=np.zeros_like(L),where=valid)
        factor_error=np.abs(factors[:,1]-expected_rescale)/np.maximum(np.abs(expected_rescale),1e-8)
        # Verify exported packed codes and factors agree on their representation.
        assert np.max(factor_error[valid])<.005, ('code/factor mismatch',float(np.max(factor_error[valid])))
        expected_add=L*L+np.divide(2*L*np.sum((c@P)*y,axis=1),g,out=np.zeros_like(L),where=valid)
        assert np.max(np.abs(expected_add[valid]-factors[valid,0]))<.005
    else:
        estimated=np.sum(c*q,axis=1)+factors[:,0]*factors[:,1]*ip_yq
        expected_scale=np.divide(1,g,out=np.zeros_like(g),where=valid)
        factor_error=np.abs(factors[:,0]-expected_scale)/np.maximum(np.abs(expected_scale),1e-8)
        assert np.max(factor_error[valid])<.005
    exact=np.sum(x*q,axis=1); error=estimated-exact
    assert np.isfinite(estimated).all()
    result=dict(status='passed',sample_count=len(ids),zero_residual_count=int((~valid).sum()),
        rotation_max_error=rotation_error,orthogonality_max_error=orthogonal_error,
        direction_alignment=distribution(g[valid]/ynorm[valid]),factor_relative_error=distribution(factor_error[valid]),
        ip_signed_error=distribution(error),ip_abs_error=distribution(np.abs(error)),
        ip_rmse=float(np.sqrt(np.mean(error**2))),
        note='FP64 audit of stored factors and full codes; no FP16 query kernel/LUT/selection simulated; random pairs are not ANN Recall')
    dump(prefix+'.audit.json',result)
    return result
