"""Untimed native smoke diagnosis. Stable IDs and identical vectors are separate tests."""
from .bench import *

def main(ds):
    assert ds=='GIST'
    inp=inputs(ds)
    ref=None
    out=[]
    root=OUT/ds
    hashes={r['ids_sha256'] for r in read(root/'FORMAL.json') if r['window']!='C' and r['version']==NATIVE}
    for w in ['A','B','D0']:
        for repeat in range(4):
            exclusive()
            pre=prepare(inp,NATIVE,w)
            obj=operation(inp,NATIVE,w,pre)
            idx,mp,z=obj['idx'],obj['mp'],obj['zeros']
            try:
                if w=='A':idx.finish()
                assert torch.equal(idx.labels().long(),inp.l[mp])
                ids=native.query(idx,inp.q,mp,z,64)
                assert ((ids>=0)&(ids<len(inp.x))).all()
                if ref is None:ref=ids.clone()
                mism=ids!=ref
                vv=(inp.x[ids]!=inp.x[ref]).any(2)
                a=ids.cpu().numpy()
                out.append(dict(window=w,repeat=repeat,ordered_mismatches=int(mism.sum()),
                    set_row_mismatches=int((ids.sort(1).values!=ref.sort(1).values).any(1).sum()),
                    vector_mismatches=int(vv.sum()),hash=ah(a),ids=a.tolist()))
            finally:
                p6.release(obj)
                del pre,idx
    dump(root/'NATIVE_TIE_CHECK.json',dict(rows=out,formal_hashes=len(hashes),also_observed=len(hashes & {r['hash'] for r in out})))
if __name__=='__main__':execute('ties',main)
