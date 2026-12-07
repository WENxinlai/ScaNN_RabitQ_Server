"""Export only final-stage input; existing source and downloads are untouched."""
import sys
import numpy as np
from .common import *
def main(ds):
    dest=CACHE/'input'/ds;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'MANIFEST.json').exists():return
    x,q,g,_,_,manifest=load(ds)
    for name,z in [('base',x),('query',q),('gt',g)]:
        target=dest/(name+'.npy')
        if ds in ('COHERE','OPENAI') and name in ('base','query'):
            source=ROOT/'.cache/e2e_final/stage1'/ds/('base.npy' if name=='base' else 'test.npy')
            if not target.exists():target.symlink_to(source)
            assert target.resolve()==source.resolve()
        else:np.save(target,z)
    dump(dest/'MANIFEST.json',dict(manifest,base_sha256=sha(x),query_sha256=sha(q),gt_sha256=sha(g)))
if __name__=='__main__':main(sys.argv[1])
