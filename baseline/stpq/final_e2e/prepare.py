"""Export only final-stage input; existing source and downloads are untouched."""
import sys
import numpy as np
from .common import *
def main(ds):
    dest=CACHE/'input'/ds;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'MANIFEST.json').exists():return
    x,q,g,_,_,manifest=load(ds)
    for name,z in [('base',x),('query',q),('gt',g)]:
        np.save(dest/(name+'.npy'),z)
    dump(dest/'MANIFEST.json',dict(manifest,base_sha256=sha(x),query_sha256=sha(q),gt_sha256=sha(g)))
if __name__=='__main__':main(sys.argv[1])
