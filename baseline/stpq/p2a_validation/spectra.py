"""Export ONLY eigenvalues + storage metadata. Never open query/GT arrays."""
import json
import numpy as np
from .common import *

def main():
    spectra={};provenance={}
    for ds in DATASETS:
        folder=ROOT/'.cache/stpq/equal_bit_offline'/ds;path=folder/'pca.npz'
        manifest=json.loads((folder/'pca_manifest.json').read_text());assert file_sha(path)==manifest['file_sha256']
        with np.load(path) as f:ev=f['eigenvalues'].copy()
        assert ev.ndim==1 and np.isfinite(ev).all() and (np.diff(ev)<=0).all() and (ev>=0).all()
        old=ROOT/('V100/stpq/p1b_laion_sc_gpu' if ds=='LAION' else 'V100/stpq/p1a_tri_tier_gpu')/ds/'INDEX_AUDIT.json'
        cap=round(json.loads(old.read_text())['native_resident_mib']*2**20)
        n=990448 if ds=='LAION' else 1000000
        spectra[ds]=dict(eigenvalues=ev.tolist(),n=n,nonzero_n=n-(10 if ds=='GIST' else 0),nclusters=2000,cap_bytes=cap,alignment=32)
        provenance[ds]=dict(pca_file=str(path),pca_file_sha256=file_sha(path),eigenvalues_sha256=array_sha(ev),storage_source=str(old),storage_source_sha256=file_sha(old),
            eigenvalue_construction='100000 base-only residual samples, seed100, FP64 uncentered second moment; descending eigh',
            base_sha256=manifest['inputs']['base_sha256'],centers_sha=manifest['inputs']['centers_sha'],labels_sha=manifest['inputs']['labels_sha'],query_or_gt_arrays_opened=False)
    dump(OUT/'SPECTRA_ONLY.json',spectra);dump(OUT/'SPECTRA_PROVENANCE.json',provenance)
if __name__=='__main__':main()
