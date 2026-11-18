"""Prepare shared normalized input and manifests; never construct an index."""
import json
import sys
import numpy as np
from .common import ROOT, RUN, CACHE, DATASETS, dump, digest


def main():
    sys.path.insert(0, str(ROOT/'baseline'))
    from benchmark_similarity_join import load_base, normalize, fingerprint
    paths = {
        'SIFT': ('SIFT/sift_base.fvecs', 'SIFT/sift_query.fvecs'),
        'T2I': ('Text2Image/base.1M.fbin', 'Text2Image/query.public.100K.fbin'),
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    records = {}
    for name in DATASETS:
        target = CACHE/name
        target.mkdir(exist_ok=False)
        if name == 'LAION':
            prior = ROOT/'.cache/anns_confirmed/LAION/run_20260914_final'
            x = np.load(prior/'base.npy', allow_pickle=False)
            q = np.load(prior/'query.npy', allow_pickle=False)
            meta = json.loads((prior/'gt.json').read_text())
            source = str(prior/'manifest.json')
        else:
            x, q = [normalize(load_base(ROOT/p, n)) for p, n in zip(paths[name], [1000000, 10000])]
            prior = ROOT/f'.cache/anns_confirmed/{name}_cosine_gt.npz'
            with np.load(prior, allow_pickle=False) as f:
                meta = json.loads(str(f['metadata']))
            source = str(prior)
        assert x.shape == (1000000, {'SIFT':128, 'T2I':200, 'LAION':512}[name])
        assert fingerprint(x) == meta['base_sha256']
        assert fingerprint(q) == meta['query_sha256']
        assert x.dtype == np.float32 and np.isfinite(x).all()
        file = target/'base.fbin'
        with file.open('xb') as f:
            np.asarray(x.shape, dtype='<i4').tofile(f)
            x.tofile(f)
        # Small independent queries are used only for output-validity checks.
        np.save(target/'query.npy', q[:16], allow_pickle=False)
        records[name] = dict(base_path=str(file), base_sha256=fingerprint(x),
            file_sha256=digest(file), query_path=str(target/'query.npy'),
            query_sha256=fingerprint(q[:16]), shape=list(x.shape), source_manifest=source)
        dump(RUN/'DATA.json', records)
        print(f'{name} input verified and prepared', flush=True)
        del x, q


if __name__ == '__main__':
    main()
