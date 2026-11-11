"""Official SemHash cross-dataset API with precomputed FP32 vectors."""
import time
import numpy as np


class PrecomputedEncoder:
    def __init__(self):
        self.query = None

    def encode(self, inputs, **kwargs):
        # Unique Q IDs prevent text-hash shortcuts; copies are inside request time.
        assert all(str(x).startswith('Q:') for x in inputs)
        positions = np.fromiter((int(x[2:]) for x in inputs),dtype=np.int64)
        return self.query[positions]


class SemHashRunner:
    def __init__(self, base):
        from semhash import SemHash
        self.encoder = PrecomputedEncoder()
        start=time.perf_counter()
        records=[f'S:{i}' for i in range(len(base))]
        self.instance=SemHash.from_embeddings(base, records, self.encoder, ann_backend='usearch')
        self.preparation=dict(build_s=time.perf_counter()-start,
            original_vectors_location='CPU normalized FP32', original_vectors_bytes=int(base.nbytes),
            backend='USearch', index_dtype=str(self.instance.index.backend.index.dtype),
            connectivity=16,expansion_add=128,first_candidates=100,dense_candidates=1000)
        assert len(self.instance.index.items)==len(base)
        assert self.instance.index.vectors.dtype==np.float32

    def query(self, query, expansion_search, tau):
        self.instance.index.backend.index.expansion_search=expansion_search
        start=time.perf_counter()
        self.encoder.query=query
        records=[f'Q:{i}' for i in range(len(query))]
        result=self.instance.deduplicate(records,threshold=tau)
        flags=np.zeros(len(query),dtype=bool)
        witnesses=np.full(len(query),-1,dtype=np.int64)
        scores=np.full(len(query),-np.inf,dtype=np.float64)
        for duplicate in result.filtered:
            i=int(duplicate.record[2:])
            assert duplicate.duplicate_of.startswith('S:') and not duplicate.exact
            flags[i]=True;witnesses[i]=int(duplicate.duplicate_of[2:]);scores[i]=duplicate.score
        elapsed=time.perf_counter()-start
        assert len(result.selected)+len(result.filtered)==len(query)
        return flags,elapsed,dict(witness=witnesses,scores=scores)
