"""CPU-only data preparation, retaining the exact prior T2I/cosine fingerprints."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from common import ROOT,sha,write,fbin
sys.path.insert(0,str(ROOT/'baseline'))
from benchmark_index_build import dataset
p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.cache=a.cache.resolve();a.cache.mkdir(parents=True,exist_ok=False)
s=time.perf_counter();x,q,gt,meta,history,source=dataset('T2I');assert x.shape==(1000000,200) and q.shape==(10000,200)
fbin(a.cache/'base.fbin',x)
for b in [1000,10000]:fbin(a.cache/f'query_{b}.fbin',q[:b])
np.save(a.cache/'gt.npy',gt)
sample=np.sort(np.random.RandomState(100).choice(len(x),100000,replace=False)).astype('int64');sample.tofile(a.cache/'train_ids.i64')
files={str(p.relative_to(a.cache)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.cache.iterdir() if p.is_file()}
write(a.output,dict(status='prepared',dataset='T2I',normalization='same normalize() as confirmed cosine GT',ground_truth=meta,history=source,history_sha256=sha(source),cache=str(a.cache),files=files,prepare_io_s=time.perf_counter()-s))
