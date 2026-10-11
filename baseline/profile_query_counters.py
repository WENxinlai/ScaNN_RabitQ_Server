"""Replay local-only accepted scan inputs; profiling never supplies formal QPS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import torch
from baseline.query_kernels.optimized import launch
from benchmark_query_round5 import assert_exclusive

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
assert not a.output.exists()
uuid=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
assert_exclusive(uuid)
snap=torch.load(a.input,map_location='cpu',weights_only=False)
args=[v.cuda() if torch.is_tensor(v) else v for v in snap['args']]
variant=snap['variant'];torch.set_grad_enabled(False)
for _ in range(2): expected=launch(variant,*args)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
result=launch(variant,*args)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
assert all(torch.equal(a,b) for a,b in zip(expected,result))
assert_exclusive(uuid)
a.output.write_text(json.dumps(dict(status='complete',input_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),variant=variant,batch=snap['batch'],top_c=snap['top_c'],gpu_uuid=uuid,correctness=True,note='Isolated scan replay for hardware counters; warm cache; no timing used for QPS'),indent=2)+'\n')
