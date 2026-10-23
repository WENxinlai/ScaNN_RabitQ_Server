"""Known-size allocation checks; no performance benchmark."""
import argparse
import gc
import json
from pathlib import Path
from .accounting import TorchAccounting, RmmAccounting, torch_inventory


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--backend',choices=['torch','rmm'],required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    n=2**20
    if a.backend=='torch':
        import torch
        t=torch.zeros(n,dtype=torch.uint8,device='cuda')
        inv=torch_inventory(dict(base=t,view=t[:123],alias=t))
        assert inv['unique_storage_bytes']==n
        account=TorchAccounting(torch)
        allocate=lambda:torch.empty(n,dtype=torch.uint8,device='cuda')
    else:
        import cupy as cp
        import rmm
        account=RmmAccounting(cp,rmm)
        t=cp.zeros(n,dtype=cp.uint8)
        allocate=lambda:cp.empty(n,dtype=cp.uint8)
    initial=account.snapshot()
    account.begin(); temp=allocate(); result=account.end()
    assert result['extra_peak_active_bytes']==n, result
    assert result['after']['active_bytes']-initial['active_bytes']==n
    del temp;gc.collect()
    assert account.snapshot()['active_bytes']==initial['active_bytes']
    a.output.write_text(json.dumps(dict(status='passed',backend=a.backend,
        known_allocation_bytes=n,interval=result,checks=['peak','current','release']+
        (['storage_alias_deduplication'] if a.backend=='torch' else [])),indent=2)+'\n')


if __name__=='__main__':main()
