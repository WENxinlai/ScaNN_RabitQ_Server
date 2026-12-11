"""Load the unchanged P0.6 implementation with isolated output globals."""
import importlib.util
from .common import OUT,prior

spec=importlib.util.spec_from_file_location('baseline.stpq.equal_bit_p06._p06b_isolated_worker',prior.HERE/'worker.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.OUT=OUT
Context=module.Context
gpu=module.gpu

def verify_segments(ctx,parts):
    import json
    for part in parts:
        old=json.loads((prior.OUT/ctx.ds/'segments'/f'{part["key"]}.json').read_text())
        for key in ('columns_sha256','codes_sha256','scales_sha256','center_hat_sha256','contribution_sha256'):
            if key in old:assert part[key]==old[key],(ctx.ds,part['key'],key)
