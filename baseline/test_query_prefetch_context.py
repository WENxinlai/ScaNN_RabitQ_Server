"""Untimed v6 + cached metadata integration checks; existing kernel suite retained."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import integration_copy as ref
from baseline.query_kernels.context import QueryIndexContext
from baseline.query_kernels import prefetch, prefetch128


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(100)
    rows = []
    try:
        for dim in [128, 512]:
            VARIANTS=(prefetch if dim==512 else prefetch128).VARIANTS
            for nq in [33, 137]:
                sizes = torch.tensor([0, 1, 9, 16, 17, 67, 111], device='cuda')
                assignments = torch.repeat_interleave(torch.arange(7, device='cuda'), sizes)
                n = assignments.numel()
                ids = torch.randperm(n, device='cuda')
                codes = torch.randint(0, 256, (n, dim), device='cuda', dtype=torch.uint8)
                queries = (torch.randn(nq, dim, device='cuda') * .03).half()
                scales = (torch.rand(n, device='cuda') * .02).half()
                norms = torch.rand(n, device='cuda').half()
                bias = (queries.sum(1) * 127.5).half()
                topc = torch.arange(7, device='cuda', dtype=torch.int32).repeat(nq, 1)
                coarse = torch.randn(nq, 7, device='cuda') * .1
                inputs = (queries, codes, topc, coarse, scales, norms, bias, ids, assignments)
                ctx = QueryIndexContext(assignments, ids, 7)
                os.environ['RABITQ_QUERY_BACKEND'] = 'reference'
                expected = ref.optimized_search(*inputs, num_clusters=7, k=10)
                for variant in VARIANTS:
                    os.environ['RABITQ_QUERY_BACKEND'] = variant
                    actual = ref.optimized_search(*inputs, num_clusters=7, k=10, query_context=ctx)
                    torch.cuda.synchronize()
                    assert all(torch.equal(x, y) for x, y in zip(expected, actual))
                    rows.append(dict(dim=dim, queries=nq, variant=variant, outputs_equal=True))
    finally:
        os.environ.pop('RABITQ_QUERY_BACKEND', None)
    root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__), root/'integration_copy.py', *sorted((root/'baseline/query_kernels').glob('*.*'))]
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in paths if p.suffix in ['.py', '.cu', '.cpp']}
    args.output.write_text(json.dumps(dict(status='passed', count=len(rows), cases=rows,
                                          source_sha256=hashes), indent=2)+'\n')
    print('PASS', len(rows), 'prefetch/context integration cases', flush=True)


if __name__ == '__main__':
    main()
