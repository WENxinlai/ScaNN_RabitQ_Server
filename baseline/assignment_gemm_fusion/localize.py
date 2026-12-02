"""Untimed correctness localization of the iteration100 discrepancy."""
import json
import torch
from .run import ROOT, RUN, setup
from .adapter import load_ops
from baseline.assignment_layout_v2.run import factory
from baseline.partition_ablation.common import load_data
from baseline.partition_profile.run import dump


def main():
    setup()
    x, q, gt, ids, meta = load_data()
    del q, gt
    x = torch.from_numpy(x).cuda()
    c = x[torch.from_numpy(ids).cuda()]
    b = factory(x, 'anisotropic', 2000, variant='store2d')
    for it in range(1, 100):
        labels, _ = b.assign(c)
        b.update(labels, c)
    changed = torch.nonzero((c != b.cached_centers).any(1)).flatten()
    centers = c[changed]
    assert len(changed) == 432
    cn = centers.norm(dim=1).square()
    rows = []
    # All original row-block shapes, all changed centers; no timing is recorded.
    for start in range(0, len(x), 4096):
        a = x[start:start+4096]
        ref = a @ centers.T
        candidate = torch.empty_like(ref)
        args = (a, centers, b.normsq[start:start+4096], cn, b.eta[start:start+4096], changed)
        load_ops().run(*args, candidate, False)
        different = int((candidate.view(torch.int32) != ref.view(torch.int32)).sum())
        if different:
            fp64 = a.double() @ centers.double().T
            rows.append(dict(start=start, row_count=len(a), different_dots=different,
                             max_abs_difference=float((candidate-ref).abs().max()),
                             cublas_rmse_fp64=float((ref.double()-fp64).square().mean().sqrt()),
                             custom_rmse_fp64=float((candidate.double()-fp64).square().mean().sqrt())))
    dump(RUN / 'NUMERIC_LOCALIZATION.json', dict(status='complete', iteration=100,
         changed_centers=len(changed), total_blocks=245, blocks_with_differences=rows,
         note='Untimed correctness-only replay; original4096-row GEMM shapes retained.'))


if __name__ == '__main__':
    main()
