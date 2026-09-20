"""GPU correctness tests: migrations, refresh, empty revival and solve fallback."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from baseline.index_build_kernels.incremental import IncrementalBuilder
from baseline.index_build_kernels.optimized import Builder
from scann_indexing import compute_eta, kmeans_anisotropic_memory_efficient


@torch.no_grad()
def check():
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for dim in [128, 200, 512]:
        torch.manual_seed(100)
        x = torch.nn.functional.normalize(torch.randn(513, dim, device='cuda'), dim=1)
        eta = compute_eta(x, .1)
        initial = x[:9].clone()
        inc = IncrementalBuilder(x, eta, update_mode='incremental', solve_batch=4, refresh_interval=4)
        full = Builder(x, eta, update_mode='batched', solve_batch=4)
        labels = torch.arange(len(x), device='cuda') % 7
        labels[0] = 7  # singleton that becomes empty and later revives
        actual, expected = initial.clone(), initial.clone()
        for iteration in range(12):
            previous = labels.clone()
            if iteration % 4 == 1:
                labels[0] = 1
                labels[1:10] = 2
            elif iteration % 4 == 2:
                labels[0] = 7
                labels[10:20] = 5
            elif iteration % 4 == 3:
                # Includes a genuine no-migration update.
                pass
            actual = inc.update(labels, actual)
            expected = full.update(labels, expected)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-4)
            assert torch.equal(actual[8], initial[8])
            # Compare sufficient statistics to independent FP64 expressions.
            worst = 0.
            for k in range(9):
                ids = labels == k
                y = x[ids].double() * inc.a[ids, None].double()
                g = y.T @ y
                torch.testing.assert_close(inc.gram[k].double(), g, atol=2e-5, rtol=2e-4)
                torch.testing.assert_close(inc.vector[k].double(),
                    (x[ids].double()*inc.b[ids, None].double()).sum(0), atol=3e-6, rtol=2e-4)
                worst = max(worst, float((inc.gram[k].double()-g).abs().max()))
            rows.append(dict(dim=dim, iteration=iteration+1, center_max_error=float((actual-expected).abs().max()),
                             gram_fp64_max_error=worst, **inc.last_update))
        assert any(not r['refresh'] and r['changed_points'] == 0 for r in rows if r['dim']==dim)
        # Exercise public dispatch, initialization, final labels/inverted lists,
        # and the convergence loop as well as isolated sufficient statistics.
        torch.manual_seed(100)
        old=kmeans_anisotropic_memory_efficient(x, 9, max_iters=4, T=.1,
            backend='cuda_batched', batch_size=1000, cluster_tile=500, solve_batch=4)
        torch.manual_seed(100)
        diagnostics={}
        new=kmeans_anisotropic_memory_efficient(x, 9, max_iters=4, T=.1,
            backend='cuda_incremental', batch_size=1000, cluster_tile=500, solve_batch=4,
            diagnostics=diagnostics)
        torch.testing.assert_close(new[0], old[0], atol=2e-6, rtol=1e-4)
        assert torch.equal(new[1], old[1])
        assert torch.equal(torch.sort(torch.cat(list(new[2].values()))).values,
                           torch.arange(len(x), device='cuda'))
    x = torch.zeros(16, 128, device='cuda'); x[:, 0] = 1
    eta = torch.full((16, 1), -.3, device='cuda')
    full = Builder(x, eta, update_mode='batched')
    inc = IncrementalBuilder(x, eta, update_mode='incremental')
    labels = torch.zeros(16, dtype=torch.long, device='cuda')
    torch.testing.assert_close(inc.update(labels, x[:2].clone()), full.update(labels, x[:2].clone()))
    assert inc.fallbacks == 1
    root=Path(__file__).resolve().parents[1]
    return dict(status='passed', non_spd_fallback=True, public_api_trajectory=True, rows=rows,
                source_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [root/'scann_indexing.py',root/'baseline/index_build_kernels/optimized.py',
                              root/'baseline/index_build_kernels/incremental.py',Path(__file__).resolve()]})


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True)
    a=parser.parse_args(); result=check(); a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(result, f, indent=2)
    print('Incremental numerical checks passed', flush=True)
