"""GPU numerical regression tests for the opt-in anisotropic build backends."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import scann_indexing as ref
from baseline.index_build_kernels.optimized import Builder, load_extension


def check():
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    load_extension()
    results = []
    for dim in [128, 200, 512]:
        torch.manual_seed(100)
        x = torch.nn.functional.normalize(torch.randn(2053, dim, device='cuda'), dim=1)
        centers = x[:17].clone()
        centers[1] = centers[0]  # duplicate centers exercise minimum-ID ties
        eta = ref.compute_eta(x, .1)
        labels, losses = ref.compute_anisotropic_loss_batch_optim_chunked(x, centers, .1, eta)
        for mode in ['compatible', 'batched']:
            b = Builder(x, eta, batch_size=1000 if mode=='compatible' else 8192,
                        cluster_tile=500 if mode=='compatible' else 2000, update_mode=mode)
            ll, vv = b.assign(centers)
            assert torch.equal(ll, labels), (dim, mode, 'labels')
            torch.testing.assert_close(vv, losses, atol=1e-6, rtol=1e-4)
            # Force empty, singleton, tail and uneven groups independently of assignment.
            assigned = torch.arange(len(x), device='cuda') % 14
            assigned[0] = 15
            original = ref.update_cluster_centers(x, assigned, len(centers), centers.clone(), .1, eta)
            updated = b.update(assigned, centers.clone())
            torch.testing.assert_close(updated, original, atol=1e-6, rtol=1e-4)
            assert torch.equal(updated[14], centers[14]) and torch.equal(updated[16], centers[16])
            results.append(dict(dim=dim, mode=mode, labels_equal=True,
                loss_exact=bool(torch.equal(vv, losses)), loss_max_error=float((vv-losses).abs().max()),
                centers_exact=bool(torch.equal(updated, original)), center_max_error=float((updated-original).abs().max())))
        # Full trajectory check from identical CPU RNG state.
        torch.manual_seed(100)
        original = ref.kmeans_anisotropic_memory_efficient(x, 17, max_iters=4, T=.1)
        for backend in ['cuda_compatible', 'cuda_batched']:
            torch.manual_seed(100)
            optimized = ref.kmeans_anisotropic_memory_efficient(x, 17, max_iters=4, T=.1, backend=backend)
            torch.testing.assert_close(optimized[0], original[0], atol=1e-6, rtol=1e-4)
            assert torch.equal(original[1], optimized[1]), (dim, backend, 'trajectory')
            assert all(torch.equal(original[2][k], optimized[2][k]) for k in original[2])
            results.append(dict(dim=dim, backend=backend, trajectory_labels_equal=True,
                                trajectory_centers_exact=bool(torch.equal(original[0], optimized[0]))))
    # Exact tie across cluster tiles, and all losses infinite: retain -1/inf.
    x = torch.nn.functional.normalize(torch.ones(3, 128, device='cuda'), dim=1)
    c = x[:1].expand(503, -1).contiguous()
    b = Builder(x, ref.compute_eta(x, .1))
    ids, _ = b.assign(c)
    assert torch.equal(ids, torch.zeros_like(ids))
    dots = torch.full((3, 5), float('nan'), device='cuda')
    labels = torch.full((3,), -1, device='cuda', dtype=torch.long)
    losses = torch.full((3,), float('inf'), device='cuda')
    b.ops.anisotropic_argmin(dots, b.normsq, torch.ones(5, device='cuda'), b.eta, labels, losses, 0)
    assert (labels == -1).all() and torch.isinf(losses).all()
    # Verify the extension uses the calling PyTorch stream, not default stream.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ids, _ = b.assign(c)
    stream.synchronize()
    assert (ids == 0).all()
    # Non-SPD but invertible update systems explicitly exercise solve fallback.
    x=torch.zeros(16,128,device='cuda');x[:,0]=1
    labels=torch.zeros(16,device='cuda',dtype=torch.long)
    centers=x[:2].clone()
    eta=torch.full((16,1),-.3,device='cuda')
    expected=ref.update_cluster_centers(x,labels,2,centers.clone(),.1,eta)
    for mode in ['compatible','batched']:
        builder=Builder(x,eta,update_mode=mode)
        actual=builder.update(labels,centers.clone())
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-4)
        assert builder.fallbacks==1 and torch.equal(actual[1],centers[1])
    return dict(status='passed', tests=results, cross_tile_ties=True, nan_chunk=True,
                nondefault_stream=True, non_spd_fallback=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args=parser.parse_args()
    result=check()
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f: json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
