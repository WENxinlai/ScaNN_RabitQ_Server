"""Partition-only controls. Explicit centers; shared stopping/empty-cluster policy.

These are controlled PyTorch/CUDA implementations, not claims about the fastest
available library implementation. No quantization or production defaults change.
"""
import torch
from baseline.index_build_kernels.optimized import Builder
from baseline.index_build_kernels.cached import CachedBuilder


class MeanBuilder(Builder):
    def update(self, labels, centers):
        counts = torch.bincount(labels, minlength=len(centers))
        sums = torch.zeros_like(centers)
        sums.index_add_(0, labels, self.x)
        means = sums / counts.clamp_min(1)[:, None]
        if self.update_mode == 'spherical':
            norms = means.norm(dim=1)
            valid = (counts > 0) & (norms > 0)
            means = means / norms.clamp_min(1e-20)[:, None]
        else:
            valid = counts > 0
        return torch.where(valid[:, None], means, centers)


def make_builder(x, method, k, threshold=.1):
    # Shared exact-expression L2 assignment (eta=1) for ordinary/spherical.
    # Spherical centers have norm one, so this is equivalent to maximum IP.
    if method == 'anisotropic':
        from scann_indexing import compute_eta
        return CachedBuilder(x, compute_eta(x, threshold), batch_size=4096,
                             cluster_tile=k, update_mode='cached', solve_batch=64,
                             refresh_interval=20)
    if method not in ('ordinary', 'spherical'):
        raise ValueError(method)
    return MeanBuilder(x, torch.ones(len(x), 1, device=x.device),
                       batch_size=4096, cluster_tile=k, update_mode=method)


@torch.no_grad()
def fit(x, initial, method, max_iters=100, tol=1e-5):
    if x.dtype != torch.float32 or not x.is_cuda:
        raise ValueError('Requires normalized CUDA FP32 data')
    centers = initial.clone()
    builder = make_builder(x, method, len(centers))
    history = []
    for iteration in range(max_iters):
        labels, _ = builder.assign(centers)
        old = centers.clone()
        centers = builder.update(labels, centers)
        shift = float((centers-old).norm())
        history.append(shift)
        if shift < tol:
            break
    # Deliberate protocol choice: labels must describe final centers.
    labels, losses = builder.assign(centers)
    order = torch.argsort(labels)
    counts = torch.bincount(labels, minlength=len(centers))
    return centers, labels, order, counts, dict(iterations=len(history), shifts=history,
        final_reassignment=True, fallbacks=builder.fallbacks,
        implementation='controlled_torch_cuda', method=method)
