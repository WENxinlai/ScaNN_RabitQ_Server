"""Shape-based routing of existing FP32 kernels; no algorithm parameter changes."""
import torch
from baseline.assignment_gemm_fusion.adapter import GemmBuilder


class DispatchBuilder(GemmBuilder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.policy = 'hybrid'
        self.fusion_max_centers = 1536

    def assign(self, centers):
        n, k = len(self.x), len(centers)
        if self.cluster_tile < k:
            raise ValueError('Requires full-center cache')
        if self.cached_centers is None:
            self.loss_cache = torch.empty((n, k), device=self.x.device)
            changed = torch.arange(k, device=self.x.device)
        else:
            changed = torch.nonzero((centers != self.cached_centers).any(1)).flatten()
        width = len(changed)
        use_fusion = self.policy == 'tail' or (self.policy == 'hybrid' and width <= self.fusion_max_centers)
        if width:
            selected = centers[changed]
            cn = selected.norm(p=2, dim=1).square()
            for i in range(0, n, self.batch_size):
                stop = min(i + self.batch_size, n)
                # Preserve the original cuBLAS shape/arithmetic on partial tiles.
                if use_fusion and stop-i == self.batch_size:
                    self.gemm_ops.run(self.x[i:stop], selected, self.normsq[i:stop], cn,
                                      self.eta[i:stop], changed, self.loss_cache[i:stop], True)
                else:
                    dots = torch.mm(self.x[i:stop], selected.T)
                    self.assignment_ops.store(dots, self.normsq[i:stop], cn, self.eta[i:stop],
                                              changed, self.loss_cache[i:stop])
        self.cached_centers = centers.clone()
        self.recomputed_centers = width
        self.last_route = 'fused_with_cublas_tail' if use_fusion and width else 'cublas' if width else 'cache_only'
        losses, labels = self.loss_cache.min(1)
        invalid = torch.isnan(losses) | (losses == float('inf'))
        labels.masked_fill_(invalid, -1)
        losses.masked_fill_(invalid, float('inf'))
        return labels, losses
