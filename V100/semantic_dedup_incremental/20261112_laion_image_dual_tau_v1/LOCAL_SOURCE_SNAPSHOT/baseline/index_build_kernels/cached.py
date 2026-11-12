"""Cache losses for unchanged centers; still minimize over every center.

This is a fresh-build workspace, never an index loaded from an earlier run.
Only exactly unchanged FP32 centers may reuse their columns. Variable GEMM
widths may introduce rounding differences relative to a full-width GEMM.
"""
import torch
from .incremental import IncrementalBuilder


class CachedBuilder(IncrementalBuilder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cached_centers = None
        self.loss_cache = None

    def assign(self, centers):
        n, k = len(self.x), len(centers)
        if self.cluster_tile < k:
            raise ValueError('Cached assignment requires a single full-center tile')
        if self.cached_centers is None:
            self.loss_cache = torch.empty((n, k), device=self.x.device)
            changed = torch.arange(k, device=self.x.device)
        else:
            changed = torch.nonzero((centers != self.cached_centers).any(dim=1)).flatten()
        if len(changed):
            selected = centers[changed]
            cn = torch.norm(selected, p=2, dim=1).square()
            for i in range(0, n, self.batch_size):
                stop = min(i + self.batch_size, n)
                dots = torch.mm(self.x[i:stop], selected.T)
                self.ops.cache_losses(dots, self.normsq[i:stop], cn,
                                      self.eta[i:stop], changed, self.loss_cache[i:stop])
        self.cached_centers = centers.clone()
        # torch.min selects the first ID on ties. Like the original full tile,
        # a row containing NaN must leave its initial (-1, inf) result intact.
        losses, labels = self.loss_cache.min(dim=1)
        invalid = torch.isnan(losses) | (losses == float('inf'))
        labels.masked_fill_(invalid, -1)
        losses.masked_fill_(invalid, float('inf'))
        self.recomputed_centers = len(changed)
        return labels, losses
