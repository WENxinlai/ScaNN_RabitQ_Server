"""Reuse only the previous row minimum, repairing invalidated winners exactly."""
import torch
from .incremental import IncrementalBuilder


class WinnerBuilder(IncrementalBuilder):
    old_centers = None

    def _scan_rows(self, rows, selected, norms, labels, losses, columns=None):
        for chunk in rows.split(self.batch_size):
            if not chunk.numel():
                continue
            dots = self.x[chunk] @ selected.T
            local = torch.full_like(chunk, -1)
            values = torch.full_like(chunk, float("inf"), dtype=self.x.dtype)
            self.ops.anisotropic_argmin(dots, self.normsq[chunk], norms,
                                        self.eta[chunk], local, values, 0)
            if columns is None:
                labels[chunk], losses[chunk] = local, values
            else:
                # Ascending column IDs preserve the full-scan tie rule.
                ids = columns[local.clamp_min(0)]
                old = losses[chunk]
                take = (values < old) | ((values == old) & (ids < labels[chunk]))
                # Different compact GEMM shapes may round the same dot differently.
                # Re-evaluate close calls together; this tolerance triggers work only.
                scale = (1 + old.abs() + self.normsq[chunk] * self.eta[chunk].reshape(-1).abs())
                near = (values - old).abs() <= 32 * torch.finfo(values.dtype).eps * scale
                labels[chunk] = torch.where(take, ids, labels[chunk])
                losses[chunk] = torch.minimum(values, old)
                # The full-tile kernel uses -1 for NaN as well as all +inf.
                # A full rescan distinguishes the two in the presence of a prior winner.
                labels[chunk] = torch.where((local < 0) | near, -1, labels[chunk])

    def assign(self, centers):
        k = len(centers)
        if self.cluster_tile < k:
            raise ValueError("Winner reuse requires a full center tile for NaN semantics")
        changed = None
        if self.old_centers is not None:
            moved = (centers != self.old_centers).any(1)
            changed = moved.nonzero().flatten()
        if changed is None or len(changed) == k:
            labels, losses = super().assign(centers)
            self.rescanned_rows = len(labels)
        elif not len(changed):
            labels, losses = self.winners, self.min_losses
            self.rescanned_rows = 0
        else:
            labels, losses = self.winners.clone(), self.min_losses.clone()
            stable = (labels >= 0) & ~moved[labels.clamp_min(0)]
            labels.masked_fill_(~stable, -1)
            norms = torch.norm(centers, dim=1).square()
            self._scan_rows(stable.nonzero().flatten(), centers[changed], norms[changed],
                            labels, losses, changed)
            repair = (labels < 0).nonzero().flatten()
            self._scan_rows(repair, centers, norms, labels, losses)
            self.rescanned_rows = len(repair)
        self.old_centers = centers.clone()  # update() mutates centers in place.
        self.winners, self.min_losses = labels, losses
        self.changed_count = k if changed is None else len(changed)
        return labels, losses
