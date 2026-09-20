"""FP32 sufficient-statistic updates for the unchanged anisotropic system.

For each moved row subtract its contribution from the old cluster and add it
to the new cluster. Periodic full refresh bounds accumulation length (it is
not a numerical-error guarantee). All assignments still consider every center.
"""
import torch
from .optimized import Builder


class IncrementalBuilder(Builder):
    def __init__(self, *args, refresh_interval=20, **kwargs):
        super().__init__(*args, **kwargs)
        if refresh_interval < 1:
            raise ValueError('refresh_interval must be positive')
        self.refresh_interval = refresh_interval
        self.previous_labels = None
        self.iteration = 0
        self.last_update = {}

    def _statistics(self, rows, keys, signs, k, replace):
        # Group contributions by destination key, as in reduce-by-key, without
        # materializing N x D x D outer products or contended matrix atomics.
        order = torch.argsort(keys)
        rows = rows[order]
        signs = signs[order]
        counts = torch.bincount(keys, minlength=k)
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        sizes = counts.cpu().tolist()
        buckets = {}
        for key, size in enumerate(sizes):
            if size:
                buckets.setdefault(1 << (size - 1).bit_length(), []).append(key)
        for padded, members in sorted(buckets.items()):
            width = max(1, min(self.solve_batch, (32 * 1024**2) // (padded * self.x.shape[1])))
            for start in range(0, len(members), width):
                ks = torch.tensor(members[start:start+width], device=self.x.device)
                col = torch.arange(padded, device=self.x.device)[None, :]
                valid = col < counts[ks, None]
                pos = (offsets[ks, None] + col).clamp(max=len(rows)-1)
                ids = rows[pos]
                x = self.x[ids]
                a = torch.where(valid, self.a[ids], 0.)
                b = torch.where(valid, self.b[ids], 0.)
                sign = signs[pos]
                y = x * a[:, :, None]
                # For full refresh use the same symmetric bmm as the old path.
                right = y if replace else y * sign[:, :, None]
                gram = torch.bmm(y.transpose(1, 2), right)
                weighted = b if replace else b * sign
                vector = (x * weighted[:, :, None]).sum(dim=1)
                weight = weighted.sum(dim=1)
                if replace:
                    self.gram[ks], self.vector[ks], self.weight[ks] = gram, vector, weight
                else:
                    self.gram[ks] += gram
                    self.vector[ks] += vector
                    self.weight[ks] += weight

    def _solve(self, active, centers):
        infos = []
        for start in range(0, len(active), self.solve_batch):
            ks = active[start:start+self.solve_batch]
            matrix = self.weight[ks, None, None] * self.eye + (self.eta[0]-1) * self.gram[ks]
            matrix += 1e-8 * self.eye
            factor, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
            centers[ks] = self.eta[0] * torch.cholesky_solve(self.vector[ks, :, None], factor).squeeze(2)
            infos.append(info)
        if infos:
            # One error-status transfer per iteration; preserve solve fallback.
            statuses = torch.cat(infos).cpu().tolist()
            for j, status in enumerate(statuses):
                if status:
                    key = active[j:j+1]
                    matrix = self.weight[key, None, None] * self.eye + (self.eta[0]-1) * self.gram[key]
                    matrix += 1e-8 * self.eye
                    centers[key] = self.eta[0] * torch.linalg.solve(matrix, self.vector[key])
                    self.fallbacks += 1

    def update(self, labels, centers):
        k, d = centers.shape
        first = self.previous_labels is None
        if first:
            self.gram = torch.zeros((k, d, d), device=self.x.device)
            self.vector = torch.zeros((k, d), device=self.x.device)
            self.weight = torch.zeros(k, device=self.x.device)
            moved = torch.arange(len(labels), device=self.x.device)
        else:
            moved = torch.nonzero(labels != self.previous_labels).flatten()
        refresh = first or self.iteration % self.refresh_interval == 0 or len(moved) > len(labels)//8
        counts = torch.bincount(labels, minlength=k)
        if refresh:
            self.gram.zero_(); self.vector.zero_(); self.weight.zero_()
            rows = torch.arange(len(labels), device=self.x.device)
            self._statistics(rows, labels, torch.ones(len(labels), device=self.x.device), k, True)
            active = torch.nonzero(counts > 0).flatten()
        elif len(moved):
            keys = torch.cat((self.previous_labels[moved], labels[moved]))
            signs = torch.cat((-torch.ones(len(moved), device=self.x.device),
                               torch.ones(len(moved), device=self.x.device)))
            self._statistics(torch.cat((moved, moved)), keys, signs, k, False)
            touched = torch.bincount(keys, minlength=k) > 0
            active = torch.nonzero(touched & (counts > 0)).flatten()
            # Empty clusters keep their old center and exact zero statistics.
            empty = counts == 0
            self.gram[empty] = 0.; self.vector[empty] = 0.; self.weight[empty] = 0.
        else:
            active = torch.empty(0, dtype=torch.long, device=self.x.device)
        self._solve(active, centers)
        self.previous_labels = labels.clone()
        self.last_update = dict(refresh=refresh, changed_points=len(moved), solved_clusters=len(active))
        self.iteration += 1
        return centers
