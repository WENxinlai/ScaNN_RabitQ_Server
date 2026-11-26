"""Equivalent anisotropic updates with an exact-expression CUDA assignment.

compatible: reference GEMM shapes and per-cluster arithmetic, bulk boundary
transfer and asynchronous Cholesky error checking. batched: larger GEMMs and
bucketed center solves; floating-point reduction order can differ.
"""
from pathlib import Path
import time
import torch

_extension = None


def load_extension():
    global _extension
    if _extension is None:
        from torch.utils.cpp_extension import load
        _extension = load(
            name="anisotropic_build_fp32_v1",
            sources=[str(Path(__file__).with_name("ops.cu"))],
            extra_cuda_cflags=["-O3", "--fmad=false"], extra_cflags=["-O3"],
            verbose=False,
        )
    return _extension


class Builder:
    def __init__(self, data, eta, batch_size=1000, cluster_tile=500,
                 update_mode="compatible", solve_batch=64):
        if not data.is_cuda or data.dtype != torch.float32 or not data.is_contiguous():
            raise ValueError("Optimized build requires contiguous CUDA FP32 input")
        if min(batch_size, cluster_tile, solve_batch) <= 0:
            raise ValueError("Tile sizes must be positive")
        self.x, self.eta = data, eta
        self.batch_size, self.cluster_tile = batch_size, cluster_tile
        self.update_mode, self.solve_batch = update_mode, solve_batch
        self.ops = load_extension()
        # Same norm operator as reference; cache its output for this fresh build.
        self.norms = torch.norm(data, p=2, dim=1)
        self.normsq = self.norms.square()
        scalar_eta = eta[0]
        fill = torch.where(scalar_eta == 1, 1., 0.)
        self.a = torch.where(self.norms < 1e-20, fill, self.norms ** (0.5 * (scalar_eta - 3)))
        self.b = torch.where(self.norms < 1e-20, fill, self.norms ** (scalar_eta - 1))
        self.eye = torch.eye(data.shape[1], device=data.device)
        self.fallbacks = 0

    def assign(self, centers):
        n, k = len(self.x), len(centers)
        labels = torch.full((n,), -1, dtype=torch.long, device=self.x.device)
        losses = torch.full((n,), float("inf"), device=self.x.device)
        cn = torch.norm(centers, p=2, dim=1).square()
        # Preserve reference mm shapes in compatible mode. No N x tile loss array.
        for j in range(0, k, self.cluster_tile):
            end = min(j + self.cluster_tile, k)
            for i in range(0, n, self.batch_size):
                stop = min(i + self.batch_size, n)
                dots = torch.mm(self.x[i:stop], centers[j:end].T)
                self.ops.anisotropic_argmin(dots, self.normsq[i:stop], cn[j:end],
                                           self.eta[i:stop], labels[i:stop], losses[i:stop], j)
        return labels, losses

    def _system(self, rows):
        x = self.x[rows]
        a, b = self.a[rows], self.b[rows]
        y = x * a[:, None]
        g = torch.mm(y.T, y)
        v = (x * b[:, None]).sum(dim=0)
        matrix = b.sum() * self.eye + (self.eta[0] - 1) * g
        matrix += 1e-8 * self.eye
        return matrix, v

    def update_compatible(self, labels, centers):
        _, ids = torch.sort(labels)
        counts = torch.bincount(labels, minlength=len(centers))
        bounds = torch.cat((counts.new_zeros(1), counts.cumsum(0))).cpu().tolist()
        # One bulk host transfer instead of two scalar transfers per cluster.
        infos, systems = [], []
        for k, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
            if lo == hi:
                continue
            matrix, v = self._system(ids[lo:hi])
            factor, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
            centers[k] = self.eta[0] * torch.cholesky_solve(v[:, None], factor).squeeze(1)
            infos.append(info)
            # Retain only row boundaries; recompute exceptional systems below.
            systems.append((k, lo, hi))
        if infos:
            failed = torch.stack(infos).cpu().tolist()
            for status, (k, lo, hi) in zip(failed, systems):
                if status:
                    matrix, v = self._system(ids[lo:hi])
                    centers[k] = self.eta[0] * torch.linalg.solve(matrix, v)
                    self.fallbacks += 1
        return centers

    def update_batched(self, labels, centers):
        _, ids = torch.sort(labels)
        counts = torch.bincount(labels, minlength=len(centers))
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        sizes = counts.cpu().tolist()
        buckets = {}
        for k, size in enumerate(sizes):
            if size:
                padded = 1 << (size - 1).bit_length()
                buckets.setdefault(padded, []).append(k)
        for padded, members in sorted(buckets.items()):
            # Bound temporary gather arrays to about 128 MiB apiece. A single
            # giant cluster is processed without padding and without truncation.
            group_size = max(1, min(self.solve_batch, (32 * 1024**2) // (padded * self.x.shape[1])))
            for start in range(0, len(members), group_size):
                group = members[start:start + group_size]
                if len(group) == 1 and padded * self.x.shape[1] > 32 * 1024**2:
                    k = group[0]
                    lo = int(offsets[k].item())
                    matrix, v = self._system(ids[lo:lo + sizes[k]])
                    factor, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
                    if info.item():
                        centers[k] = self.eta[0] * torch.linalg.solve(matrix, v)
                        self.fallbacks += 1
                    else:
                        centers[k] = self.eta[0] * torch.cholesky_solve(v[:, None], factor).squeeze(1)
                    continue
                ks = torch.tensor(group, dtype=torch.long, device=self.x.device)
                col = torch.arange(padded, device=self.x.device)[None, :]
                valid = col < counts[ks, None]
                pos = (offsets[ks, None] + col).clamp(max=len(ids)-1)
                rows = ids[pos]
                x = self.x[rows]
                a = torch.where(valid, self.a[rows], 0.)
                b = torch.where(valid, self.b[rows], 0.)
                y = x * a[:, :, None]
                g = torch.bmm(y.transpose(1, 2), y)
                v = (x * b[:, :, None]).sum(dim=1)
                matrix = b.sum(dim=1)[:, None, None] * self.eye + (self.eta[0] - 1) * g
                matrix += 1e-8 * self.eye
                factor, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
                answer = self.eta[0] * torch.cholesky_solve(v[:, :, None], factor).squeeze(2)
                status = info.cpu().tolist()
                for j, failed in enumerate(status):
                    if failed:
                        answer[j] = self.eta[0] * torch.linalg.solve(matrix[j], v[j])
                        self.fallbacks += 1
                centers[ks] = answer
        return centers

    def update(self, labels, centers):
        if self.update_mode == "compatible":
            return self.update_compatible(labels, centers)
        if self.update_mode == "batched":
            return self.update_batched(labels, centers)
        raise ValueError(self.update_mode)


@torch.no_grad()
def kmeans(data, num_clusters, max_iters=100, T=0.2, tol=1e-5, *,
           batch_size=1000, cluster_tile=500, update_mode="compatible", solve_batch=64,
           diagnostics=None, refresh_interval=20):
    from scann_indexing import compute_eta
    if num_clusters < 1 or num_clusters > len(data) or max_iters < 1:
        raise ValueError("Require 1 <= clusters <= N and max_iters >= 1")
    initial = torch.randperm(len(data))[:num_clusters]
    centers = data[initial]
    if update_mode == 'incremental':
        from .incremental import IncrementalBuilder
        builder = IncrementalBuilder(data, compute_eta(data, T), batch_size, cluster_tile,
                                     update_mode, solve_batch, refresh_interval=refresh_interval)
    elif update_mode == "winner":
        from .winner import WinnerBuilder
        builder = WinnerBuilder(data, compute_eta(data, T), batch_size, cluster_tile,
                                update_mode, solve_batch, refresh_interval=refresh_interval)
    else:
        builder = Builder(data, compute_eta(data, T), batch_size, cluster_tile, update_mode, solve_batch)
    if diagnostics is not None:
        diagnostics.update(iterations=[], initial_ids=initial.tolist(), update_mode=update_mode)
    for iteration in range(max_iters):
        if diagnostics is not None:
            torch.cuda.synchronize(); start = time.perf_counter()
        labels, losses = builder.assign(centers)
        if diagnostics is not None:
            torch.cuda.synchronize(); assignment_s = time.perf_counter() - start
            start = time.perf_counter()
        old = centers.clone()
        centers = builder.update(labels, centers)
        shift = torch.norm(centers - old, p="fro")
        if diagnostics is not None:
            torch.cuda.synchronize()
            diagnostics['iterations'].append(dict(iteration=iteration+1, assignment_s=assignment_s,
                update_s=time.perf_counter()-start, shift=float(shift.item()),
                empty_clusters=int((torch.bincount(labels, minlength=num_clusters)==0).sum().item()),
                **getattr(builder, 'last_update', {})))
        if shift < tol:
            break
    _, ids = torch.sort(labels)
    counts = torch.bincount(labels, minlength=num_clusters)
    bounds = torch.cat((counts.new_zeros(1), counts.cumsum(0))).cpu().tolist()
    inverted = {k: ids[bounds[k]:bounds[k+1]] for k in range(num_clusters)}
    if diagnostics is not None:
        diagnostics.update(actual_iters=iteration+1, fallbacks=builder.fallbacks)
    return centers, labels, inverted, losses
