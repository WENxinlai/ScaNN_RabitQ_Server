"""Isolated anisotropic center solvers; no production files are modified.

The legacy path solves A=sum(b)I+(eta0-1)sum(a*x)(a*x)^T+regI,
rhs=eta0*sum(b*x). Match these weights, including non-unit FP32 norms.
Chunking bounds ND temporaries; CG persistent state is O(N + KD), not KD².
"""
from dataclasses import dataclass
import torch


@dataclass
class Weights:
    perpendicular: torch.Tensor
    quadratic: torch.Tensor
    parallel: torch.Tensor


def legacy_weights(x, threshold=.1):
    norms = torch.norm(x, p=2, dim=1)
    normsq = norms.square()
    if bool(((normsq <= threshold ** 2) & (normsq > 0)).any()) or not bool(normsq[0] > threshold**2):
        raise ValueError('Expected normalized input; first row must be nonzero')
    eta = (threshold**2 / normsq) / ((1-threshold**2/normsq)/(x.shape[1]-1))
    eta0 = eta[0]
    fill = torch.where(eta0 == 1, 1., 0.)
    a = torch.where(norms < 1e-20, fill, norms ** (.5 * (eta0-3)))
    b = torch.where(norms < 1e-20, fill, norms ** (eta0-1))
    return Weights(b, (eta0-1)*a.square(), eta0*b)


class MatrixFreeSystem:
    def __init__(self, x, labels, k, weights, reg=1e-8, chunk_rows=16384):
        if labels.dtype != torch.long or labels.shape != (len(x),):
            raise ValueError('labels must be int64 [N]')
        if chunk_rows < 1 or reg <= 0:
            raise ValueError('positive chunk_rows and regularization required')
        self.x, self.labels, self.w = x, labels, weights
        self.k, self.reg, self.chunk = k, reg, chunk_rows
        self.counts = torch.bincount(labels, minlength=k)
        self.active = self.counts > 0
        self.alpha = x.new_full((k,), reg)
        self.alpha.index_add_(0, labels, weights.perpendicular)
        self.rhs = x.new_zeros((k, x.shape[1]))
        for s in range(0, len(x), self.chunk):
            e = min(s+self.chunk, len(x))
            self.rhs.index_add_(0, labels[s:e], x[s:e]*weights.parallel[s:e, None])

    def apply(self, v):
        out = self.alpha[:, None]*v
        for s in range(0, len(self.x), self.chunk):
            e = min(s+self.chunk, len(self.x))
            rows, lab = self.x[s:e], self.labels[s:e]
            dot = (rows*v[lab]).sum(1)
            out.index_add_(0, lab, rows*(self.w.quadratic[s:e]*dot)[:, None])
        return out

    def cg(self, previous, steps=3):
        if steps < 1:
            raise ValueError('CG requires at least one step')
        c = previous.clone()
        residual = self.rhs-self.apply(c)
        residual[~self.active] = 0
        p = residual.clone()
        rr = residual.square().sum(1)
        # Relative-to-initial stopping avoids an arbitrary absolute 1e-12
        # cutoff on small RHS. No host synchronization in the step loop.
        stop = rr * (10*torch.finfo(c.dtype).eps)**2
        tiny = torch.finfo(c.dtype).tiny
        for _ in range(steps):
            ap = self.apply(p)
            pap = (p*ap).sum(1)
            active = self.active & (rr > stop) & (pap > tiny)
            step = torch.where(active, rr/pap.clamp_min(tiny), 0.)
            c = c+step[:, None]*p
            residual = residual-step[:, None]*ap
            new_rr = residual.square().sum(1)
            beta = torch.where(active, new_rr/rr.clamp_min(tiny), 0.)
            p = torch.where(active[:, None], residual+beta[:, None]*p, 0.)
            rr = new_rr
        return c

    def rank1(self, previous):
        norm = self.rhs.norm(dim=1)
        mu = self.rhs/norm.clamp_min(torch.finfo(norm.dtype).tiny)[:, None]
        beta = self.x.new_zeros(self.k)
        for s in range(0, len(self.x), self.chunk):
            e = min(s+self.chunk, len(self.x))
            lab = self.labels[s:e]
            dot = (self.x[s:e]*mu[lab]).sum(1)
            beta.index_add_(0, lab, self.w.quadratic[s:e]*dot.square())
        # Since mu is parallel to rhs, Sherman-Morrison simplifies exactly
        # to rhs/(alpha+beta), avoiding subtractive cancellation.
        result = self.rhs/(self.alpha+beta)[:, None]
        return torch.where(self.active[:, None], result, previous)


@torch.no_grad()
def update_centers_matrix_free_cg(x, labels, previous, num_cg_steps=3,
                                  threshold=.1, reg=1e-8, chunk_rows=16384,
                                  weights=None):
    w = legacy_weights(x, threshold) if weights is None else weights
    return MatrixFreeSystem(x, labels, len(previous), w, reg, chunk_rows).cg(previous, num_cg_steps)


@torch.no_grad()
def update_centers_sherman_morrison(x, labels, previous, threshold=.1,
                                    reg=1e-8, chunk_rows=16384, weights=None):
    w = legacy_weights(x, threshold) if weights is None else weights
    return MatrixFreeSystem(x, labels, len(previous), w, reg, chunk_rows).rank1(previous)


@torch.no_grad()
def update_centers_cholesky(x, labels, previous, threshold=.1, cached=False):
    """Actual production grouped update / first full cached-statistic refresh.

    Instantiate inside timing: norms, grouping, temporary arrays and persistent
    KD² cache preparation all count. Never time a precomputed factorization.
    """
    from scann_indexing import compute_eta
    from baseline.index_build_kernels.optimized import Builder
    from baseline.index_build_kernels.incremental import IncrementalBuilder
    cls = IncrementalBuilder if cached else Builder
    builder = cls(x, compute_eta(x, threshold), update_mode='batched', solve_batch=64)
    return builder.update(labels, previous.clone())


@torch.no_grad()
def solve(method, x, labels, previous, threshold=.1):
    if method.startswith('cg'):
        return update_centers_matrix_free_cg(x, labels, previous, int(method[2:]), threshold)
    if method == 'rank1':
        return update_centers_sherman_morrison(x, labels, previous, threshold)
    if method in ('chol_grouped', 'chol_cached'):
        return update_centers_cholesky(x, labels, previous, threshold, method == 'chol_cached')
    raise ValueError(method)


@torch.no_grad()
def diagnostics(x, labels, centers, threshold=.1, reference=None, chunk_rows=16384):
    """Outside all timing: FP64 aggregate original loss and system residual.

    Legacy assignment uses per-row eta; update uses eta[0] and norm powers.
    Report both assignment loss and the actual regularized update objective.
    """
    w32 = legacy_weights(x, threshold)
    w = Weights(*(v.double() for v in (w32.perpendicular, w32.quadratic, w32.parallel)))
    xd, cd = x.double(), centers.double()
    system = MatrixFreeSystem(xd, labels, len(centers), w, chunk_rows=chunk_rows)
    ac = system.apply(cd)
    residual = (ac-system.rhs)[system.active]
    error = residual.norm()/system.rhs[system.active].norm().clamp_min(1e-30)
    objective = (cd*ac).sum()-2*(cd*system.rhs).sum()
    # Add the center-independent constant so total quadratic loss is meaningful.
    n2 = xd.square().sum(1)
    objective += (w.perpendicular*n2+w.quadratic*n2.square()).sum()
    loss = xd.new_zeros(())
    for s in range(0, len(x), chunk_rows):
        z = xd[s:s+chunk_rows]; c = cd[labels[s:s+chunk_rows]]
        valid = z.square().sum(1) > 0
        z, c = z[valid], c[valid]
        sq = z.square().sum(1); dot = (z*c).sum(1)
        eta = (threshold**2/sq)/((1-threshold**2/sq)/(x.shape[1]-1))
        parallel = (sq-dot).square()/sq
        loss += ((z-c).square().sum(1)+(eta-1)*parallel).sum()
    result = dict(anisotropic_loss=float(loss), zero_vector_count=int((n2==0).sum()),
                  loss_scope='nonzero rows; zero rows have zero legacy update weight and undefined directional loss',
                  regularized_update_objective=float(objective),
                  relative_system_residual=float(error))
    if reference is not None:
        result['rel_center_err'] = float((cd-reference.double()).norm()/reference.double().norm().clamp_min(1e-30))
    return result
