"""Product codebooks and batched noise-shaped encoding, CPU/CUDA PyTorch.

The encoding objective uses the ORIGINAL vector direction even when quantizing
residuals. Follows ScaNN's IndexDatapointNoiseShaped coordinate policy; this is
an independent implementation, not a binary-exact port of ScaNN.
"""
import torch


@torch.no_grad()
def train_codebooks(residuals, subdim=2, words=256, rounds=20, seed=100,
                    train_size=100_000, row_chunk=4096):
    """Shared residual PQ codebooks, ordinary Lloyd updates, base-only sampling.

    Train one subspace at a time to bound training scratch. Freeze books in
    FP16 BEFORE encoding, so PQ and AVQ optimize the actual stored codewords.
    Empty codewords retain their previous values; all training costs count.
    """
    n, d = residuals.shape
    if d % subdim or not 1 < words <= 256 or min(n, train_size) < words:
        raise ValueError('Require divisible dimension, 2..256 words, enough rows')
    g = torch.Generator(device=residuals.device).manual_seed(seed)
    sample = residuals[torch.randperm(n, generator=g, device=residuals.device)[:train_size]].float()
    books = []
    for m in range(d // subdim):
        rows = sample[:, m*subdim:(m+1)*subdim].contiguous()
        c = rows[torch.randperm(len(rows), generator=g, device=rows.device)[:words]].clone()
        for _ in range(rounds):
            sums = torch.zeros_like(c)
            counts = torch.zeros(words, device=c.device, dtype=torch.int64)
            for a in range(0, len(rows), row_chunk):
                v = rows[a:a+row_chunk]
                loss = (v[:, None, :] - c[None, :, :]).square().sum(-1)
                label = loss.argmin(1)
                sums.index_add_(0, label, v)
                counts += torch.bincount(label, minlength=words)
            c = torch.where(counts[:, None] > 0, sums/counts.clamp_min(1)[:, None], c)
        books.append(c.half())
    return torch.stack(books).contiguous()


def decode(codes, books):
    """Residual reconstruction (diagnostic; do not use full decode in main query)."""
    m = torch.arange(books.shape[0], device=codes.device)
    return books[m[None, :], codes.long()].flatten(1)


def threshold_eta(original, threshold):
    norm2 = original.double().square().sum(1)
    if not 0 <= threshold or bool((norm2 <= threshold**2).any()):
        raise ValueError('Threshold must be nonnegative and below every vector norm')
    return (original.shape[1]-1) * threshold**2 / (norm2-threshold**2)


def objective(original, residuals, codes, books, eta):
    e = residuals.double() - decode(codes, books).double()
    direction = original.double() / original.double().norm(dim=1, keepdim=True)
    parallel = (e * direction).sum(1)
    return e.square().sum(1) + (eta-1)*parallel.square()


@torch.no_grad()
def encode(original, residuals, books, *, avq=True, threshold=.2,
           rounds=10, row_chunk=256, eta_override=None):
    """Bounded-workspace vectorized reference; NOT yet a tuned CUDA encoder.

    Workspace O(row_chunk * subspaces * words * subdim), not N*M*words.
    Each row visits subspaces in descending initial PQ error, at most 10 sweeps.
    Keep the old code on equal cost. Reject increased parallel-error square,
    as in official OptimizeSingleSubspace. FP64 statistics mirror its double
    accumulators. Subspace ties use ascending subspace ID (explicit convention).
    """
    n, d = original.shape
    m, words, subdim = books.shape
    if residuals.shape != original.shape or m*subdim != d or not 1 < words <= 256:
        raise ValueError('Invalid shapes or codebook size')
    if not bool(torch.isfinite(original).all() and torch.isfinite(residuals).all()
                and torch.isfinite(books).all()) or bool((original.norm(dim=1) == 0).any()):
        raise ValueError('Finite inputs and nonzero original vectors required')
    eta_all = threshold_eta(original, threshold) if eta_override is None else torch.full(
        (n,), eta_override, device=original.device, dtype=torch.float64)
    if avq and bool((eta_all < 1).any()):
        raise ValueError('This AVQ experiment requires parallel weight >= perpendicular weight')
    output = torch.empty(n, m, dtype=torch.uint8, device=original.device)
    changed_total = 0
    for a in range(0, n, row_chunk):
        x = original[a:a+row_chunk].double()
        r = residuals[a:a+row_chunk].double().reshape(-1, m, subdim)
        unit = (x/x.norm(dim=1, keepdim=True)).reshape(-1, m, subdim)
        errors = r[:, :, None, :] - books.double()[None, :, :, :]
        norms = errors.square().sum(-1)
        projections = (errors*unit[:, :, None, :]).sum(-1)
        del errors
        codes = norms.argmin(-1)
        initial = codes.clone()
        if avq:
            old_norm = norms.gather(2, codes[:, :, None]).squeeze(2)
            old_proj = projections.gather(2, codes[:, :, None]).squeeze(2)
            total_proj = old_proj.sum(1)
            order = old_norm.argsort(dim=1, descending=True, stable=True)
            row = torch.arange(len(x), device=x.device)
            eta = eta_all[a:a+len(x)]
            for _ in range(rounds):
                changes = torch.zeros(len(x), dtype=torch.bool, device=x.device)
                for j in range(m):
                    sub = order[:, j]
                    old_code = codes[row, sub]
                    pn, pp = norms[row, sub], projections[row, sub]
                    op, on = pp[row, old_code], pn[row, old_code]
                    new_proj = total_proj[:, None] - op[:, None] + pp
                    parallel_delta = new_proj.square() - total_proj[:, None].square()
                    delta = pn - on[:, None] + (eta[:, None]-1)*parallel_delta
                    delta.masked_fill_(parallel_delta > 0, float('inf'))
                    delta[row, old_code] = 0  # exact keep-old option
                    best_delta, best = delta.min(1)
                    accept = best_delta < 0
                    chosen = torch.where(accept, best, old_code)
                    total_proj = torch.where(accept, new_proj[row, chosen], total_proj)
                    codes[row, sub] = chosen
                    changes |= accept
                if not bool(changes.any()):
                    break
        changed_total += int((codes != initial).any(1).sum())
        output[a:a+len(x)] = codes.to(torch.uint8)
    return output, dict(changed_vectors=changed_total, implementation='batched_torch_fp64_reference',
                       avq=avq, threshold=threshold, max_rounds=rounds)
