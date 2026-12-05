"""Small mathematical gates, not performance measurements."""
import argparse
import json
from pathlib import Path
import torch
from .solvers import (legacy_weights, MatrixFreeSystem, update_centers_cholesky)


@torch.no_grad()
def check(device):
    torch.manual_seed(100)
    results = []
    for d in (17, 128, 256):
        x = torch.nn.functional.normalize(torch.randn(137, d, device=device, dtype=torch.float64), dim=1)
        labels = torch.arange(len(x), device=device) % 7  # cluster 7 deliberately empty
        old = torch.randn(8, d, device=device, dtype=x.dtype)*.03
        w = legacy_weights(x)
        sys = MatrixFreeSystem(x, labels, 8, w, chunk_rows=19)
        mats = torch.stack([torch.eye(d, device=device, dtype=x.dtype)*sys.alpha[j]
                           + x[labels == j].T@(x[labels == j]*w.quadratic[labels == j, None]) for j in range(8)])
        ref = torch.linalg.solve(mats, sys.rhs)
        ref[-1] = old[-1]
        op_err = float((sys.apply(old)-torch.bmm(mats, old[..., None]).squeeze(-1)).abs().max())
        assert op_err < 1e-12
        solved = sys.cg(old, 50)
        rel = float((solved-ref).norm()/ref.norm())
        assert rel < 1e-12, rel
        assert torch.equal(solved[-1], old[-1])
        assert float((sys.cg(ref, 5)-ref).abs().max()) < 1e-12
        mu = sys.rhs/sys.rhs.norm(dim=1).clamp_min(1e-100)[:, None]
        beta = x.new_zeros(8)
        beta.index_add_(0, labels, w.quadratic*(x*mu[labels]).sum(1).square())
        rankmat = torch.eye(d, device=device, dtype=x.dtype)[None]*sys.alpha[:, None, None] + beta[:, None, None]*mu[:, :, None]*mu[:, None, :]
        rankref = torch.linalg.solve(rankmat, sys.rhs); rankref[-1] = old[-1]
        assert torch.allclose(sys.rank1(old), rankref, atol=1e-12, rtol=1e-12)
        # The regularized SPD quadratic must decrease at each CG step.
        losses = []
        for steps in (0, 1, 2, 3, 5):
            c = old if steps == 0 else sys.cg(old, steps)
            losses.append(float((c*sys.apply(c)).sum()-2*(c*sys.rhs).sum()))
        assert all(b <= a+1e-10 for a,b in zip(losses,losses[1:]))
        native_error = None
        if device == 'cuda':
            xf, of = x.float(), old.float()
            ss = MatrixFreeSystem(xf, labels, 8, legacy_weights(xf), chunk_rows=19)
            cg = ss.cg(of, 30)
            for cached in (False, True):
                native = update_centers_cholesky(xf, labels, of, cached=cached)
                native_error = float((cg-native).norm()/native.norm())
                assert native_error < 5e-6, (d, cached, native_error)
                assert torch.equal(native[-1], of[-1])
        results.append(dict(d=d, operator_max_error=op_err, converged_cg_relative_error=rel,
                            native_fp32_relative_error=native_error, cg_objectives=losses))
    # Zero RHS, singleton, and repeated directions must stay finite.
    x = torch.tensor([[1.,0.],[-1.,0.],[0.,1.],[0.,0.]], device=device, dtype=torch.float64)
    lab = torch.tensor([0,0,1,1], device=device)
    old = torch.ones(3,2,device=device,dtype=x.dtype)
    sys = MatrixFreeSystem(x, lab, 3, legacy_weights(x))
    for c in (sys.cg(old,5), sys.rank1(old)):
        assert torch.isfinite(c).all() and torch.equal(c[-1],old[-1])
        assert c[0].norm()<1e-12
    return dict(passed=True, device=device, tests=results,
                edge_cases=['empty cluster','zero RHS','singleton','negative quadratic weight','exact warm start','chunked operator'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--out')
    args = parser.parse_args()
    torch.set_num_threads(1 if args.device == 'cpu' else 4)
    torch.backends.cuda.matmul.allow_tf32 = False
    result = check(args.device)
    text = json.dumps(result, indent=2)+'\n'
    if args.out:
        path = Path(args.out); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text)
    print(text)
