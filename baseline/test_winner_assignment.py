"""Check winner invalidation, global tie IDs, unchanged rounds and NaN recovery."""
import torch
from baseline.index_build_kernels.optimized import Builder
from baseline.index_build_kernels.winner import WinnerBuilder


def main():
    torch.manual_seed(100)
    torch.backends.cuda.matmul.allow_tf32 = False
    for d in (2, 128, 512):
        x = torch.randn(139, d, device="cuda")
        x[0] = 0
        eta = torch.full((len(x), 1), 2., device=x.device)
        centers = x[:17].clone()
        winner = WinnerBuilder(x, eta, 32, 17)
        brute = Builder(x, eta, 32, 17)
        for step in range(9):
            if step == 1:
                centers[0] = centers[1]  # Former winner moves; unchanged runner-up may win.
            if step == 2:
                centers[0] = centers[4]  # A moved lower ID ties the old winner.
            if step == 3:
                centers[12] = centers[4]  # A moved higher ID ties the old winner.
            if step == 5:
                centers[8, 0] = float("nan")
            if step == 6:
                centers[8] = x[8]
            if step == 7:
                centers.add_(.5)
            labels, losses = winner.assign(centers)
            ref, values = brute.assign(centers)
            assert torch.equal(labels, ref), (d, step, [(j, int(labels[j]), int(ref[j]), float(losses[j]), float(values[j])) for j in (labels != ref).nonzero().flatten().tolist()[:5]])
            torch.testing.assert_close(losses, values, atol=5e-4, rtol=2e-5)
            if step == 4:
                assert winner.rescanned_rows == 0
    print("PASS: 27 same-center checks across D=2/128/512")


if __name__ == "__main__":
    main()
