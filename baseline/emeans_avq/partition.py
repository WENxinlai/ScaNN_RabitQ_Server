"""Load the audited external E-means package without changing installed Faiss."""
import hashlib
import importlib.util
import sys
import types
import importlib
from pathlib import Path
import torch

DEFAULT_SOURCE = Path('/home/lwx/.worktrees/paper-writing/paper_analysis/related_papers/software/faiss_e_means/contrib/e_means')


def load_emeans(source=DEFAULT_SOURCE):
    source = Path(source).resolve()
    name = '_isolated_emeans_' + hashlib.sha256(str(source).encode()).hexdigest()[:12]
    if name not in sys.modules:
        # Import the official tensor module directly. Package __init__ eagerly
        # imports the unused NumPy/Faiss CPU backend; TCR has no Faiss dependency.
        module = types.ModuleType(name)
        module.__path__ = [str(source)]
        sys.modules[name] = module
        try:
            module.QuantizedEmeans = importlib.import_module(name+'.e_means_quantized').QuantizedEmeans
        except Exception:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name].QuantizedEmeans


@torch.no_grad()
def fit(x, k=2000, seed=100, epochs=5, source=DEFAULT_SOURCE):
    if x.dtype != torch.float32:
        raise ValueError('Native FP32 input required')
    cls = load_emeans(source)
    model = cls(x.shape[1], k, nepochs=epochs, seed=seed, quantizer=None,
                assignment_backend='native')
    centers, _ = model.train(x)
    # The final-epoch labels describe moving centers. Explicitly reassign every
    # base row to the final centers, with its cost inside partition preparation.
    distances, labels = model.assign(x)
    labels = labels.long()
    assert labels.shape == (len(x),) and bool(((labels >= 0) & (labels < k)).all())
    return centers.float().contiguous(), labels, dict(recipe=model.recipe,
        assignment_recipe=model.assignment_recipe, final_reassignment=True,
        source=str(source), seed=seed, epochs=epochs)
