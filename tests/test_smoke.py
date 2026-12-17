"""Smoke test: load the released model and embed a few molecules and spectra (no data needed).

Run with:  python -m pytest tests/  (or python tests/test_smoke.py)
"""

import os
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from quadcoms.featurization import featurize_batch, smiles_to_graph
from quadcoms.models import QuadCoMS
from quadcoms.retrieval import fuse_query
from quadcoms.vocabulary import load_vocabulary

MODEL = os.path.join(ROOT, "model")


def load_model():
    vm = load_vocabulary(os.path.join(MODEL, "vocabulary_merged_pct2.5.json"))
    vs = load_vocabulary(os.path.join(MODEL, "vocabulary_single_pct1.0.json"))
    weights = os.path.join(MODEL, "quadcoms_epoch150.pt")
    if os.path.exists(weights):
        return QuadCoMS.from_checkpoint(weights, vm, vs)
    return QuadCoMS(vm, vs).eval()


def test_embeddings_are_unit_norm():
    model = load_model()
    smiles = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
    graphs, fps = featurize_batch([smiles_to_graph(s) for s in smiles])
    merged = [[43.018, 121.028, 138.031, 163.039], [42.034, 110.071, 138.066, 195.088]]
    single_mz = [[121.028, 59.037], [138.066, 57.022]]
    single_int = [[0.7, 0.3], [0.6, 0.4]]
    single_type = [[0, 1], [0, 1]]
    with torch.inference_mode():
        g, f, m, s = model(graphs, fps, merged, single_mz, single_int, single_type)
    for e in (g, f, m, s):
        assert e.shape == (2, 512)
        assert torch.allclose(e.norm(dim=-1), torch.ones(2), atol=1e-5)
    q = fuse_query(m.numpy(), s.numpy(), beta=0.2)
    assert np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-5)


if __name__ == "__main__":
    test_embeddings_are_unit_norm()
    print("ok")
