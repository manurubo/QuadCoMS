"""Unit tests for quadcoms.featurization and quadcoms.vocabulary."""

import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from quadcoms.featurization import (
    EDGE_DIM,
    FP_BITS,
    GRAPH_DIM,
    NODE_DIM,
    featurize_batch,
    featurize_graph,
    is_valid_graph,
    smiles_to_graph,
)
from quadcoms.vocabulary import build_vocabulary, load_vocabulary, peak_bins, save_vocabulary


def test_smiles_to_graph_and_validation():
    aspirin = smiles_to_graph("CC(=O)Oc1ccccc1C(=O)O")
    assert aspirin is not None
    assert is_valid_graph(aspirin)

    # Invalid SMILES
    assert smiles_to_graph("not_a_smiles") is None
    assert not is_valid_graph(None)

    # Disconnected salt fails is_valid_graph (require_connected)
    salt = smiles_to_graph("CC(=O)[O-].[Na+]")
    assert salt is not None
    assert not is_valid_graph(salt)

    # Too few nodes (< MIN_ATOMS=5, water has 3 atoms including H)
    water = smiles_to_graph("O")
    assert water is not None
    assert not is_valid_graph(water)


def test_featurize_graph_and_batch_dimensions():
    smiles = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
    graphs = [smiles_to_graph(s) for s in smiles]

    data, fp = featurize_graph(graphs[0])
    assert data.x.shape[1] == NODE_DIM
    assert data.edge_attr.shape[1] == EDGE_DIM
    assert data.xA.shape == (GRAPH_DIM,)
    assert fp.shape == (FP_BITS,)
    assert set(fp.unique().tolist()).issubset({0.0, 1.0})
    assert fp.sum().item() > 0

    batch, fps = featurize_batch(graphs)
    assert batch.num_graphs == 2
    assert fps.shape == (2, FP_BITS)
    assert torch.all(torch.isfinite(batch.x))
    assert torch.all(torch.isfinite(batch.edge_attr))
    assert torch.all(torch.isfinite(batch.xA))


def test_peak_bins_bounds():
    bins = peak_bins([-1.0, 0.0, 100.005, 999.995, 1000.0, 1200.0])
    assert bins == [0, 10000, 99999]


def test_build_and_roundtrip_vocabulary(tmp_path):
    # 4 spectra: peak at 100.005 appears in 3/4 eligible (75%); peak at 500.005 appears in 1/2 eligible (50%)
    # peak at 50.005 appears in 1/4 eligible (25%)
    mz_lists = [
        [50.005, 100.005],
        [100.005],
        [100.005, 500.005],
        [600.005],
    ]
    exact_masses = [200.0, 200.0, 600.0, 700.0]

    vocab = build_vocabulary(mz_lists, exact_masses, min_percentage=40.0)
    # 100.005 (75%), 500.005 (50%), 600.005 (50%, only 2 spectra have mass >= 600) should be retained; 50.005 (25%) dropped
    assert vocab["num_frequent_bins"] == 3
    assert 10000 in vocab["bin_to_vocab"]
    assert 50000 in vocab["bin_to_vocab"]
    assert 60000 in vocab["bin_to_vocab"]
    assert 5000 not in vocab["bin_to_vocab"]
    # Vocab indices are 0-based in increasing m/z order
    assert sorted(vocab["bin_to_vocab"].values()) == [0, 1, 2]
    assert vocab["bin_to_vocab"][10000] < vocab["bin_to_vocab"][50000] < vocab["bin_to_vocab"][60000]

    out_path = str(tmp_path / "vocab.json")
    save_vocabulary(vocab, out_path)
    loaded = load_vocabulary(out_path)
    assert loaded["bin_to_vocab"] == vocab["bin_to_vocab"]
    assert loaded["num_frequent_bins"] == vocab["num_frequent_bins"]


def test_shipped_vocabularies_match_paper_counts():
    model_dir = os.path.join(ROOT, "model")
    vm = load_vocabulary(os.path.join(model_dir, "vocabulary_merged_pct2.5.json"))
    vs = load_vocabulary(os.path.join(model_dir, "vocabulary_single_pct1.0.json"))
    assert vm["num_frequent_bins"] == 939
    assert vs["num_frequent_bins"] == 780
    assert len(vm["bin_to_vocab"]) == 939
    assert len(vs["bin_to_vocab"]) == 780
