"""Integration tests for model forward/loss, embedding utilities, inference example, and CLI scripts."""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from rdkit import Chem

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from examples.infer_example import build_query_inputs, rank_candidates
from quadcoms.data import build_query_set
from quadcoms.embedding import embed_molecules, embed_queries
from quadcoms.featurization import featurize_batch, smiles_to_graph
from quadcoms.models import QuadCoMS
from quadcoms.vocabulary import load_vocabulary

MODEL_DIR = os.path.join(ROOT, "model")


@pytest.fixture(scope="module")
def model():
    vm = load_vocabulary(os.path.join(MODEL_DIR, "vocabulary_merged_pct2.5.json"))
    vs = load_vocabulary(os.path.join(MODEL_DIR, "vocabulary_single_pct1.0.json"))
    weights = os.path.join(MODEL_DIR, "quadcoms_epoch150.pt")
    if os.path.exists(weights):
        return QuadCoMS.from_checkpoint(weights, vm, vs)
    return QuadCoMS(vm, vs).eval()


def test_contrastive_loss_and_gradients():
    vm = load_vocabulary(os.path.join(MODEL_DIR, "vocabulary_merged_pct2.5.json"))
    vs = load_vocabulary(os.path.join(MODEL_DIR, "vocabulary_single_pct1.0.json"))
    m = QuadCoMS(vm, vs).train()

    smiles = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
    graphs, fps = featurize_batch([smiles_to_graph(s) for s in smiles])
    embs = m(
        graphs,
        fps,
        [[43.018, 121.028], [110.071, 138.066]],
        [[121.028, 59.037], [138.066, 57.022]],
        [[0.7, 0.3], [0.6, 0.4]],
        [[0, 1], [0, 1]],
    )
    loss = m.contrastive_loss(*embs)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    loss.backward()
    assert m.temperature.grad is not None


def test_embed_molecules_and_queries(model):
    asp = "CC(=O)Oc1ccccc1C(=O)O"
    caf = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
    salt = "CC(=O)[O-].[Na+]"

    kept_cand, g_cand, f_cand = embed_molecules(model, [asp, salt, "bad_smiles"], batch_size=2, workers=1, require_connected=False)
    assert kept_cand == [asp, salt]
    assert g_cand.shape == (2, 512)
    assert f_cand.shape == (2, 512)

    kept_conn, _, _ = embed_molecules(model, [asp, salt], batch_size=2, workers=1, require_connected=True)
    assert kept_conn == [asp]

    merged_df = pd.DataFrame(
        [
            {"smiles": asp, "inchikey_mol": Chem.MolToInchiKey(Chem.MolFromSmiles(asp)), "combined_mz": [43.018, 121.028, 138.031]},
            {"smiles": caf, "inchikey_mol": Chem.MolToInchiKey(Chem.MolFromSmiles(caf)), "combined_mz": [110.071, 138.066, 195.088]},
        ]
    )
    single_df = pd.DataFrame(
        [
            {"smiles": asp, "mz": [121.028, 59.037], "intensity": [0.7, 0.3], "is_neutral_loss": [0, 1], "spectrum_id": "1"},
            {"smiles": asp, "mz": [138.031, 43.018], "intensity": [0.6, 0.4], "is_neutral_loss": [0, 1], "spectrum_id": "2"},
            {"smiles": caf, "mz": [138.066, 57.022], "intensity": [0.8, 0.2], "is_neutral_loss": [0, 1], "spectrum_id": "3"},
        ]
    )
    qset = build_query_set(merged_df, single_df)
    m_emb, s_emb = embed_queries(model, qset, pool_sizes=(1, 2), seed=42, batch_size=2)
    assert m_emb.shape == (2, 512)
    assert s_emb[1].shape == (2, 512)
    assert s_emb[2].shape == (2, 512)
    assert np.allclose(np.linalg.norm(m_emb, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(s_emb[2], axis=1), 1.0, atol=1e-5)


def test_inference_example_runs(model):
    replicates = [([43.018, 121.028, 138.031], [20.0, 100.0, 50.0])]
    merged_mz, s_mz, s_int, s_type = build_query_inputs(replicates, precursor_mz=181.050)
    assert len(merged_mz) > 0
    assert len(s_mz) == len(s_int) == len(s_type) == 1

    cands = ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Oc1ccc(C(=O)O)cc1", "O=C(O)/C=C/c1ccc(O)c(O)c1"]
    ranked = rank_candidates(model, replicates, 181.050, cands, alpha=0.60, beta=0.45)
    assert len(ranked) == 3
    scores = [score for _, score in ranked]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize(
    "script",
    [
        "scripts/download_weights.py",
        "scripts/download_massspecgym.py",
        "scripts/prepare_massspecgym.py",
        "scripts/prepare_data.py",
        "scripts/mces_filter.py",
        "scripts/train.py",
        "scripts/embed_candidates.py",
        "scripts/evaluate.py",
        "scripts/sweep_validation.py",
        "scripts/align_embeddings.py",
    ],
)
def test_cli_scripts_help(script):
    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage:" in proc.stdout.lower()
