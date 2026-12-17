#!/usr/bin/env python3
"""Minimal self-contained example: rank candidate molecules for a query MS/MS spectrum.

Requires no external dataset files. Shows how to:
  1. Clean raw MS/MS peak lists (m/z, intensity, precursor m/z) into QuadCoMS single and merged views.
  2. Load the pretrained QuadCoMS model and vocabularies.
  3. Embed a custom list of candidate SMILES (graph + fingerprint views).
  4. Fuse query views (beta) and candidate views (alpha) to rank candidates by cosine similarity.

Run from the repository root:
  python examples/infer_example.py
"""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from quadcoms.featurization import featurize_batch, smiles_to_graph
from quadcoms.models import QuadCoMS
from quadcoms.preprocessing import _group_peaks, clean_peaks
from quadcoms.retrieval import fuse_query
from quadcoms.vocabulary import load_vocabulary

MODEL_DIR = os.path.join(ROOT, "model")


def build_query_inputs(replicates, precursor_mz: float):
    """Convert raw MS/MS replicates [(mz_list, int_list), ...] into QuadCoMS inputs."""
    single_mz, single_int, single_type = [], [], []
    all_merged_peaks = set()

    for frags, intensities in replicates:
        cleaned_mz, cleaned_int, neutral_losses = clean_peaks(frags, intensities, precursor_mz)
        single_mz.append(cleaned_mz + neutral_losses)
        single_int.append(cleaned_int + cleaned_int)
        single_type.append([0] * len(cleaned_mz) + [1] * len(neutral_losses))
        all_merged_peaks.update(cleaned_mz)
        all_merged_peaks.update(neutral_losses)

    sorted_mz = sorted(all_merged_peaks)
    merged_mz = [round(float(np.mean([sorted_mz[i] for i in g])), 3) for g in _group_peaks(sorted_mz)]
    return merged_mz, single_mz, single_int, single_type


def rank_candidates(
    model: QuadCoMS,
    replicates,
    precursor_mz: float,
    candidate_smiles: list,
    alpha: float = 0.60,
    beta: float = 0.45,
    device: str = "cpu",
):
    """Return candidates sorted by descending QuadCoMS fused similarity score."""
    merged_mz, single_mz, single_int, single_type = build_query_inputs(replicates, precursor_mz)
    graphs, fps = featurize_batch([smiles_to_graph(s) for s in candidate_smiles])

    with torch.inference_mode():
        e_graph = model.encode_molecule(graphs.to(device)).float().cpu().numpy()
        e_fps = model.encode_fingerprint(fps.to(device)).float().cpu().numpy()
        e_merged = model.encode_merged([merged_mz]).float().cpu().numpy()
        e_singles = model.encode_single(single_mz, single_int, single_type).float().cpu()
        e_single = (F.normalize(e_singles.mean(0, keepdim=True), dim=-1) if len(e_singles) > 1 else e_singles).numpy()

    query = fuse_query(e_merged, e_single, beta=beta)[0]
    scores = alpha * (e_graph @ query) + (1.0 - alpha) * (e_fps @ query)
    order = np.argsort(-scores)
    return [(candidate_smiles[i], float(scores[i])) for i in order]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab_merged = load_vocabulary(os.path.join(MODEL_DIR, "vocabulary_merged_pct2.5.json"))
    vocab_single = load_vocabulary(os.path.join(MODEL_DIR, "vocabulary_single_pct1.0.json"))
    weights = os.path.join(MODEL_DIR, "quadcoms_epoch150.pt")

    if os.path.exists(weights):
        model = QuadCoMS.from_checkpoint(weights, vocab_merged, vocab_single, map_location=device).to(device)
    else:
        print(f"Note: {weights} not found; using randomly initialized weights for demonstration.")
        model = QuadCoMS(vocab_merged, vocab_single).to(device).eval()

    # Illustrative [M+H]+ MS/MS spectra for acetylsalicylic acid (aspirin, C9H8O4, [M+H]+ = 181.050)
    precursor_mz = 181.050
    replicates = [
        ([43.018, 65.039, 93.034, 121.028, 138.031, 163.039], [18.0, 12.0, 22.0, 100.0, 64.0, 35.0]),
        ([43.018, 93.034, 121.028, 139.039, 163.039], [25.0, 15.0, 100.0, 48.0, 30.0]),
    ]

    # Formula-matched C9H8O4 candidate isomers
    candidates = [
        ("Aspirin (target)", "CC(=O)Oc1ccccc1C(=O)O"),
        ("4-Acetoxybenzoic acid", "CC(=O)Oc1ccc(C(=O)O)cc1"),
        ("Caffeic acid", "O=C(O)/C=C/c1ccc(O)c(O)c1"),
        ("Methyl 2-formylbenzoate", "COC(=O)c1ccccc1C=O"),
        ("Homophthalic acid", "O=C(O)Cc1ccccc1C(=O)O"),
    ]
    names = {smi: name for name, smi in candidates}

    # With multiple replicates use beta=0.20 (Fused-16 setting); with one replicate use beta=0.45 (Fused-1).
    ranked = rank_candidates(
        model, replicates, precursor_mz, [smi for _, smi in candidates], alpha=0.60, beta=0.20, device=device
    )
    print("Ranked candidates (alpha=0.60, beta=0.20):")
    for rank, (smi, score) in enumerate(ranked, start=1):
        print(f"  {rank}. {names[smi]:26s}  score={score:.4f}  {smi}")


if __name__ == "__main__":
    main()
