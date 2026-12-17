"""Unit tests for quadcoms.retrieval, quadcoms.alignment, and validation sweep."""

import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from quadcoms.alignment import (
    ProcrustesAlignment,
    fit_procrustes_alignment,
    fuse_aligned_views,
    modality_gap_metrics,
    procrustes_rotation,
)
from quadcoms.retrieval import (
    MassSpecGymCandidates,
    ReferenceIndex,
    candidate_rows_per_query,
    evaluate_configurations,
    fuse_query,
    inchikey14,
    recall_at_k,
)
from scripts.sweep_validation import run_sweep


def test_fuse_query_and_candidate_resolution():
    a = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    b = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    assert np.allclose(fuse_query(a, b, beta=1.0), a)
    assert np.allclose(fuse_query(a, b, beta=0.0), b)
    mid = fuse_query(a, b, beta=0.5)
    assert np.allclose(np.linalg.norm(mid, axis=1), 1.0)

    asp_canon = "CC(=O)Oc1ccccc1C(=O)O"
    asp_alt = "O=C(O)c1ccccc1OC(C)=O"  # non-canonical SMILES for aspirin
    decoy = "CC(=O)Oc1ccc(C(=O)O)cc1"

    cands = MassSpecGymCandidates({asp_canon: [decoy, asp_canon]})
    assert cands.resolve(asp_canon) == asp_canon
    assert cands.resolve(asp_alt) == asp_canon
    assert cands.resolve("invalid_smiles", stored_ik14=inchikey14(asp_canon)) == asp_canon
    assert cands.resolve("CCCCCCC") is None

    ref = ReferenceIndex([decoy, asp_canon])
    rows = candidate_rows_per_query([asp_canon, None], cands, ref, max_candidates=256)
    assert rows[0].tolist() == [0, 1]
    assert len(rows[1]) == 0


def test_recall_at_k_and_sweep():
    # Two queries: query 0 hits at rank 1 via graph (alpha=1) and misses via fps (alpha=0);
    # query 1 has no candidates (counts as miss in denominator).
    ref_graph = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    ref_fps = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    ref_ik14 = ["DECOYAAAAAAAAA", "TARGETAAAAAAAA"]

    merged = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    singles = {1: merged.copy(), 4: merged.copy()}
    query_ik14 = ["TARGETAAAAAAAA", "MISSINGAAAAAAA"]
    cand_rows = [np.array([0, 1]), np.array([], dtype=int)]

    r_graph = recall_at_k(merged, ref_graph, ref_fps, query_ik14, cand_rows, ref_ik14, alpha=1.0, ks=(1, 5))
    r_fps = recall_at_k(merged, ref_graph, ref_fps, query_ik14, cand_rows, ref_ik14, alpha=0.0, ks=(1, 5))
    assert r_graph == {1: 0.5, 5: 0.5}
    assert r_fps == {1: 0.0, 5: 0.5}

    cfg_res = evaluate_configurations(
        merged, singles, ref_graph, ref_fps, query_ik14, cand_rows, ref_ik14,
        [("g", 1, 1.0, 1.0), ("f", 4, 0.0, 0.0)], ks=(1, 5),
    )
    assert cfg_res["g"][1] == 0.5
    assert cfg_res["f"][1] == 0.0

    records = run_sweep(
        merged, singles, ref_graph, ref_fps, query_ik14, cand_rows, ref_ik14,
        pool_sizes=[1, 4], pool_n=4, betas=[0.0, 0.5, 1.0], alphas=[0.0, 1.0],
        beta_single=0.5, beta_pool=0.5,
    )
    stages = {r["stage"] for r in records}
    assert stages == {"pool_size", "beta_single", "beta_pool", "alpha_single", "alpha_pool"}


def test_procrustes_alignment_recovers_rotation_and_closes_gap(tmp_path):
    rng = np.random.default_rng(7)
    n, d = 60, 16
    base = rng.normal(size=(n, d))

    # Construct a known proper orthogonal rotation R (det = +1)
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    if np.linalg.det(q) < 0:
        q[:, -1] *= -1

    shift = rng.normal(loc=2.0, scale=0.5, size=(1, d))
    target = base @ q.T + shift

    r_est = procrustes_rotation(base - base.mean(0), target - target.mean(0))
    assert np.allclose(r_est.T @ r_est, np.eye(d), atol=1e-10)
    assert np.isclose(np.linalg.det(r_est), 1.0, atol=1e-10)
    assert np.allclose(r_est, q, atol=1e-10)

    views = {
        "graph": base,
        "fps": base @ q.T + shift,
        "merged": base @ q.T - shift,
        "single": base + 2.0 * shift,
    }
    raw_gap = modality_gap_metrics(views)
    assert raw_gap["graph__merged"]["centroid_distance"] > 1.0

    alignment = fit_procrustes_alignment(views, reference="graph")
    aligned = alignment.transform(views)
    aligned_gap = modality_gap_metrics(aligned)
    for pair, m in aligned_gap.items():
        assert m["centroid_distance"] < 1e-10, pair
        assert m["paired_l2"] < 1e-10, pair
        assert np.isclose(m["paired_cosine"], 1.0, atol=1e-10), pair

    # Save / load round-trip
    save_path = str(tmp_path / "procrustes.npz")
    alignment.save(save_path)
    reloaded = ProcrustesAlignment.load(save_path)
    reloaded_aligned = reloaded.transform(views)
    for v in views:
        assert np.allclose(reloaded_aligned[v], aligned[v], atol=1e-12)

    mol_f, spec_f = fuse_aligned_views(aligned, alpha=0.60, beta=0.20)
    assert mol_f.shape == (n, d)
    assert spec_f.shape == (n, d)
    assert np.allclose(np.sum(mol_f * spec_f, axis=1), 1.0, atol=1e-10)
