"""Deterministic modality-gap alignment: per-view mean-centering and paired orthogonal Procrustes.

Implements the 512-dimensional geometric alignment analyzed in the paper (Results:
"Deterministic geometric alignment bridges the modality gap", Fig. 4): each view is
mean-centered across compounds and rotated into the reference view's frame (default:
molecular graph) via an orthogonal Procrustes transformation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

VIEW_NAMES: Tuple[str, ...] = ("graph", "fps", "merged", "single")


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), 1e-12)
    norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return x / norms


def procrustes_rotation(reference: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Proper orthogonal matrix R (det(R) = +1) minimizing ||target @ R - reference||_F."""
    ref = np.asarray(reference, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    u, _, vt = np.linalg.svd(tgt.T @ ref, full_matrices=False)
    r = u @ vt
    if np.linalg.det(r) < 0:
        vt = vt.copy()
        vt[-1] *= -1
        r = u @ vt
    return r


@dataclass
class ProcrustesAlignment:
    """Per-view centroids and orthogonal rotations into a common reference frame."""

    reference: str
    means: Dict[str, np.ndarray]
    rotations: Dict[str, np.ndarray]

    def transform_view(self, view: str, embeddings: np.ndarray, l2_normalize: bool = False) -> np.ndarray:
        """Center and rotate a single view into the reference frame."""
        centered = np.asarray(embeddings, dtype=np.float64) - self.means[view]
        aligned = centered if view == self.reference else centered @ self.rotations[view]
        return _l2_normalize(aligned) if l2_normalize else aligned

    def transform(self, views: Mapping[str, np.ndarray], l2_normalize: bool = False) -> Dict[str, np.ndarray]:
        """Apply the fitted centering + Procrustes rotations to a dictionary of views."""
        return {v: self.transform_view(v, emb, l2_normalize=l2_normalize) for v, emb in views.items()}

    def save(self, path: str) -> None:
        """Save the fitted means and rotations to a compressed .npz file."""
        payload = {"reference": np.array(self.reference)}
        for v in self.means:
            payload[f"mean_{v}"] = self.means[v]
            payload[f"rot_{v}"] = self.rotations[v]
        np.savez(path, **payload)

    @classmethod
    def load(cls, path: str) -> "ProcrustesAlignment":
        data = np.load(path, allow_pickle=False)
        reference = str(data["reference"].item())
        means, rotations = {}, {}
        for k in data.files:
            if k.startswith("mean_"):
                v = k[len("mean_") :]
                means[v] = data[k]
                rotations[v] = data[f"rot_{v}"]
        return cls(reference=reference, means=means, rotations=rotations)


def fit_procrustes_alignment(
    views: Mapping[str, np.ndarray],
    reference: str = "graph",
) -> ProcrustesAlignment:
    """Fit per-view mean-centering and paired Procrustes rotations onto ``reference``.

    All arrays in ``views`` must have shape ``(N, D)`` with aligned compound rows.
    """
    if reference not in views:
        raise KeyError(f"Reference view {reference!r} not found in views {list(views)}")
    means = {v: np.asarray(emb, dtype=np.float64).mean(axis=0) for v, emb in views.items()}
    centered = {v: np.asarray(emb, dtype=np.float64) - means[v] for v, emb in views.items()}
    ref = centered[reference]
    dim = ref.shape[1]
    rotations = {}
    for v, c in centered.items():
        if c.shape != ref.shape:
            raise ValueError(f"View {v!r} has shape {c.shape}, expected {ref.shape}")
        rotations[v] = np.eye(dim, dtype=np.float64) if v == reference else procrustes_rotation(ref, c)
    return ProcrustesAlignment(reference=reference, means=means, rotations=rotations)


def fuse_aligned_views(
    aligned_views: Mapping[str, np.ndarray],
    alpha: float = 0.60,
    beta: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build L2-normalized fused molecular and spectral embeddings from aligned views."""
    g = _l2_normalize(aligned_views["graph"])
    f = _l2_normalize(aligned_views["fps"])
    m = _l2_normalize(aligned_views["merged"])
    s = _l2_normalize(aligned_views["single"])
    mol_fused = _l2_normalize(alpha * g + (1.0 - alpha) * f)
    spec_fused = _l2_normalize(beta * m + (1.0 - beta) * s)
    return mol_fused, spec_fused


def modality_gap_metrics(
    views: Mapping[str, np.ndarray],
    view_order: Sequence[str] | None = None,
) -> Dict[str, Dict[str, float]]:
    """Pairwise modality-gap metrics across views: centroid distance, paired cosine, paired L2."""
    names = list(view_order) if view_order is not None else list(views.keys())
    arrays = {v: np.asarray(views[v], dtype=np.float64) for v in names}
    unit = {v: _l2_normalize(a) for v, a in arrays.items()}
    out: Dict[str, Dict[str, float]] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            key = f"{a}__{b}"
            out[key] = {
                "centroid_distance": float(np.linalg.norm(arrays[a].mean(axis=0) - arrays[b].mean(axis=0))),
                "paired_cosine": float(np.sum(unit[a] * unit[b], axis=1).mean()),
                "paired_l2": float(np.linalg.norm(arrays[a] - arrays[b], axis=1).mean()),
            }
    return out
