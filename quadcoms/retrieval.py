"""Formula-constrained retrieval on MassSpecGym: candidate resolution, view fusion and Recall@K."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem

# Operating points selected on the validation split (paper, Methods: Inference-time view fusion).
FUSED_1 = dict(pool_size=1, beta=0.45, alpha=0.60)
FUSED_16 = dict(pool_size=16, beta=0.20, alpha=0.60)


def canonical_smiles(smiles: str) -> str:
    try:
        return Chem.CanonSmiles(smiles)
    except Exception:
        return smiles


def inchikey14(smiles: str) -> Optional[str]:
    """First block of the InChIKey (2D structure), or None if RDKit cannot parse the SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        ik = Chem.MolToInchiKey(mol)
    except Exception:
        return None
    return ik[:14] if ik else None


def _normalize(v: np.ndarray, axis: int = -1) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-12)


def fuse_query(merged: np.ndarray, single: np.ndarray, beta: float) -> np.ndarray:
    """e_query = normalize(beta * e_merged + (1 - beta) * e_single)."""
    return _normalize(beta * merged.astype(np.float32) + (1.0 - beta) * single.astype(np.float32))


class MassSpecGymCandidates:
    """MassSpecGym candidate JSON ({query SMILES: [candidate SMILES, ...]}) with robust query-key lookup."""

    def __init__(self, candidates: Dict[str, List[str]]):
        self.candidates = candidates
        self._canonical_key: Dict[str, str] = {}
        self._ik14_key: Dict[str, str] = {}
        for key in candidates:
            self._canonical_key.setdefault(canonical_smiles(key), key)
            ik = inchikey14(key)
            if ik:
                self._ik14_key.setdefault(ik, key)

    def resolve(self, smiles: str, stored_ik14: Optional[str] = None) -> Optional[str]:
        """Find the JSON key for a query: raw string, canonical SMILES, then InChIKey-14."""
        if smiles in self.candidates:
            return smiles
        canon = canonical_smiles(smiles)
        if canon in self.candidates:
            return canon
        if canon in self._canonical_key:
            return self._canonical_key[canon]
        for ik in (inchikey14(smiles), stored_ik14):
            if ik and ik in self._ik14_key:
                return self._ik14_key[ik]
        return None

    def get(self, key: Optional[str]) -> List[str]:
        return self.candidates.get(key, []) if key is not None else []


class ReferenceIndex:
    """Lookup from candidate SMILES to rows of the candidate-embedding table."""

    def __init__(self, ref_smiles: Sequence[str]):
        self.raw: Dict[str, List[int]] = defaultdict(list)
        self.canonical: Dict[str, List[int]] = defaultdict(list)
        self.ik14: List[Optional[str]] = []
        for i, s in enumerate(ref_smiles):
            self.raw[s].append(i)
            self.canonical[canonical_smiles(s)].append(i)
            self.ik14.append(inchikey14(s))

    def rows_for(self, candidate_smiles: Iterable[str]) -> np.ndarray:
        rows, seen = [], set()
        for s in candidate_smiles:
            for r in self.raw.get(s) or self.canonical.get(canonical_smiles(s), []):
                if r not in seen:
                    seen.add(r)
                    rows.append(r)
        return np.array(rows, dtype=int)


def candidate_rows_per_query(
    query_keys: Sequence[Optional[str]],
    candidates: MassSpecGymCandidates,
    ref_index: ReferenceIndex,
    max_candidates: int = 256,
) -> List[np.ndarray]:
    return [ref_index.rows_for(candidates.get(k)[:max_candidates]) for k in query_keys]


def recall_at_k(
    query: np.ndarray,
    ref_graph: np.ndarray,
    ref_fps: np.ndarray,
    query_ik14: Sequence[Optional[str]],
    candidate_rows: Sequence[np.ndarray],
    ref_ik14: Sequence[Optional[str]],
    alpha: float,
    ks: Sequence[int] = (1, 5, 20),
) -> Dict[int, float]:
    """Recall@K with candidate score alpha * cos(q, e_graph) + (1 - alpha) * cos(q, e_fps).

    A query is a hit if any top-K candidate shares its InChIKey-14. Queries with no
    candidates count as misses (denominator = all queries).
    """
    hits = {k: 0 for k in ks}
    for q, ik, rows in zip(query, query_ik14, candidate_rows):
        if len(rows) == 0 or ik is None:
            continue
        scores = alpha * (ref_graph[rows] @ q) + (1.0 - alpha) * (ref_fps[rows] @ q)
        order = rows[np.argsort(-scores, kind="stable")]
        for k in ks:
            if any(ref_ik14[r] == ik for r in order[:k]):
                hits[k] += 1
    return {k: hits[k] / len(query) for k in ks}


def evaluate_configurations(
    merged: np.ndarray,
    single_by_pool: Dict[int, np.ndarray],
    ref_graph: np.ndarray,
    ref_fps: np.ndarray,
    query_ik14: Sequence[Optional[str]],
    candidate_rows: Sequence[np.ndarray],
    ref_ik14: Sequence[Optional[str]],
    configurations: Sequence[Tuple[str, int, float, float]],
    ks: Sequence[int] = (1, 5, 20),
) -> Dict[str, Dict[int, float]]:
    """Run several (name, pool_size, beta, alpha) configurations on the same embeddings."""
    out = {}
    for name, pool, beta, alpha in configurations:
        q = fuse_query(merged, single_by_pool[pool], beta)
        out[name] = recall_at_k(q, ref_graph, ref_fps, query_ik14, candidate_rows, ref_ik14, alpha, ks)
    return out


# SI Table 3: every test configuration reported in Fig. 3g,h.
PAPER_TEST_CONFIGURATIONS = [
    ("Merged-only, alpha=1", 1, 1.0, 1.0),
    ("Single N=1, alpha=1", 1, 0.0, 1.0),
    ("Merged-only, alpha=0.6", 1, 1.0, 0.6),
    ("Single N=1, alpha=0.6", 1, 0.0, 0.6),
    ("Fused-1", 1, 0.45, 0.6),
    ("Single pool N=16, alpha=1", 16, 0.0, 1.0),
    ("Single pool N=16, alpha=0.6", 16, 0.0, 0.6),
    ("Fused-16", 16, 0.20, 0.6),
]
