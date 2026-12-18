"""Batch embedding of candidate molecules and of spectral queries with a trained QuadCoMS model."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from tqdm import tqdm

from quadcoms.data import QuerySet, fixed_single, pooled_singles
from quadcoms.featurization import MAX_ATOMS, MIN_ATOMS, featurize_graph, is_valid_graph, smiles_to_graph
from quadcoms.models import QuadCoMS


def _featurize(smiles: str, require_connected: bool):
    try:
        graph = smiles_to_graph(smiles)
        if graph is None or not (MIN_ATOMS <= graph.number_of_nodes() <= MAX_ATOMS):
            return None
        if require_connected and not is_valid_graph(graph):
            return None
        data, fp = featurize_graph(graph)
        # Return NumPy arrays across processes to avoid exhausting shared-memory mmaps/FDs.
        return (
            data.x.numpy(),
            data.edge_index.numpy(),
            data.edge_attr.numpy(),
            data.xA.numpy(),
            fp.numpy(),
        )
    except Exception:
        return None


def _arrays_to_feature(arrays):
    x, edge_index, edge_attr, xA, fp = arrays
    data = Data(
        x=torch.from_numpy(x),
        edge_index=torch.from_numpy(edge_index),
        edge_attr=torch.from_numpy(edge_attr),
        xA=torch.from_numpy(xA),
    )
    return data, torch.from_numpy(fp)


def _featurize_chunk(args):
    smiles, require_connected = args
    return [_featurize(s, require_connected) for s in smiles]


@torch.inference_mode()
def embed_molecules(
    model: QuadCoMS,
    smiles: Sequence[str],
    batch_size: int = 128,
    workers: int = 8,
    require_connected: bool = False,
    device: str = "cpu",
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Graph and fingerprint embeddings. Molecules that cannot be featurized are dropped.

    Candidates are kept even if disconnected (e.g. salts), as long as they have 5-150 graph nodes.
    """
    kept, graph_emb, fp_emb = [], [], []
    chunks = [list(smiles[i : i + batch_size]) for i in range(0, len(smiles), batch_size)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(_featurize_chunk, [(c, require_connected) for c in chunks])
        for chunk, feats in tqdm(zip(chunks, results), total=len(chunks), desc="Embedding molecules"):
            ok = [(s, _arrays_to_feature(f)) for s, f in zip(chunk, feats) if f is not None]
            if not ok:
                continue
            batch = Batch.from_data_list([f[0] for _, f in ok]).to(device)
            fps = torch.stack([f[1] for _, f in ok]).to(device)
            graph_emb.append(model.encode_molecule(batch).float().cpu().numpy())
            fp_emb.append(model.encode_fingerprint(fps).float().cpu().numpy())
            kept += [s for s, _ in ok]
    return kept, np.concatenate(graph_emb), np.concatenate(fp_emb)


@torch.inference_mode()
def _encode_singles(model: QuadCoMS, spectra: Sequence[dict], batch_size: int) -> torch.Tensor:
    out = []
    for i in range(0, len(spectra), batch_size):
        chunk = spectra[i : i + batch_size]
        out.append(
            model.encode_single(
                [s["mz"] for s in chunk], [s["intensity"] for s in chunk], [s["is_neutral_loss"] for s in chunk]
            ).float().cpu()
        )
    return torch.cat(out)


@torch.inference_mode()
def embed_queries(
    model: QuadCoMS,
    queries: QuerySet,
    pool_sizes: Sequence[int] = (1, 16),
    seed: int = 42,
    batch_size: int = 128,
) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Merged-spectrum embeddings and single-spectrum embeddings per pool size.

    Pool size 1 uses the fixed replicate (lowest spectrum_id); pool size N > 1 mean-pools up to N
    randomly drawn replicates (deterministic per molecule) and re-normalizes.
    """
    merged = []
    for i in tqdm(range(0, len(queries), batch_size), desc="Merged spectra"):
        merged.append(model.encode_merged(queries.merged_mz[i : i + batch_size]).float().cpu())
    merged = torch.cat(merged).numpy()

    singles: Dict[int, np.ndarray] = {}
    for n in pool_sizes:
        if n == 1:
            picked = [[fixed_single(e)] for e in queries.singles]
        else:
            picked = [pooled_singles(s, e, n, seed) for s, e in zip(queries.smiles, queries.singles)]
        flat = [s for group in picked for s in group]
        emb = _encode_singles(model, flat, batch_size * 8)
        pooled, start = [], 0
        for group in tqdm(picked, desc=f"Single spectra (N={n})", leave=False):
            chunk = emb[start : start + len(group)]
            pooled.append(F.normalize(chunk.mean(0), dim=-1) if len(group) > 1 else chunk[0])
            start += len(group)
        singles[n] = torch.stack(pooled).numpy()
    return merged, singles
