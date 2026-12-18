"""Spectral datasets: merged (consensus) spectra, single-spectrum catalogs and evaluation query sets.

Expected inputs (pandas pickles produced by the data-curation step):
  merged: one row per molecule with columns smiles, inchikey_mol, combined_mz
  single: one row per spectrum with columns smiles, mz, intensity, is_neutral_loss, spectrum_id
"""

from __future__ import annotations

import os
import pickle
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data
from tqdm import tqdm

from quadcoms.featurization import featurize_graph, is_valid_graph, smiles_to_graph

SingleSpectrum = dict  # {"mz": [...], "intensity": [...], "is_neutral_loss": [...], "spectrum_id": ...}


def load_pickle(path: str) -> pd.DataFrame:
    with open(path, "rb") as f:
        return pickle.load(f)


def merged_table(merged: pd.DataFrame) -> pd.DataFrame:
    """One row per SMILES with columns smiles, inchikey, merged_mz."""
    df = merged[["inchikey_mol", "smiles", "combined_mz"]].rename(
        columns={"inchikey_mol": "inchikey", "combined_mz": "merged_mz"}
    )
    return df.drop_duplicates(subset=["smiles"]).reset_index(drop=True)


def single_catalog(singles: pd.DataFrame) -> Dict[str, List[SingleSpectrum]]:
    """SMILES -> list of its single spectra, in table order."""
    catalog: Dict[str, List[SingleSpectrum]] = defaultdict(list)
    cols = ["smiles", "mz", "intensity", "is_neutral_loss"]
    has_id = "spectrum_id" in singles.columns
    for row in singles[cols + (["spectrum_id"] if has_id else [])].itertuples(index=False):
        catalog[row.smiles].append(
            {
                "mz": list(row.mz),
                "intensity": list(row.intensity),
                "is_neutral_loss": list(row.is_neutral_loss),
                "spectrum_id": row.spectrum_id if has_id else None,
            }
        )
    return dict(catalog)


def fixed_single(entries: Sequence[SingleSpectrum]) -> SingleSpectrum:
    """Deterministic evaluation replicate: the one with the lowest spectrum_id."""
    i = min(range(len(entries)), key=lambda j: entries[j]["spectrum_id"] if entries[j]["spectrum_id"] is not None else j)
    return entries[i]


def pooled_singles(smiles: str, entries: Sequence[SingleSpectrum], n: int, seed: int = 42) -> List[SingleSpectrum]:
    """Up to n replicates drawn deterministically per molecule (all of them if fewer than n)."""
    if len(entries) <= n:
        return list(entries)
    return random.Random(f"{seed}:{smiles}").sample(list(entries), n)


@dataclass
class QuerySet:
    """Evaluation queries: one molecule per InChIKey-14, with its merged spectrum and single catalog."""

    smiles: List[str]
    stored_ik14: List[Optional[str]]
    merged_mz: List[List[float]]
    singles: List[List[SingleSpectrum]]

    def __len__(self):
        return len(self.smiles)


def _featurize_smiles(smiles: str):
    graph = smiles_to_graph(smiles)
    if not is_valid_graph(graph):
        return None
    data, fp = featurize_graph(graph)
    # Return NumPy arrays across processes so PyTorch does not keep one shared-memory
    # mmap/FD alive per tensor (which hits Linux vm.max_map_count on large datasets).
    return (
        data.x.numpy(),
        data.edge_index.numpy(),
        data.edge_attr.numpy(),
        data.xA.numpy(),
        fp.to(torch.uint8).numpy(),
    )


def _arrays_to_feature(arrays) -> tuple:
    x, edge_index, edge_attr, xA, fp = arrays
    data = Data(
        x=torch.from_numpy(x),
        edge_index=torch.from_numpy(edge_index),
        edge_attr=torch.from_numpy(edge_attr),
        xA=torch.from_numpy(xA),
    )
    return data, torch.from_numpy(fp)


def featurize_molecules(smiles: Sequence[str], workers: int = 8, cache_path: Optional[str] = None) -> Dict[str, tuple]:
    """SMILES -> (PyG Data, uint8 fingerprint) for valid molecules; optionally cached to a .pt file."""
    if cache_path and os.path.exists(cache_path):
        cached = torch.load(cache_path, weights_only=False)
        missing = list(dict.fromkeys(s for s in smiles if s not in cached))
        if not missing:
            return cached
    else:
        cached, missing = {}, list(dict.fromkeys(smiles))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s, arrays in tqdm(
            zip(missing, pool.map(_featurize_smiles, missing, chunksize=64)),
            total=len(missing),
            desc="Featurizing",
        ):
            if arrays is not None:
                cached[s] = _arrays_to_feature(arrays)
    if cache_path:
        parent = os.path.dirname(os.path.abspath(cache_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(cached, cache_path)
    return cached


class QuadViewDataset(Dataset):
    """One item per molecule: graph features, fingerprint, merged spectrum and one single spectrum.

    Training (``fixed=False``) draws a random replicate at every access; evaluation uses the
    replicate with the lowest spectrum_id.
    """

    def __init__(self, merged: pd.DataFrame, catalog: Dict[str, List[SingleSpectrum]], features: Dict[str, tuple], fixed: bool):
        df = merged_table(merged)
        df = df[df["smiles"].isin(catalog.keys()) & df["smiles"].isin(features.keys())].reset_index(drop=True)
        self.smiles = list(df["smiles"])
        self.merged_mz = [list(m) for m in df["merged_mz"]]
        self.catalog = catalog
        self.features = features
        self.fixed = fixed

    def __len__(self):
        return len(self.smiles)

    def single(self, i: int) -> SingleSpectrum:
        entries = self.catalog[self.smiles[i]]
        return fixed_single(entries) if self.fixed else entries[random.randint(0, len(entries) - 1)]

    def __getitem__(self, i):
        data, fp = self.features[self.smiles[i]]
        return data, fp, self.merged_mz[i], self.single(i)


def collate_quad(batch):
    data, fps, merged, singles = zip(*batch)
    return (
        Batch.from_data_list(list(data)),
        torch.stack(fps).float(),
        list(merged),
        [s["mz"] for s in singles],
        [s["intensity"] for s in singles],
        [s["is_neutral_loss"] for s in singles],
    )


def build_query_set(merged: pd.DataFrame, singles: pd.DataFrame) -> QuerySet:
    """Queries = molecules (deduplicated by InChIKey-14) with >=1 single spectrum and a valid connected graph."""
    ik14 = merged["inchikey_mol"].apply(lambda x: str(x).strip()[:14] if pd.notna(x) and str(x).strip() else None)
    first_per_ik14 = merged.assign(ik14=ik14).drop_duplicates(subset=["ik14"])
    stored = dict(zip(first_per_ik14["smiles"], first_per_ik14["ik14"]))

    catalog = single_catalog(singles)
    df = merged_table(merged)
    df = df[df["smiles"].isin(catalog.keys()) & df["smiles"].isin(stored.keys())]
    df = df.sort_values("smiles").reset_index(drop=True)
    df = df[[is_valid_graph(smiles_to_graph(s)) for s in df["smiles"]]].reset_index(drop=True)
    return QuerySet(
        smiles=list(df["smiles"]),
        stored_ik14=[stored[s] for s in df["smiles"]],
        merged_mz=[list(m) for m in df["merged_mz"]],
        singles=[catalog[s] for s in df["smiles"]],
    )
