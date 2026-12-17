#!/usr/bin/env python3
"""Curate the spectral library and split it with the official MassSpecGym folds.

Writes {train,validation,test}_{merged,single}.pickle to --out-dir. The training splits still
need the MCES leakage filter (scripts/mces_filter.py).

Example:
  python scripts/prepare_data.py --spectra data/raw_spectra.feather --out-dir data/
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from quadcoms.preprocessing import (
    clean_all_peaks,
    filter_spectra,
    massspecgym_folds,
    merged_spectra,
    single_spectra,
    split_by_massspecgym,
)

COLUMNS = ["smiles", "inchikey", "formula", "exactmass", "precursorMz", "frags", "intensity", "originalSpectrumDb",
           "instrument_type", "instrument", "spectrum_id", "collisionEnergy"]


def load_massspecgym(path=None) -> pd.DataFrame:
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id="roman-bushuiev/MassSpecGym", filename="data/MassSpecGym.tsv", repo_type="dataset")
    return pd.read_csv(path, sep="\t", usecols=["inchikey", "fold"])


def _process(chunk):
    return clean_all_peaks(filter_spectra(chunk))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spectra", required=True, help="Feather/pickle table with one row per MS/MS spectrum.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--massspecgym-tsv", help="MassSpecGym.tsv (downloaded from Hugging Face if omitted).")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()
    raw = pd.read_feather(args.spectra, columns=COLUMNS) if args.spectra.endswith(".feather") else pd.read_pickle(args.spectra)[COLUMNS]
    print(f"{len(raw):,} spectra, {raw['inchikey'].nunique():,} molecules")
    # Filters are row-wise, so chunks can be processed in parallel without changing the result.
    chunks = np.array_split(raw, max(1, args.workers * 4))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        spectra = pd.concat(list(pool.map(_process, chunks)), ignore_index=True)
    print(f"after filters: {len(spectra):,} spectra, {spectra['inchikey_mol'].nunique():,} molecules ({time.time()-t0:.0f}s)")

    folds = massspecgym_folds(load_massspecgym(args.massspecgym_tsv))
    tables = {"merged": merged_spectra(spectra), "single": single_spectra(spectra)}
    for kind, table in tables.items():
        for split, df in split_by_massspecgym(table, folds).items():
            path = os.path.join(args.out_dir, f"{split}_{kind}.pickle")
            df.to_pickle(path)
            print(f"{path}: {len(df):,} rows, {df['inchikey_mol'].str[:14].nunique():,} molecules (InChIKey-14)")


if __name__ == "__main__":
    main()
