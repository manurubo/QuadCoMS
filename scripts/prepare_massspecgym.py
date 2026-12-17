#!/usr/bin/env python3
"""Build QuadCoMS train/validation/test pickles directly from the public MassSpecGym.tsv dataset.

Allows users without access to the licensed multi-library corpus (Gine et al.) to run the full
QuadCoMS pipeline (training, evaluation, validation sweeps, and Procrustes alignment) using public
MassSpecGym [M+H]+ spectra alone.

Writes {train,validation,test}_{merged,single}.pickle to --out-dir. Because the official
MassSpecGym folds already enforce MCES >= 10 separation, scripts/mces_filter.py is not required
unless additional training spectra are added.

Example:
  python scripts/prepare_massspecgym.py --massspecgym-tsv data/mass_spec_gym/MassSpecGym.tsv \
      --out-dir data/mass_spec_gym_splits
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from quadcoms.preprocessing import merged_spectra, prepare_massspecgym_chunk, single_spectra

FOLD_MAP = {"train": "train", "val": "validation", "test": "test"}
COLUMNS = [
    "identifier",
    "mzs",
    "intensities",
    "smiles",
    "inchikey",
    "formula",
    "parent_mass",
    "precursor_mz",
    "instrument_type",
    "collision_energy",
    "fold",
]


def load_massspecgym_tsv(path=None) -> pd.DataFrame:
    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id="roman-bushuiev/MassSpecGym", filename="data/MassSpecGym.tsv", repo_type="dataset")
    return pd.read_csv(path, sep="\t", usecols=COLUMNS)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--massspecgym-tsv", help="Path to MassSpecGym.tsv (downloaded from Hugging Face if omitted).")
    p.add_argument("--out-dir", required=True, help="Output directory for {train,validation,test}_{merged,single}.pickle.")
    p.add_argument("--folds", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()
    raw = load_massspecgym_tsv(args.massspecgym_tsv)
    raw = raw[raw["fold"].isin(args.folds)].reset_index(drop=True)
    print(f"Loaded {len(raw):,} MassSpecGym rows across folds {args.folds}")

    chunks = [c for c in np.array_split(raw, max(1, args.workers * 4)) if len(c) > 0]
    if args.workers > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            parts = list(pool.map(prepare_massspecgym_chunk, chunks))
    else:
        parts = [prepare_massspecgym_chunk(c) for c in chunks]
    cleaned = pd.concat(parts, ignore_index=True)
    print(f"After [M+H]+ / QC / peak cleaning: {len(cleaned):,} spectra, {cleaned['inchikey_mol'].nunique():,} molecules ({time.time()-t0:.0f}s)")

    for fold in args.folds:
        split_name = FOLD_MAP[fold]
        sub = cleaned[cleaned["fold"] == fold].reset_index(drop=True)
        for kind, df in (("merged", merged_spectra(sub)), ("single", single_spectra(sub))):
            out_path = os.path.join(args.out_dir, f"{split_name}_{kind}.pickle")
            df.to_pickle(out_path)
            print(f"  {split_name}_{kind}.pickle: {len(df):,} rows")


if __name__ == "__main__":
    main()
