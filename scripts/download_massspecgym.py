#!/usr/bin/env python3
"""Download MassSpecGym (Hugging Face) and write the formula-matched candidate lists per fold.

Writes {val,test}_candidates.json ({query SMILES: [candidate SMILES, ...]}) and MassSpecGym.tsv.

Example:
  python scripts/download_massspecgym.py --out-dir data/mass_spec_gym
"""

import argparse
import json
import os
import shutil

import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "roman-bushuiev/MassSpecGym"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--folds", nargs="+", default=["val", "test"])
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tsv = hf_hub_download(repo_id=REPO, filename="data/MassSpecGym.tsv", repo_type="dataset")
    shutil.copy2(tsv, os.path.join(args.out_dir, "MassSpecGym.tsv"))
    candidates_path = hf_hub_download(
        repo_id=REPO, filename="data/molecules/MassSpecGym_retrieval_candidates_formula.json", repo_type="dataset"
    )
    with open(candidates_path) as f:
        candidates = json.load(f)
    msg = pd.read_csv(tsv, sep="\t", usecols=["smiles", "fold"])
    for fold in args.folds:
        queries = set(msg.loc[msg["fold"] == fold, "smiles"])
        subset = {k: candidates[k] for k in queries if k in candidates}
        out = os.path.join(args.out_dir, f"{fold}_candidates.json")
        with open(out, "w") as f:
            json.dump(subset, f)
        print(f"{out}: {len(subset)} queries")


if __name__ == "__main__":
    main()
