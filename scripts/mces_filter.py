#!/usr/bin/env python3
"""Remove training molecules structurally close to any validation/test molecule (MCES distance < 10).

Following MassSpecGym in the Wild, every training molecule that is not in the official MassSpecGym
training fold is compared with every validation and test molecule using the myopic MCES distance
(threshold 10). Pairs are processed from most to least similar (same formula and high Morgan
Tanimoto first) and a molecule is no longer checked once banned, which keeps the exhaustive
comparison tractable. Banned molecules (by InChIKey-14) are removed from both training tables.

Requires myopic_mces (pip install myopic-mces) and a MILP solver (PuLP/CBC by default).

Example:
  python scripts/mces_filter.py --data-dir data/ --n-jobs 32
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

# (Tanimoto min, Tanimoto max, include same-formula pairs); bands are inclusive.
BANDS = [(0.75, 1.0, True), (0.65, 0.75, False), (0.35, 0.65, False), (0.15, 0.35, False),
         (0.10, 0.15, False), (0.05, 0.10, False), (0.0, 0.05, False)]


def massspecgym_train_ik14(tsv=None) -> set:
    if tsv is None:
        from huggingface_hub import hf_hub_download
        tsv = hf_hub_download(repo_id="roman-bushuiev/MassSpecGym", filename="data/MassSpecGym.tsv", repo_type="dataset")
    msg = pd.read_csv(tsv, sep="\t", usecols=["inchikey", "fold"])
    return set(msg.loc[msg["fold"] == "train", "inchikey"].astype(str).str.strip().str[:14])


def morgan(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def unique_molecules(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates(subset=["inchikey_mol"])[["smiles", "formula", "inchikey_mol"]].copy()
    df["fp"] = [morgan(s) for s in df["smiles"]]
    return df[df["fp"].notna()].reset_index(drop=True)


def mces_below(eval_smiles: str, train_smiles: str, threshold: int) -> tuple:
    from myopic_mces import MCES

    _, dist, _, mode = MCES(eval_smiles, train_smiles, threshold=threshold, i=0, solver="PULP_CBC_CMD",
                            solver_options={"msg": False, "threads": 1}, catch_errors=True, always_stronger_bound=True)
    # Only exact ILP solutions (mode 1) are trusted; other modes return bounds.
    hit = mode == 1 and dist is not None and 0 <= dist < threshold
    return hit, dist


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="Directory with the outputs of prepare_data.py.")
    p.add_argument("--massspecgym-tsv")
    p.add_argument("--threshold", type=int, default=10)
    p.add_argument("--n-jobs", type=int, default=8)
    args = p.parse_args()
    path = lambda name: os.path.join(args.data_dir, name)

    train = pd.read_pickle(path("train_merged.pickle"))
    evals = pd.concat([pd.read_pickle(path("validation_merged.pickle")), pd.read_pickle(path("test_merged.pickle"))])
    msg_train = massspecgym_train_ik14(args.massspecgym_tsv)
    train_ik14 = train["inchikey_mol"].astype(str).str.strip().str[:14]
    new_train = unique_molecules(train[~train_ik14.isin(msg_train)])
    eval_mols = unique_molecules(evals)
    print(f"{len(new_train):,} training molecules outside MassSpecGym train x {len(eval_mols):,} evaluation molecules")

    train_fps = list(new_train["fp"])
    train_formula = new_train["formula"].to_numpy()
    tanimoto = np.stack([np.array(DataStructs.BulkTanimotoSimilarity(fp, train_fps), dtype=np.float32)
                         for fp in eval_mols["fp"]])
    same_formula = eval_mols["formula"].to_numpy()[:, None] == train_formula[None, :]

    banned = np.zeros(len(new_train), dtype=bool)
    done = np.zeros_like(same_formula)  # each pair is evaluated in at most one band
    hits = []
    for lo, hi, with_same_formula in BANDS:
        t0 = time.time()
        in_band = (tanimoto >= lo) & (tanimoto <= hi)
        in_band = (in_band | same_formula) if with_same_formula else (in_band & ~same_formula)
        in_band &= ~done
        done |= in_band
        e_idx, t_idx = np.nonzero(in_band & ~banned[None, :])
        results = Parallel(n_jobs=args.n_jobs, batch_size=256)(
            delayed(mces_below)(eval_mols["smiles"][e], new_train["smiles"][t], args.threshold) for e, t in zip(e_idx, t_idx)
        )
        n_new = 0
        for (hit, dist), e, t in zip(results, e_idx, t_idx):
            if hit:
                hits.append({"eval_smiles": eval_mols["smiles"][e], "train_smiles": new_train["smiles"][t],
                             "tanimoto": float(tanimoto[e, t]), "mces_distance": float(dist)})
                n_new += not banned[t]
                banned[t] = True
        print(f"band [{lo}, {hi}]{' + same formula' if with_same_formula else ''}: {len(e_idx):,} pairs, "
              f"{n_new} newly banned ({time.time()-t0:.0f}s)")

    banned_ik14 = {Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in new_train["smiles"][banned]}
    with open(path("mces_leakage.json"), "w") as f:
        json.dump({"threshold": args.threshold, "banned_ik14": sorted(banned_ik14), "hits": hits}, f, indent=1)
    for kind in ("merged", "single"):
        df = pd.read_pickle(path(f"train_{kind}.pickle"))
        keep = ~df["inchikey_mol"].astype(str).str.strip().str[:14].isin(banned_ik14)
        df[keep].reset_index(drop=True).to_pickle(path(f"train_{kind}_clean.pickle"))
        print(f"train_{kind}: {len(df):,} -> {int(keep.sum()):,} rows")


if __name__ == "__main__":
    sys.exit(main())
