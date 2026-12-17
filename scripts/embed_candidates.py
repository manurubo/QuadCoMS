#!/usr/bin/env python3
"""Embed the MassSpecGym formula-matched candidates of every query in a split (graph + fingerprint views).

Example:
  python scripts/embed_candidates.py --merged data/test_merged.pickle \
      --candidates-json data/mass_spec_gym/test_candidates.json --out outputs/test_candidates.npz
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from quadcoms.data import load_pickle
from quadcoms.embedding import embed_molecules
from quadcoms.models import QuadCoMS
from quadcoms.retrieval import MassSpecGymCandidates
from quadcoms.vocabulary import load_vocabulary

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--merged", required=True, help="Query split pickle (merged spectra; columns smiles, inchikey_mol).")
    p.add_argument("--candidates-json", required=True, help="MassSpecGym {query SMILES: [candidates]} JSON.")
    p.add_argument("--out", required=True, help="Output .npz with smiles, graph and fps embeddings.")
    p.add_argument("--checkpoint", default=os.path.join(MODEL_DIR, "quadcoms_epoch150.pt"))
    p.add_argument("--vocab-merged", default=os.path.join(MODEL_DIR, "vocabulary_merged_pct2.5.json"))
    p.add_argument("--vocab-single", default=os.path.join(MODEL_DIR, "vocabulary_single_pct1.0.json"))
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=8, help="CPU processes for featurization.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    merged = load_pickle(args.merged)
    ik14 = merged["inchikey_mol"].apply(lambda x: str(x).strip()[:14] if pd.notna(x) and str(x).strip() else None)
    queries = merged.assign(ik14=ik14).drop_duplicates(subset=["ik14"])

    candidates = MassSpecGymCandidates(pd.read_json(args.candidates_json, typ="series").to_dict())
    smiles, seen = [], set()
    n_resolved = 0
    for q, k in zip(queries["smiles"], queries["ik14"]):
        key = candidates.resolve(q, k)
        n_resolved += key is not None
        for c in candidates.get(key):
            if c not in seen and Chem.MolFromSmiles(c) is not None:
                seen.add(c)
                smiles.append(c)
    print(f"{n_resolved}/{len(queries)} queries resolved; {len(smiles)} unique candidate SMILES")

    model = QuadCoMS.from_checkpoint(
        args.checkpoint, load_vocabulary(args.vocab_merged), load_vocabulary(args.vocab_single), map_location=args.device
    ).to(args.device)
    kept, graph, fps = embed_molecules(
        model, smiles, batch_size=args.batch_size, workers=args.workers, require_connected=False, device=args.device
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, smiles=np.array(kept, dtype=object), graph=graph, fps=fps)
    print(f"Saved {len(kept)} candidate embeddings to {args.out}")


if __name__ == "__main__":
    main()
