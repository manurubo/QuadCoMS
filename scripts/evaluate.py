#!/usr/bin/env python3
"""Formula-constrained retrieval on a MassSpecGym split (Table 1 and Supplementary Table 3).

Requires candidate embeddings from scripts/embed_candidates.py.

Example:
  python scripts/evaluate.py --merged data/test_merged.pickle --single data/test_single.pickle \
      --candidates-json data/mass_spec_gym/test_candidates.json \
      --candidate-embeddings outputs/test_candidates.npz --out outputs/test_metrics.json
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from quadcoms.data import build_query_set, load_pickle
from quadcoms.embedding import embed_queries
from quadcoms.models import QuadCoMS
from quadcoms.retrieval import (
    PAPER_TEST_CONFIGURATIONS,
    MassSpecGymCandidates,
    ReferenceIndex,
    candidate_rows_per_query,
    evaluate_configurations,
    inchikey14,
)
from quadcoms.vocabulary import load_vocabulary

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--merged", required=True, help="Split pickle with merged spectra.")
    p.add_argument("--single", required=True, help="Split pickle with single spectra.")
    p.add_argument("--candidates-json", required=True)
    p.add_argument("--candidate-embeddings", required=True, help=".npz from scripts/embed_candidates.py")
    p.add_argument("--checkpoint", default=os.path.join(MODEL_DIR, "quadcoms_epoch150.pt"))
    p.add_argument("--vocab-merged", default=os.path.join(MODEL_DIR, "vocabulary_merged_pct2.5.json"))
    p.add_argument("--vocab-single", default=os.path.join(MODEL_DIR, "vocabulary_single_pct1.0.json"))
    p.add_argument("--config", nargs=3, type=float, metavar=("POOL_N", "BETA", "ALPHA"),
                   help="Evaluate a single configuration instead of the paper's eight.")
    p.add_argument("--max-candidates", type=int, default=256)
    p.add_argument("--seed", type=int, default=42, help="Seed for drawing the pooled single spectra.")
    p.add_argument("--save-query-embeddings", help="Optional .npz path to store the query embeddings.")
    p.add_argument("--out", help="Optional JSON file for the metrics.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    configs = PAPER_TEST_CONFIGURATIONS
    if args.config:
        n, beta, alpha = args.config
        configs = [(f"N={int(n)}, beta={beta}, alpha={alpha}", int(n), beta, alpha)]

    queries = build_query_set(load_pickle(args.merged), load_pickle(args.single))
    print(f"{len(queries)} queries")

    model = QuadCoMS.from_checkpoint(
        args.checkpoint, load_vocabulary(args.vocab_merged), load_vocabulary(args.vocab_single), map_location=args.device
    ).to(args.device)
    merged, singles = embed_queries(model, queries, pool_sizes=sorted({c[1] for c in configs}), seed=args.seed)
    if args.save_query_embeddings:
        np.savez(args.save_query_embeddings, smiles=np.array(queries.smiles, dtype=object), merged=merged,
                 **{f"single_n{n}": v for n, v in singles.items()})

    ref = np.load(args.candidate_embeddings, allow_pickle=True)
    ref_index = ReferenceIndex(list(ref["smiles"]))
    candidates = MassSpecGymCandidates(pd.read_json(args.candidates_json, typ="series").to_dict())
    keys = [candidates.resolve(s, k) for s, k in zip(queries.smiles, queries.stored_ik14)]
    rows = candidate_rows_per_query(keys, candidates, ref_index, args.max_candidates)
    print(f"{sum(k is None for k in keys)} queries without candidates (counted as misses)")

    results = evaluate_configurations(
        merged, singles, ref["graph"], ref["fps"], [inchikey14(s) for s in queries.smiles], rows, ref_index.ik14, configs
    )
    print(f"\n{'Configuration':32s} {'N':>3s} {'beta':>5s} {'alpha':>5s}  {'R@1':>5s} {'R@5':>5s} {'R@20':>5s}")
    for name, n, beta, alpha in configs:
        r = results[name]
        print(f"{name:32s} {n:3d} {beta:5.2f} {alpha:5.2f}  {100*r[1]:5.1f} {100*r[5]:5.1f} {100*r[20]:5.1f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"num_queries": len(queries), "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
