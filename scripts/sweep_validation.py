#!/usr/bin/env python3
"""Sequential validation hyperparameter sweep for QuadCoMS (paper, Fig. 3a-f).

Reproduces the three-stage sequential tuning protocol on the validation split:
  1. Single-spectrum pool size N in {1, 2, 4, 8, 16} at beta=0.0, alpha=1.0 (Fig. 3a,d).
  2. Query fusion weight beta in [0, 1] at alpha=1.0 for N=1 and N=16 (Fig. 3b,e).
  3. Candidate fusion weight alpha in [0, 1] at fixed beta for N=1 and N=16 (Fig. 3c,f).

Requires candidate embeddings from scripts/embed_candidates.py on the validation split.

Example:
  python scripts/sweep_validation.py --merged data/validation_merged.pickle \
      --single data/validation_single.pickle \
      --candidates-json data/mass_spec_gym/val_candidates.json \
      --candidate-embeddings outputs/val_candidates.npz \
      --out outputs/val_sweep.json
"""

import argparse
import csv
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
    MassSpecGymCandidates,
    ReferenceIndex,
    candidate_rows_per_query,
    fuse_query,
    inchikey14,
    recall_at_k,
)
from quadcoms.vocabulary import load_vocabulary

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model")

DEFAULT_POOL_SIZES = [1, 2, 4, 8, 16]
DEFAULT_BETAS = [0.0, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.80, 1.0]
DEFAULT_ALPHAS = [0.0, 0.20, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 1.0]
POOL_KS = (1, 2, 4, 5, 8, 16, 20)
SWEEP_KS = (1, 5, 20)


def run_sweep(
    merged: np.ndarray,
    singles: dict,
    ref_graph: np.ndarray,
    ref_fps: np.ndarray,
    query_ik14: list,
    candidate_rows: list,
    ref_ik14: list,
    pool_sizes=DEFAULT_POOL_SIZES,
    pool_n: int = 16,
    betas=DEFAULT_BETAS,
    alphas=DEFAULT_ALPHAS,
    beta_single: float = 0.45,
    beta_pool: float = 0.20,
) -> list:
    """Execute the three-stage sequential sweep and return a list of result records."""
    records = []

    def eval_point(stage: str, n: int, beta: float, alpha: float, ks):
        q = fuse_query(merged, singles[n], beta)
        rec = recall_at_k(q, ref_graph, ref_fps, query_ik14, candidate_rows, ref_ik14, alpha, ks=ks)
        row = {"stage": stage, "N": int(n), "beta": float(beta), "alpha": float(alpha)}
        for k, v in rec.items():
            row[f"R@{k}"] = float(v)
        records.append(row)
        return row

    # Stage 1: pool size N (beta=0, alpha=1)
    for n in pool_sizes:
        eval_point("pool_size", n, 0.0, 1.0, POOL_KS)

    # Stage 2: beta sweep at alpha=1.0 (for N=1 and N=pool_n)
    for n, stage in ((1, "beta_single"), (pool_n, "beta_pool")):
        if n in singles:
            for beta in betas:
                eval_point(stage, n, beta, 1.0, SWEEP_KS)

    # Stage 3: alpha sweep at fixed beta (for N=1 and N=pool_n)
    for n, beta, stage in ((1, beta_single, "alpha_single"), (pool_n, beta_pool, "alpha_pool")):
        if n in singles:
            for alpha in alphas:
                eval_point(stage, n, beta, alpha, SWEEP_KS)

    return records


def print_stage(records: list, stage: str, ks) -> None:
    rows = [r for r in records if r["stage"] == stage]
    if not rows:
        return
    header = f"  {'N':>3s} {'beta':>5s} {'alpha':>5s}  " + " ".join(f"{f'R@{k}':>6s}" for k in ks)
    print(f"\n[{stage}]")
    print(header)
    for r in rows:
        vals = " ".join(f"{100.0 * r[f'R@{k}']:6.2f}" for k in ks)
        print(f"  {r['N']:3d} {r['beta']:5.2f} {r['alpha']:5.2f}  {vals}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--merged", required=True, help="Validation split pickle with merged spectra.")
    p.add_argument("--single", required=True, help="Validation split pickle with single spectra.")
    p.add_argument("--candidates-json", required=True, help="MassSpecGym val_candidates.json.")
    p.add_argument("--candidate-embeddings", required=True, help=".npz from scripts/embed_candidates.py.")
    p.add_argument("--checkpoint", default=os.path.join(MODEL_DIR, "quadcoms_epoch150.pt"))
    p.add_argument("--vocab-merged", default=os.path.join(MODEL_DIR, "vocabulary_merged_pct2.5.json"))
    p.add_argument("--vocab-single", default=os.path.join(MODEL_DIR, "vocabulary_single_pct1.0.json"))
    p.add_argument("--pool-sizes", nargs="+", type=int, default=DEFAULT_POOL_SIZES)
    p.add_argument("--pool-n", type=int, default=16, help="Pool size used for the pooled beta/alpha sweeps.")
    p.add_argument("--betas", nargs="+", type=float, default=DEFAULT_BETAS)
    p.add_argument("--alphas", nargs="+", type=float, default=DEFAULT_ALPHAS)
    p.add_argument("--beta-single", type=float, default=0.45, help="Fixed beta for the N=1 alpha sweep.")
    p.add_argument("--beta-pool", type=float, default=0.20, help="Fixed beta for the pooled alpha sweep.")
    p.add_argument("--max-candidates", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", help="Optional JSON path for all sweep results.")
    p.add_argument("--csv-out", help="Optional CSV path for all sweep results.")
    args = p.parse_args()

    all_pools = sorted(set(args.pool_sizes) | {1, args.pool_n})
    queries = build_query_set(load_pickle(args.merged), load_pickle(args.single))
    print(f"{len(queries)} queries")

    model = QuadCoMS.from_checkpoint(
        args.checkpoint, load_vocabulary(args.vocab_merged), load_vocabulary(args.vocab_single), map_location=args.device
    ).to(args.device)
    merged, singles = embed_queries(model, queries, pool_sizes=all_pools, seed=args.seed)

    ref = np.load(args.candidate_embeddings, allow_pickle=True)
    ref_index = ReferenceIndex(list(ref["smiles"]))
    candidates = MassSpecGymCandidates(pd.read_json(args.candidates_json, typ="series").to_dict())
    keys = [candidates.resolve(s, k) for s, k in zip(queries.smiles, queries.stored_ik14)]
    rows = candidate_rows_per_query(keys, candidates, ref_index, args.max_candidates)
    print(f"{sum(k is None for k in keys)} queries without candidates (counted as misses)")

    records = run_sweep(
        merged,
        singles,
        ref["graph"],
        ref["fps"],
        [inchikey14(s) for s in queries.smiles],
        rows,
        ref_index.ik14,
        pool_sizes=args.pool_sizes,
        pool_n=args.pool_n,
        betas=args.betas,
        alphas=args.alphas,
        beta_single=args.beta_single,
        beta_pool=args.beta_pool,
    )

    print_stage(records, "pool_size", (1, 2, 4, 8, 16))
    print_stage(records, "beta_single", SWEEP_KS)
    print_stage(records, "beta_pool", SWEEP_KS)
    print_stage(records, "alpha_single", SWEEP_KS)
    print_stage(records, "alpha_pool", SWEEP_KS)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"num_queries": len(queries), "records": records}, f, indent=2)
    if args.csv_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv_out)), exist_ok=True)
        cols = ["stage", "N", "beta", "alpha"] + [f"R@{k}" for k in POOL_KS]
        with open(args.csv_out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
