#!/usr/bin/env python3
"""Characterize the modality gap and align QuadCoMS embeddings with paired Procrustes (Fig. 4).

Embeds all four views (graph, fingerprint, merged spectrum, pooled single spectra) for a split,
fits per-view mean-centering and orthogonal Procrustes rotations into the graph frame in 512-D,
reports pairwise modality-gap metrics before and after alignment, and saves the aligned views
together with the aligned fused molecular and spectral embeddings.

By default, alignment is fitted on the target split (as in Fig. 4 on validation). Pass
--fit-merged and --fit-single to fit the alignment on another split (e.g. training) and apply
it out-of-sample.

Example:
  python scripts/align_embeddings.py --merged data/validation_merged.pickle \
      --single data/validation_single.pickle --out outputs/val_aligned.npz \
      --metrics-out outputs/val_modality_gap.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from quadcoms.alignment import (
    VIEW_NAMES,
    fit_procrustes_alignment,
    fuse_aligned_views,
    modality_gap_metrics,
)
from quadcoms.data import build_query_set, load_pickle
from quadcoms.embedding import embed_molecules, embed_queries
from quadcoms.models import QuadCoMS
from quadcoms.vocabulary import load_vocabulary

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model")


def embed_four_views(model, merged_path, single_path, pool_size, seed, batch_size, workers, device):
    queries = build_query_set(load_pickle(merged_path), load_pickle(single_path))
    merged_emb, singles = embed_queries(model, queries, pool_sizes=[pool_size], seed=seed, batch_size=batch_size)
    kept, graph_emb, fps_emb = embed_molecules(
        model, queries.smiles, batch_size=batch_size, workers=workers, require_connected=True, device=device
    )
    index = {s: i for i, s in enumerate(queries.smiles)}
    keep_idx = [index[s] for s in kept]
    views = {
        "graph": graph_emb,
        "fps": fps_emb,
        "merged": merged_emb[keep_idx],
        "single": singles[pool_size][keep_idx],
    }
    return kept, views


def print_metrics(label: str, metrics: dict) -> None:
    print(f"\n{label}")
    print(f"  {'Pair':18s} {'Centroid dist':>14s} {'Paired cos':>12s} {'Paired L2':>11s}")
    for pair, m in metrics.items():
        print(f"  {pair:18s} {m['centroid_distance']:14.4f} {m['paired_cosine']:12.4f} {m['paired_l2']:11.4f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--merged", required=True, help="Split pickle with merged spectra.")
    p.add_argument("--single", required=True, help="Split pickle with single spectra.")
    p.add_argument("--fit-merged", help="Optional split pickle used to fit centering + Procrustes (e.g. train).")
    p.add_argument("--fit-single", help="Optional single-spectra pickle matching --fit-merged.")
    p.add_argument("--checkpoint", default=os.path.join(MODEL_DIR, "quadcoms_epoch150.pt"))
    p.add_argument("--vocab-merged", default=os.path.join(MODEL_DIR, "vocabulary_merged_pct2.5.json"))
    p.add_argument("--vocab-single", default=os.path.join(MODEL_DIR, "vocabulary_single_pct1.0.json"))
    p.add_argument("--reference", default="graph", choices=VIEW_NAMES, help="Reference view frame.")
    p.add_argument("--pool-size", type=int, default=16, help="Number of single spectra pooled per molecule.")
    p.add_argument("--alpha", type=float, default=0.60, help="Graph weight in aligned molecular fusion.")
    p.add_argument("--beta", type=float, default=0.20, help="Merged weight in aligned spectral fusion.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", help="Output .npz with raw, aligned, and fused embeddings.")
    p.add_argument("--save-transform", help="Optional .npz path to save fitted means and Procrustes rotations.")
    p.add_argument("--metrics-out", help="Optional JSON path for raw vs aligned modality-gap metrics.")
    args = p.parse_args()

    if bool(args.fit_merged) != bool(args.fit_single):
        p.error("--fit-merged and --fit-single must be provided together.")

    model = QuadCoMS.from_checkpoint(
        args.checkpoint, load_vocabulary(args.vocab_merged), load_vocabulary(args.vocab_single), map_location=args.device
    ).to(args.device)

    smiles, views = embed_four_views(
        model, args.merged, args.single, args.pool_size, args.seed, args.batch_size, args.workers, args.device
    )
    print(f"Embedded {len(smiles)} compounds across 4 views (pool_size={args.pool_size})")

    if args.fit_merged:
        fit_smiles, fit_views = embed_four_views(
            model, args.fit_merged, args.fit_single, args.pool_size, args.seed, args.batch_size, args.workers, args.device
        )
        print(f"Fitting Procrustes alignment on {len(fit_smiles)} compounds -> reference={args.reference}")
        alignment = fit_procrustes_alignment(fit_views, reference=args.reference)
    else:
        alignment = fit_procrustes_alignment(views, reference=args.reference)

    aligned = alignment.transform(views)
    mol_fused, spec_fused = fuse_aligned_views(aligned, alpha=args.alpha, beta=args.beta)

    raw_metrics = modality_gap_metrics(views, VIEW_NAMES)
    aligned_metrics = modality_gap_metrics(aligned, VIEW_NAMES)
    fused_metrics = modality_gap_metrics({"mol_fused": mol_fused, "spec_fused": spec_fused})

    print_metrics("Raw 512-D embeddings:", raw_metrics)
    print_metrics(f"After view-centering + Procrustes (-> {args.reference}):", aligned_metrics)
    print_metrics(f"Aligned fused views (alpha={args.alpha}, beta={args.beta}):", fused_metrics)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        np.savez(
            args.out,
            smiles=np.array(smiles, dtype=object),
            **{f"raw_{v}": views[v].astype(np.float32) for v in VIEW_NAMES},
            **{f"aligned_{v}": aligned[v].astype(np.float32) for v in VIEW_NAMES},
            mol_fused=mol_fused.astype(np.float32),
            spec_fused=spec_fused.astype(np.float32),
        )
    if args.save_transform:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_transform)), exist_ok=True)
        alignment.save(args.save_transform)
    if args.metrics_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.metrics_out)), exist_ok=True)
        with open(args.metrics_out, "w") as f:
            json.dump(
                {
                    "num_compounds": len(smiles),
                    "reference": args.reference,
                    "pool_size": args.pool_size,
                    "alpha": args.alpha,
                    "beta": args.beta,
                    "raw": raw_metrics,
                    "aligned": aligned_metrics,
                    "fused": fused_metrics,
                },
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()
