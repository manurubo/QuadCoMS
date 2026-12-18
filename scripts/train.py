#!/usr/bin/env python3
"""Train QuadCoMS with the six-term InfoNCE objective (paper, Methods: Training protocol).

Checkpoints are written whenever the validation loss or the 20-epoch trailing validation
Recall@1 (100 random validation molecules per epoch, formula-matched candidates) improves,
plus every 5 epochs. The paper reports the checkpoint saved at epoch index 150.

Example:
  python scripts/train.py --train-merged data/train_merged.pickle --train-single data/train_single.pickle \
      --val-merged data/val_merged.pickle --val-single data/val_single.pickle \
      --val-candidates-json data/mass_spec_gym/val_candidates.json --out-dir runs/quadcoms
"""

import argparse
import json
import logging
import multiprocessing
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch_geometric.data import Batch, Data

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from quadcoms.data import (
    QuadViewDataset,
    collate_quad,
    featurize_molecules,
    load_pickle,
    merged_table,
    single_catalog,
)
from quadcoms.featurization import featurize_smiles_graph_arrays
from quadcoms.models import QuadCoMS
from quadcoms.retrieval import MassSpecGymCandidates, inchikey14
from quadcoms.vocabulary import build_vocabulary, load_vocabulary, save_vocabulary


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-merged", required=True)
    p.add_argument("--train-single", required=True)
    p.add_argument("--val-merged", required=True)
    p.add_argument("--val-single", required=True)
    p.add_argument("--val-candidates-json", required=True, help="Formula-matched candidates for recall monitoring.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--vocab-merged", help="Existing vocabulary (.json); built from the training data if omitted.")
    p.add_argument("--vocab-single", help="Existing vocabulary (.json); built from the training data if omitted.")
    p.add_argument("--vocab-pct-merged", type=float, default=2.5)
    p.add_argument("--vocab-pct-single", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--scheduler-factor", type=float, default=0.8)
    p.add_argument("--scheduler-patience", type=int, default=5)
    p.add_argument("--early-stopping-patience", type=int, default=50)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--embed-dim", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--temperature-min", type=float, default=0.01)
    p.add_argument("--temperature-max", type=float, default=1.0)
    p.add_argument("--monitor-molecules", type=int, default=100)
    p.add_argument("--monitor-window", type=int, default=20)
    p.add_argument("--max-candidates", type=int, default=256)
    p.add_argument("--checkpoint-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0, help="Seed for the order of training molecules.")
    p.add_argument("--workers", type=int, default=8, help="CPU processes for featurization and data loading.")
    p.add_argument("--feature-cache-dir", help="Directory to cache molecule features between runs.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def split_dataset(merged_path, single_path, workers, cache, fixed, shuffle_seed=None):
    merged = load_pickle(merged_path)
    if shuffle_seed is not None:
        merged = merged.sample(frac=1, random_state=shuffle_seed).reset_index(drop=True)
    catalog = single_catalog(load_pickle(single_path))
    smiles = [s for s in merged_table(merged)["smiles"] if s in catalog]
    features = featurize_molecules(smiles, workers=workers, cache_path=cache)
    return merged, QuadViewDataset(merged, catalog, features, fixed=fixed)


def batch_forward(model, batch, device):
    graphs, fps, merged, smz, sint, stype = batch
    non_blocking = str(device).startswith("cuda")
    return model(
        graphs.to(device, non_blocking=non_blocking),
        fps.to(device, non_blocking=non_blocking),
        merged, smz, sint, stype,
    )


@torch.no_grad()
def validation_loss(model, loader, device):
    model.eval()
    losses = [model.contrastive_loss(*batch_forward(model, b, device)).item() for b in loader]
    return float(np.mean(losses)) if losses else float("inf")


class RecallMonitor:
    """Recall@K of single-spectrum queries against graph embeddings of formula-matched candidates.

    Used only to select checkpoints; the correct molecule is always included among the candidates.
    Missing candidate InChIKey-14 values and graph features are computed in parallel across CPU
    workers (using a CUDA-safe ``spawn`` pool) and cached in memory across epochs.
    """

    def __init__(self, dataset, candidates, n_molecules, max_candidates, workers: int = 1):
        self.dataset, self.candidates = dataset, candidates
        self.n, self.max_candidates = n_molecules, max_candidates
        self.workers = max(1, int(workers))
        self._pool = None
        self._ik14 = {}
        self._resolved_pool = {}
        self._graphs = {s: f[0] for s, f in getattr(dataset, "features", {}).items()}

    def _get_pool(self):
        if self.workers > 1 and self._pool is None:
            self._pool = ProcessPoolExecutor(
                max_workers=self.workers, mp_context=multiprocessing.get_context("spawn")
            )
        return self._pool

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def _ensure_ik14(self, smiles_iter):
        missing = list(dict.fromkeys(s for s in smiles_iter if s not in self._ik14))
        if not missing:
            return
        pool = self._get_pool()
        if pool is not None and len(missing) >= 64:
            vals = pool.map(inchikey14, missing, chunksize=256)
        else:
            vals = map(inchikey14, missing)
        for s, ik in zip(missing, vals):
            self._ik14[s] = ik

    def _ensure_graphs(self, smiles_iter):
        missing = list(dict.fromkeys(s for s in smiles_iter if s not in self._graphs))
        if not missing:
            return
        pool = self._get_pool()
        if pool is not None and len(missing) >= 32:
            vals = pool.map(featurize_smiles_graph_arrays, missing, chunksize=64)
        else:
            vals = map(featurize_smiles_graph_arrays, missing)
        for s, arrays in zip(missing, vals):
            if arrays is None:
                self._graphs[s] = None
            else:
                x, edge_index, edge_attr, xA = arrays
                self._graphs[s] = Data(
                    x=torch.from_numpy(x),
                    edge_index=torch.from_numpy(edge_index),
                    edge_attr=torch.from_numpy(edge_attr),
                    xA=torch.from_numpy(xA),
                )

    def _pool_for(self, smiles):
        if smiles not in self._resolved_pool:
            self._resolved_pool[smiles] = self.candidates.get(self.candidates.resolve(smiles))
        return self._resolved_pool[smiles]

    @torch.no_grad()
    def __call__(self, model, device, ks=(1, 5)):
        model.eval()
        sampled = random.sample(range(len(self.dataset)), min(self.n, len(self.dataset)))
        queries = []
        smiles_for_ik = []
        for i in sampled:
            smiles = self.dataset.smiles[i]
            pool = self._pool_for(smiles)
            if not pool:
                continue
            queries.append((i, smiles, pool))
            smiles_for_ik.append(smiles)
            smiles_for_ik.extend(pool)
        self._ensure_ik14(smiles_for_ik)

        prepared = []
        smiles_for_graphs = []
        for i, smiles, pool in queries:
            target = self._ik14[smiles]
            if target is None:
                continue
            correct = [s for s in pool if self._ik14[s] == target]
            others = [s for s in pool if self._ik14[s] != target]
            if not correct:
                continue
            chosen = random.sample(others, min(self.max_candidates - 1, len(others))) + [correct[0]]
            prepared.append((i, target, chosen))
            smiles_for_graphs.extend(chosen)
        self._ensure_graphs(smiles_for_graphs)

        hits, evaluated = {k: 0 for k in ks}, 0
        for i, target, chosen in prepared:
            feats = [(s, self._graphs[s]) for s in chosen if self._graphs[s] is not None]
            if not any(self._ik14[s] == target for s, _ in feats):
                continue
            graphs = Batch.from_data_list([g for _, g in feats]).to(device)
            cand = model.encode_molecule(graphs)
            spec = self.dataset.single(i)
            q = model.encode_single([spec["mz"]], [spec["intensity"]], [spec["is_neutral_loss"]])
            order = torch.argsort((cand @ q.T).squeeze(1), descending=True).cpu().tolist()
            correct_idx = [j for j, (s, _) in enumerate(feats) if self._ik14[s] == target][0]
            for k in ks:
                hits[k] += correct_idx in order[:k]
            evaluated += 1
        return {k: hits[k] / evaluated if evaluated else 0.0 for k in ks}


def save_checkpoint(model, optimizer, epoch, loss, out_dir):
    path = os.path.join(out_dir, f"quadcoms_epoch{epoch}.pt")
    torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "loss": loss}, path)
    return path


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s",
                        handlers=[logging.FileHandler(os.path.join(args.out_dir, "training.log")), logging.StreamHandler()])
    device = args.device
    cache = lambda name: os.path.join(args.feature_cache_dir, f"{name}_features.pt") if args.feature_cache_dir else None

    # Vocabularies are built on the (leakage-filtered) training corpus only.
    if args.vocab_merged and args.vocab_single:
        vocab_merged, vocab_single = load_vocabulary(args.vocab_merged), load_vocabulary(args.vocab_single)
    else:
        merged_raw = load_pickle(args.train_merged).drop_duplicates(subset=["smiles"])
        vocab_merged = build_vocabulary(list(merged_raw["combined_mz"]), merged_raw["exactmass"].values, args.vocab_pct_merged)
        single_raw = load_pickle(args.train_single)
        vocab_single = build_vocabulary(list(single_raw["mz"]), single_raw["exactmass"].values, args.vocab_pct_single)
        del merged_raw, single_raw
    save_vocabulary(vocab_merged, os.path.join(args.out_dir, f"vocabulary_merged_pct{args.vocab_pct_merged}.json"))
    save_vocabulary(vocab_single, os.path.join(args.out_dir, f"vocabulary_single_pct{args.vocab_pct_single}.json"))
    logging.info("Vocabulary: merged %d bins, single %d bins", vocab_merged["num_frequent_bins"], vocab_single["num_frequent_bins"])

    _, train_set = split_dataset(args.train_merged, args.train_single, args.workers, cache("train"), fixed=False, shuffle_seed=args.seed)
    _, val_set = split_dataset(args.val_merged, args.val_single, args.workers, cache("val"), fixed=True, shuffle_seed=args.seed)
    logging.info("Train: %d molecules | validation: %d molecules", len(train_set), len(val_set))
    use_cuda = torch.cuda.is_available() and str(device).startswith("cuda")
    loader_kw = dict(
        batch_size=args.batch_size,
        collate_fn=collate_quad,
        num_workers=min(args.workers, 8),
        pin_memory=use_cuda,
    )
    train_dl = DataLoader(train_set, shuffle=True, persistent_workers=loader_kw["num_workers"] > 0, **loader_kw)
    val_dl = DataLoader(val_set, shuffle=False, **loader_kw)
    monitor = RecallMonitor(
        val_set, MassSpecGymCandidates(pd.read_json(args.val_candidates_json, typ="series").to_dict()),
        args.monitor_molecules, args.max_candidates, workers=args.workers,
    )

    model = QuadCoMS(vocab_merged, vocab_single, embed_dim=args.embed_dim, temperature=args.temperature,
                     dropout=args.dropout).to(device)
    logging.info("Parameters: %s", f"{sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=args.scheduler_factor, patience=args.scheduler_patience)
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    best_loss, best_recall_avg, no_improve = float("inf"), 0.0, 0
    history = {"train_loss": [], "val_loss": [], "val_recall1": [], "val_recall5": [], "val_recall1_avg": []}
    try:
        for epoch in range(args.epochs):
            t0 = time.time()
            if epoch < args.warmup_epochs:
                for g in optimizer.param_groups:
                    g["lr"] = args.lr * (epoch + 1) / args.warmup_epochs

            model.train()
            losses = []
            for i, batch in enumerate(train_dl):
                optimizer.zero_grad()
                with torch.no_grad():
                    model.temperature.clamp_(args.temperature_min, args.temperature_max)
                loss = model.contrastive_loss(*batch_forward(model, batch, device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                optimizer.step()
                losses.append(loss.item())
                if i % 50 == 0:
                    logging.info("Epoch %d batch %d/%d loss %.4f temp %.4f", epoch, i, len(train_dl), loss.item(), model.temperature.item())

            val_loss = validation_loss(model, val_dl, device)
            recall = monitor(model, device)
            history["train_loss"].append(float(np.mean(losses)))
            history["val_loss"].append(val_loss)
            history["val_recall1"].append(recall[1])
            history["val_recall5"].append(recall[5])
            recall_avg = float(np.mean(history["val_recall1"][-args.monitor_window:]))
            history["val_recall1_avg"].append(recall_avg)
            if epoch >= args.warmup_epochs:
                scheduler.step(val_loss)

            # Keep a checkpoint when either the validation loss or the trailing recall improves.
            if val_loss < best_loss or recall_avg > best_recall_avg:
                best_loss, best_recall_avg, no_improve = val_loss, recall_avg, 0
                save_checkpoint(model, optimizer, epoch, val_loss, args.out_dir)
            else:
                no_improve += 1
            if (epoch + 1) % args.checkpoint_every == 0:
                save_checkpoint(model, optimizer, epoch, val_loss, args.out_dir)
            logging.info(
                "Epoch %d done in %.0fs | train %.4f | val %.4f | R@1 %.3f (avg%d %.3f) R@5 %.3f | lr %.2e",
                epoch, time.time() - t0, history["train_loss"][-1], val_loss, recall[1], args.monitor_window,
                recall_avg, recall[5], optimizer.param_groups[0]["lr"],
            )
            with open(os.path.join(args.out_dir, "history.json"), "w") as f:
                json.dump(history, f)
            if no_improve >= args.early_stopping_patience:
                logging.info("Early stopping after %d epochs without improvement", no_improve)
                break
    finally:
        monitor.close()


if __name__ == "__main__":
    main()
