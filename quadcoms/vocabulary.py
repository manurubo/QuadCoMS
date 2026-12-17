"""m/z peak vocabulary: 0.01 Da bins kept if their occupancy on the training corpus exceeds a threshold.

Occupancy of a bin = (# spectra with a peak in the bin) / (# spectra whose precursor exact mass is
>= the bin m/z). Merged vocabulary: one consensus spectrum per molecule (>= 2.5 %).
Single vocabulary: every single spectrum (>= 1.0 %).
"""

from __future__ import annotations

import json
import pickle
from collections import Counter
from typing import Iterable, Sequence

import numpy as np

MIN_MZ, MAX_MZ, BIN_SIZE = 0.0, 1000.0, 0.01


def peak_bins(mz: Iterable[float], min_mz=MIN_MZ, max_mz=MAX_MZ, bin_size=BIN_SIZE):
    num_bins = int((max_mz - min_mz) / bin_size)
    out = []
    for m in mz:
        if min_mz <= m <= max_mz:
            b = int((m - min_mz) / bin_size)
            if b < num_bins:
                out.append(b)
    return out


def build_vocabulary(
    mz_lists: Sequence[Sequence[float]],
    exact_masses: Sequence[float],
    min_percentage: float,
    min_mz: float = MIN_MZ,
    max_mz: float = MAX_MZ,
    bin_size: float = BIN_SIZE,
) -> dict:
    """Select bins whose occupancy (in %) is >= ``min_percentage``; token ids follow increasing m/z."""
    num_bins = int((max_mz - min_mz) / bin_size)
    bin_mz = np.arange(min_mz, max_mz, bin_size)
    masses = np.asarray(exact_masses, dtype=float)
    masses = np.sort(masses[~np.isnan(masses)])
    max_possible = len(masses) - np.searchsorted(masses, bin_mz, side="left")  # spectra with mass >= bin m/z

    counts: Counter = Counter()
    total_peaks, bins_per_spectrum = 0, []
    for mz in mz_lists:
        if not isinstance(mz, (list, np.ndarray)) or len(mz) == 0:
            continue
        bins = peak_bins(mz, min_mz, max_mz, bin_size)
        unique = set(bins)
        counts.update(unique)
        bins_per_spectrum.append(len(unique))
        total_peaks += len(bins)

    frequent = sorted(
        b for b, c in counts.items() if max_possible[b] > 0 and c / max_possible[b] * 100.0 >= min_percentage
    )
    frequent_occurrences = sum(counts[b] for b in frequent)
    selected_mz = [min_mz + b * bin_size for b in frequent]
    return {
        "min_percentage": min_percentage,
        "bin_to_vocab": {b: i for i, b in enumerate(frequent)},
        "num_frequent_bins": len(frequent),
        "num_total_bins": len(counts),
        "coverage": frequent_occurrences / total_peaks if total_peaks else 0.0,
        "total_peak_occurrences": total_peaks,
        "frequent_bin_occurrences": frequent_occurrences,
        "num_training_spectra": len(bins_per_spectrum),
        "avg_bins_per_spectrum": float(np.mean(bins_per_spectrum)) if bins_per_spectrum else 0.0,
        "min_mz": min_mz,
        "max_mz": max_mz,
        "bin_size": bin_size,
        "mean_selected_mz": float(np.mean(selected_mz)) if selected_mz else 0.0,
    }


def save_vocabulary(vocab: dict, path: str) -> None:
    out = dict(vocab, bin_to_vocab={str(k): v for k, v in vocab["bin_to_vocab"].items()})
    with open(path, "w") as f:
        json.dump(out, f, indent=1)


def load_vocabulary(path: str) -> dict:
    """Load a vocabulary saved as .json (or a legacy .pkl); ``bin_to_vocab`` keys are bin indices."""
    if path.endswith(".json"):
        with open(path) as f:
            vocab = json.load(f)
        vocab["bin_to_vocab"] = {int(k): int(v) for k, v in vocab["bin_to_vocab"].items()}
        return vocab
    with open(path, "rb") as f:
        return pickle.load(f)
