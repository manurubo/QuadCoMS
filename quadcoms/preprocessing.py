"""Spectral-library curation (paper, Methods: Dataset curation and Harmonization with MassSpecGym).

Input: one row per MS/MS spectrum with columns smiles, inchikey, exactmass, precursorMz, frags,
intensity, originalSpectrumDb, instrument_type, instrument, formula, spectrum_id, collisionEnergy.
"""

from __future__ import annotations

from collections import defaultdict
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

DATABASES = ["NIST23", "GNPS2", "MSDIAL2025", "Metlin"]
HIGH_RES_KEYWORDS = ["orbitrap", "q-tof", "tof", "ft-icr", "fticr", "ftms", "time-of-flight"]
LOW_RES_KEYWORDS = ["qqq", "triple quad", "single quad", "quadrupole"]
PROTON = 1.007276
ADDUCT_TOLERANCE = 0.01
PRECURSOR_MARGIN = 0.5
MIN_REL_INTENSITY = 0.02
PEAK_TOLERANCE = 0.01


# ---------------------------------------------------------------- spectrum-level filters

def instrument_quality(instrument_type, instrument) -> str:
    if pd.isna(instrument_type) and pd.isna(instrument):
        return "Unknown"
    s = str(instrument_type).lower() + " " + str(instrument).lower()
    if any(k in s for k in LOW_RES_KEYWORDS):
        return "Low Resolution"
    if any(k in s for k in HIGH_RES_KEYWORDS):
        return "High Resolution"
    return "Unknown/Other"


def is_protonated(precursor_mz: pd.Series, exact_mass: pd.Series) -> pd.Series:
    """[M+H]+ inferred from precursor m/z - exact mass (the adduct annotation is not trusted)."""
    diff = precursor_mz - exact_mass
    return (diff >= PROTON - ADDUCT_TOLERANCE) & (diff <= PROTON + ADDUCT_TOLERANCE)


def _stored_block1(key) -> Optional[str]:
    if key is None or (isinstance(key, float) and np.isnan(key)):
        return None
    s = str(key).strip().upper()
    parts = s.split("-")
    if len(parts) >= 3:
        b1 = parts[0]
    elif len(parts) == 1:
        alnum = "".join(c for c in s if c.isalnum())
        b1 = alnum[:14] if len(alnum) >= 14 else None
    else:
        b1 = None
    return b1 if b1 is not None and len(b1) == 14 and b1.isalpha() else None


def smiles_matches_inchikey(smiles, inchikey) -> bool:
    """True if the RDKit InChIKey of the SMILES has the same first block as the stored InChIKey."""
    stored = _stored_block1(inchikey)
    if stored is None or smiles is None or (isinstance(smiles, float) and np.isnan(smiles)):
        return False
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return False
    ik = Chem.MolToInchiKey(mol)
    return bool(ik) and ik.split("-")[0].upper() == stored


def _has_two_decimals(value) -> bool:
    s = str(float(value))
    if "e" in s.lower():
        return True
    return "." in s and len(s.split(".")[1].rstrip("0")) > 1


def has_accurate_fragments(frags) -> bool:
    """Drop de facto nominal-mass spectra: keep if at least one fragment has >= 2 decimals."""
    return any(_has_two_decimals(f) for f in frags)


def filter_spectra(df: pd.DataFrame) -> pd.DataFrame:
    """Four main libraries, no low-resolution instruments, [M+H]+, SMILES/InChIKey agreement, accurate m/z."""
    df = df[df["originalSpectrumDb"].isin(DATABASES)]
    quality = [instrument_quality(t, i) for t, i in zip(df["instrument_type"], df["instrument"])]
    df = df[np.array(quality) != "Low Resolution"]
    df = df[is_protonated(df["precursorMz"], df["exactmass"])]
    df = df[[smiles_matches_inchikey(s, k) for s, k in zip(df["smiles"], df["inchikey"])]]
    df = df[df["frags"].apply(has_accurate_fragments)]
    df = df.reset_index(drop=True)
    df["inchikey_mol"] = df["inchikey"]
    return df


# ---------------------------------------------------------------- peak cleaning

def _group_peaks(mz: Sequence[float], tolerance: float = PEAK_TOLERANCE) -> List[List[int]]:
    """Indices of consecutive sorted peaks closer than ``tolerance`` to the previous one."""
    groups: List[List[int]] = []
    for i in range(len(mz)):
        if groups and abs(mz[i] - mz[groups[-1][-1]]) < tolerance:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def clean_peaks(frags, intensity, precursor_mz: float) -> Tuple[List[float], List[float], List[float]]:
    """Return (fragments, relative intensities, neutral losses) after the four-step protocol."""
    precursor_mz = float(precursor_mz)
    # 1. fragments above the precursor (+0.5 Da) are implausible
    peaks = [(float(m), float(i)) for m, i in zip(frags, intensity) if float(m) <= precursor_mz + PRECURSOR_MARGIN]
    if not peaks:
        return [], [], []
    # 2. relative to the base peak, drop < 2 %, renormalize to sum 1
    top = max(i for _, i in peaks)
    if top == 0:
        return [], [], []
    peaks = [(m, i / top) for m, i in peaks if i / top >= MIN_REL_INTENSITY]
    total = sum(i for _, i in peaks)
    if total > 0:
        peaks = [(m, i / total) for m, i in peaks]
    # 3. merge peaks within 0.01 Da (mean m/z, summed intensity)
    peaks.sort(key=lambda p: p[0])
    mz = [m for m, _ in peaks]
    merged_mz, merged_int = [], []
    for g in _group_peaks(mz):
        merged_mz.append(round(np.mean([mz[k] for k in g]), 3))
        merged_int.append(sum(peaks[k][1] for k in g))
    # 4. complementary neutral losses
    losses = [round(precursor_mz - m, 3) for m in merged_mz]
    return merged_mz, merged_int, losses


def clean_all_peaks(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = [clean_peaks(f, i, p) for f, i, p in zip(df["frags"], df["intensity"], df["precursorMz"])]
    df = df.copy()
    df["frags"] = [c[0] for c in cleaned]
    df["intensity"] = [c[1] for c in cleaned]
    df["neutral_losses"] = [c[2] for c in cleaned]
    return df


# ---------------------------------------------------------------- spectrum tables

def merged_spectra(df: pd.DataFrame) -> pd.DataFrame:
    """One binary consensus spectrum per full InChIKey: union of fragments and neutral losses, 0.01 Da merge."""
    meta, peaks = {}, defaultdict(set)
    for row in df[["inchikey_mol", "formula", "exactmass", "precursorMz", "smiles", "frags", "neutral_losses"]].itertuples(index=False):
        meta.setdefault(row.inchikey_mol, (row.formula, row.exactmass, row.precursorMz, row.smiles))
        peaks[row.inchikey_mol].update(row.frags)
        peaks[row.inchikey_mol].update(row.neutral_losses)
    rows = []
    for key, (formula, mass, prec, smiles) in meta.items():
        mz = sorted(peaks[key])
        if not mz:
            continue
        merged = [round(np.mean([mz[k] for k in g]), 3) for g in _group_peaks(mz)]
        rows.append({"formula": formula, "exactmass": mass, "precursorMz": prec, "inchikey_mol": key,
                     "combined_mz": merged, "smiles": smiles})
    return pd.DataFrame(rows)


def single_spectra(df: pd.DataFrame) -> pd.DataFrame:
    """One row per spectrum with aligned mz / intensity / is_neutral_loss (fragments then neutral losses)."""
    out = df[["formula", "exactmass", "precursorMz", "inchikey_mol", "smiles", "spectrum_id",
              "originalSpectrumDb", "collisionEnergy"]].copy()
    # Neutral losses are rounded on Python floats here (numpy rounding in the merged table); the two
    # differ by 0.001 on exact ties, and both are kept as in the published data.
    losses = [[round(float(p) - float(m), 3) for m in f] for f, p in zip(df["frags"], df["precursorMz"])]
    out["mz"] = [list(map(float, f)) + n for f, n in zip(df["frags"], losses)]
    out["intensity"] = [list(map(float, i)) * 2 for i in df["intensity"]]
    out["is_neutral_loss"] = [[0] * len(f) + [1] * len(n) for f, n in zip(df["frags"], df["neutral_losses"])]
    out["combined_mz"] = [sorted(set(m)) for m in out["mz"]]
    return out[out["combined_mz"].apply(len) > 0].reset_index(drop=True)


# ---------------------------------------------------------------- MassSpecGym folds

def massspecgym_folds(msgym: pd.DataFrame) -> pd.Series:
    """InChIKey-14 -> official MassSpecGym fold (train / val / test)."""
    ik14 = msgym["inchikey"].astype(str).str.strip().str[:14]
    return msgym.assign(ik14=ik14).groupby("ik14")["fold"].agg(lambda s: s.mode().iloc[0] if len(s.mode()) else s.iloc[0])


def split_by_massspecgym(df: pd.DataFrame, folds: pd.Series) -> dict:
    """val/test = molecules in the official folds; train = everything else (MassSpecGym train + extra corpus)."""
    fold = df["inchikey_mol"].astype(str).str.strip().str[:14].map(folds)
    return {
        "train": df[fold.isna() | (fold == "train")].reset_index(drop=True),
        "validation": df[fold == "val"].reset_index(drop=True),
        "test": df[fold == "test"].reset_index(drop=True),
    }


def _parse_peak_string(value) -> List[float]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        return [float(x) for x in value]
    s = str(value).strip()
    return [float(x) for x in s.split(",") if x.strip()] if s else []


def prepare_massspecgym_chunk(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw MassSpecGym.tsv rows to the QuadCoMS schema, apply [M+H]+/QC filters, and clean peaks."""
    out = pd.DataFrame(
        {
            "smiles": df["smiles"].values,
            "inchikey": df["inchikey"].values,
            "formula": df["formula"].values,
            "exactmass": pd.to_numeric(df["parent_mass"], errors="coerce").values,
            "precursorMz": pd.to_numeric(df["precursor_mz"], errors="coerce").values,
            "frags": [_parse_peak_string(v) for v in df["mzs"]],
            "intensity": [_parse_peak_string(v) for v in df["intensities"]],
            "originalSpectrumDb": "MassSpecGym",
            "instrument_type": df["instrument_type"].values if "instrument_type" in df.columns else "",
            "instrument": "",
            "spectrum_id": df["identifier"].values,
            "collisionEnergy": df["collision_energy"].values if "collision_energy" in df.columns else np.nan,
            "fold": df["fold"].values,
        }
    )
    quality = [instrument_quality(t, i) for t, i in zip(out["instrument_type"], out["instrument"])]
    out = out[np.array(quality) != "Low Resolution"]
    out = out[is_protonated(out["precursorMz"], out["exactmass"])]
    out = out[[smiles_matches_inchikey(s, k) for s, k in zip(out["smiles"], out["inchikey"])]]
    out = out[out["frags"].apply(has_accurate_fragments)].reset_index(drop=True)
    out["inchikey_mol"] = out["inchikey"]
    return clean_all_peaks(out)

