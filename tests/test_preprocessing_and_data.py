"""Unit tests for quadcoms.preprocessing and quadcoms.data."""

import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from quadcoms.data import (
    QuadViewDataset,
    build_query_set,
    collate_quad,
    featurize_molecules,
    fixed_single,
    merged_table,
    pooled_singles,
    single_catalog,
)
from quadcoms.preprocessing import (
    PROTON,
    clean_all_peaks,
    clean_peaks,
    filter_spectra,
    has_accurate_fragments,
    instrument_quality,
    is_protonated,
    massspecgym_folds,
    merged_spectra,
    prepare_massspecgym_chunk,
    single_spectra,
    smiles_matches_inchikey,
    split_by_massspecgym,
)


def _ik(smiles: str) -> str:
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))


def test_preprocessing_filters():
    assert instrument_quality("Orbitrap", "Q Exactive") == "High Resolution"
    assert instrument_quality("QQQ", "Triple Quad") == "Low Resolution"
    assert instrument_quality(np.nan, np.nan) == "Unknown"

    mask = is_protonated(pd.Series([181.050, 200.0]), pd.Series([181.050 - PROTON, 180.0]))
    assert mask.tolist() == [True, False]

    smi = "CC(=O)Oc1ccccc1C(=O)O"
    ik = _ik(smi)
    assert smiles_matches_inchikey(smi, ik)
    assert not smiles_matches_inchikey(smi, "AAAAAAAAAAAAAA-UHFFFAOYSA-N")

    assert has_accurate_fragments([100.0, 121.028])
    assert not has_accurate_fragments([100.0, 121.0, 138.5])


def test_clean_peaks_protocol():
    # Base peak = 100 at 121.028; 1.0 (<2%) dropped; 190.0 (> precursor+0.5) dropped;
    # 121.028 and 121.032 (diff 0.004 < 0.01) merged -> mean 121.030, summed intensity.
    frags = [50.012, 121.028, 121.032, 138.031, 190.000]
    intens = [1.0, 100.0, 50.0, 50.0, 80.0]
    mz, rel_int, losses = clean_peaks(frags, intens, precursor_mz=181.050)

    assert mz == [121.03, 138.031]
    assert np.isclose(sum(rel_int), 1.0)
    assert np.isclose(rel_int[0], 0.75)
    assert np.isclose(rel_int[1], 0.25)
    assert losses == [round(181.050 - 121.03, 3), round(181.050 - 138.031, 3)]


def test_full_curation_and_split_pipeline():
    asp = "CC(=O)Oc1ccccc1C(=O)O"
    caf = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
    ik_asp, ik_caf = _ik(asp), _ik(caf)

    raw = pd.DataFrame(
        [
            {
                "smiles": asp, "inchikey": ik_asp, "formula": "C9H8O4",
                "exactmass": 180.04226, "precursorMz": 180.04226 + PROTON,
                "frags": [121.028, 138.031], "intensity": [100.0, 50.0],
                "originalSpectrumDb": "GNPS2", "instrument_type": "Orbitrap", "instrument": "Q Exactive",
                "spectrum_id": "s2", "collisionEnergy": 20.0,
            },
            {
                "smiles": asp, "inchikey": ik_asp, "formula": "C9H8O4",
                "exactmass": 180.04226, "precursorMz": 180.04226 + PROTON,
                "frags": [93.034, 121.028], "intensity": [40.0, 100.0],
                "originalSpectrumDb": "MSDIAL2025", "instrument_type": "Q-TOF", "instrument": "Impact",
                "spectrum_id": "s1", "collisionEnergy": 40.0,
            },
            {
                "smiles": caf, "inchikey": ik_caf, "formula": "C8H10N4O2",
                "exactmass": 194.08038, "precursorMz": 194.08038 + PROTON,
                "frags": [110.071, 138.066], "intensity": [50.0, 100.0],
                "originalSpectrumDb": "NIST23", "instrument_type": "Orbitrap", "instrument": "HF",
                "spectrum_id": "s3", "collisionEnergy": 30.0,
            },
            # Low-resolution entry that must be filtered out
            {
                "smiles": caf, "inchikey": ik_caf, "formula": "C8H10N4O2",
                "exactmass": 194.08038, "precursorMz": 194.08038 + PROTON,
                "frags": [110.071, 138.066], "intensity": [50.0, 100.0],
                "originalSpectrumDb": "NIST23", "instrument_type": "QQQ", "instrument": "Triple Quad",
                "spectrum_id": "s4", "collisionEnergy": 30.0,
            },
        ]
    )

    filtered = clean_all_peaks(filter_spectra(raw))
    assert len(filtered) == 3

    merged_df = merged_spectra(filtered)
    single_df = single_spectra(filtered)
    assert len(merged_df) == 2
    assert len(single_df) == 3
    assert all(len(r.mz) == len(r.intensity) == len(r.is_neutral_loss) for r in single_df.itertuples())

    msgym = pd.DataFrame({"inchikey": [ik_asp, ik_caf], "fold": ["train", "test"]})
    folds = massspecgym_folds(msgym)
    splits = split_by_massspecgym(merged_df, folds)
    assert len(splits["train"]) == 1
    assert len(splits["validation"]) == 0
    assert len(splits["test"]) == 1

    # Test data.py helpers on the curated tables
    mt = merged_table(merged_df)
    cat = single_catalog(single_df)
    assert fixed_single(cat[asp])["spectrum_id"] == "s1"
    p1 = pooled_singles(asp, cat[asp], n=1, seed=42)
    p2 = pooled_singles(asp, cat[asp], n=1, seed=42)
    assert p1 == p2
    assert len(pooled_singles(asp, cat[asp], n=16, seed=42)) == 2  # capped at available replicates

    qset = build_query_set(merged_df, single_df)
    assert len(qset) == 2

    feats = featurize_molecules(list(mt["smiles"]), workers=1)
    ds = QuadViewDataset(merged_df, cat, feats, fixed=True)
    assert len(ds) == 2
    batch = collate_quad([ds[0], ds[1]])
    graphs, fps, m_mz, s_mz, s_int, s_type = batch
    assert graphs.num_graphs == 2
    assert fps.shape == (2, 2048)
    assert len(m_mz) == len(s_mz) == len(s_int) == len(s_type) == 2


def test_prepare_massspecgym_chunk():
    asp = "CC(=O)Oc1ccccc1C(=O)O"
    caf = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
    ik_asp = _ik(asp)[:14]
    ik_caf = _ik(caf)[:14]

    tsv_df = pd.DataFrame(
        [
            {
                "identifier": "MassSpecGymID0001",
                "mzs": "93.034,121.028,138.031",
                "intensities": "0.2,1.0,0.5",
                "smiles": asp,
                "inchikey": ik_asp,
                "formula": "C9H8O4",
                "parent_mass": 180.04226,
                "precursor_mz": 180.04226 + PROTON,
                "instrument_type": "Orbitrap",
                "collision_energy": 20.0,
                "fold": "train",
            },
            # [M+Na]+ adduct should be filtered out by is_protonated
            {
                "identifier": "MassSpecGymID0002",
                "mzs": "110.071,138.066",
                "intensities": "0.5,1.0",
                "smiles": caf,
                "inchikey": ik_caf,
                "formula": "C8H10N4O2",
                "parent_mass": 194.08038,
                "precursor_mz": 194.08038 + 22.9892,
                "instrument_type": "QTOF",
                "collision_energy": 30.0,
                "fold": "test",
            },
            {
                "identifier": "MassSpecGymID0003",
                "mzs": "110.071,138.066",
                "intensities": "0.5,1.0",
                "smiles": caf,
                "inchikey": ik_caf,
                "formula": "C8H10N4O2",
                "parent_mass": 194.08038,
                "precursor_mz": 194.08038 + PROTON,
                "instrument_type": "QTOF",
                "collision_energy": 30.0,
                "fold": "test",
            },
        ]
    )

    cleaned = prepare_massspecgym_chunk(tsv_df)
    assert len(cleaned) == 2
    assert set(cleaned["fold"]) == {"train", "test"}

    test_sub = cleaned[cleaned["fold"] == "test"]
    m_test = merged_spectra(test_sub)
    s_test = single_spectra(test_sub)
    assert len(m_test) == 1
    assert len(s_test) == 1
    qset = build_query_set(m_test, s_test)
    assert len(qset) == 1

