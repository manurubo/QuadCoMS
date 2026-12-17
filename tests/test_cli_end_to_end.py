"""End-to-end CLI integration tests running every script on a tiny synthetic dataset."""

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from quadcoms.preprocessing import PROTON

MOLECULES = [
    ("CC(=O)Oc1ccccc1C(=O)O", "C9H8O4", 180.04226, [43.018, 93.034, 121.028, 138.031]),
    ("CC(=O)Oc1ccc(C(=O)O)cc1", "C9H8O4", 180.04226, [43.018, 121.028, 139.039, 163.039]),
    ("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "C8H10N4O2", 194.08038, [42.034, 110.071, 138.066, 195.088]),
    ("CC(=O)Nc1ccc(O)cc1", "C8H9NO2", 151.06333, [65.039, 93.058, 110.060, 152.071]),
]


def _ik(smiles: str) -> str:
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))


def _run(script: str, *args: str):
    cmd = [sys.executable, os.path.join(ROOT, script), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"{script} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc


def _write_synthetic_msgym(tmp_path):
    rows = []
    folds = ["train", "train", "val", "test"]
    sid = 1
    for (smi, formula, mass, frags), fold in zip(MOLECULES, folds):
        ik14 = _ik(smi)[:14]
        for rep in range(2):
            mzs = [round(f + 0.001 * rep, 3) for f in frags]
            ints = [0.25, 0.5, 1.0, 0.4]
            rows.append(
                {
                    "identifier": f"MSG{sid:04d}",
                    "mzs": ",".join(map(str, mzs)),
                    "intensities": ",".join(map(str, ints)),
                    "smiles": smi,
                    "inchikey": ik14,
                    "formula": formula,
                    "parent_mass": mass,
                    "precursor_mz": mass + PROTON,
                    "instrument_type": "Orbitrap",
                    "collision_energy": 20.0 + 10.0 * rep,
                    "fold": fold,
                }
            )
            sid += 1
    tsv_path = tmp_path / "MassSpecGym.tsv"
    pd.DataFrame(rows).to_csv(tsv_path, sep="\t", index=False)

    all_smiles = [m[0] for m in MOLECULES]
    cand_json = tmp_path / "candidates.json"
    with open(cand_json, "w") as f:
        json.dump({smi: all_smiles for smi in all_smiles}, f)
    return tsv_path, cand_json


def test_prepare_data_cli_end_to_end(tmp_path):
    tsv_path, _ = _write_synthetic_msgym(tmp_path)
    raw_rows = []
    for idx, (smi, formula, mass, frags) in enumerate(MOLECULES):
        raw_rows.append(
            {
                "smiles": smi,
                "inchikey": _ik(smi),
                "formula": formula,
                "exactmass": mass,
                "precursorMz": mass + PROTON,
                "frags": frags,
                "intensity": [20.0, 40.0, 100.0, 50.0],
                "originalSpectrumDb": "GNPS2",
                "instrument_type": "Orbitrap",
                "instrument": "Q Exactive",
                "spectrum_id": f"raw_{idx}",
                "collisionEnergy": 30.0,
            }
        )
    raw_pkl = tmp_path / "raw.pickle"
    pd.DataFrame(raw_rows).to_pickle(raw_pkl)
    out_dir = tmp_path / "prep_data"

    _run(
        "scripts/prepare_data.py",
        "--spectra", str(raw_pkl),
        "--massspecgym-tsv", str(tsv_path),
        "--out-dir", str(out_dir),
        "--workers", "1",
    )
    for name in (
        "train_merged.pickle", "train_single.pickle",
        "validation_merged.pickle", "validation_single.pickle",
        "test_merged.pickle", "test_single.pickle",
    ):
        assert (out_dir / name).exists()
        assert len(pd.read_pickle(out_dir / name)) >= 1


def test_full_public_pipeline_cli_end_to_end(tmp_path):
    """Run prepare_massspecgym -> train (1 epoch) -> embed_candidates -> evaluate -> sweep -> align."""
    tsv_path, cand_json = _write_synthetic_msgym(tmp_path)
    data_dir = tmp_path / "splits"

    # 1. prepare_massspecgym.py
    _run(
        "scripts/prepare_massspecgym.py",
        "--massspecgym-tsv", str(tsv_path),
        "--out-dir", str(data_dir),
        "--workers", "1",
    )
    assert len(pd.read_pickle(data_dir / "train_merged.pickle")) == 2
    assert len(pd.read_pickle(data_dir / "validation_merged.pickle")) == 1
    assert len(pd.read_pickle(data_dir / "test_merged.pickle")) == 1

    # 2. train.py (1 epoch on CPU using the tiny synthetic splits)
    run_dir = tmp_path / "run"
    _run(
        "scripts/train.py",
        "--train-merged", str(data_dir / "train_merged.pickle"),
        "--train-single", str(data_dir / "train_single.pickle"),
        "--val-merged", str(data_dir / "validation_merged.pickle"),
        "--val-single", str(data_dir / "validation_single.pickle"),
        "--val-candidates-json", str(cand_json),
        "--out-dir", str(run_dir),
        "--epochs", "1",
        "--batch-size", "2",
        "--workers", "1",
        "--device", "cpu",
    )
    assert (run_dir / "config.json").exists()
    assert (run_dir / "history.json").exists()
    ckpt = run_dir / "quadcoms_epoch0.pt"
    vm = run_dir / "vocabulary_merged_pct2.5.json"
    vs = run_dir / "vocabulary_single_pct1.0.json"
    assert ckpt.exists() and vm.exists() and vs.exists()

    # 3. embed_candidates.py
    cand_npz = tmp_path / "test_candidates.npz"
    _run(
        "scripts/embed_candidates.py",
        "--merged", str(data_dir / "test_merged.pickle"),
        "--candidates-json", str(cand_json),
        "--checkpoint", str(ckpt),
        "--vocab-merged", str(vm),
        "--vocab-single", str(vs),
        "--workers", "1",
        "--device", "cpu",
        "--out", str(cand_npz),
    )
    ref = np.load(cand_npz, allow_pickle=True)
    assert len(ref["smiles"]) == len(MOLECULES)
    assert ref["graph"].shape == (len(MOLECULES), 512)

    # 4. evaluate.py
    eval_json = tmp_path / "test_metrics.json"
    _run(
        "scripts/evaluate.py",
        "--merged", str(data_dir / "test_merged.pickle"),
        "--single", str(data_dir / "test_single.pickle"),
        "--candidates-json", str(cand_json),
        "--candidate-embeddings", str(cand_npz),
        "--checkpoint", str(ckpt),
        "--vocab-merged", str(vm),
        "--vocab-single", str(vs),
        "--device", "cpu",
        "--out", str(eval_json),
    )
    eval_data = json.loads(eval_json.read_text())
    assert eval_data["num_queries"] == 1
    assert len(eval_data["results"]) == 8

    # 5. sweep_validation.py
    sweep_json = tmp_path / "val_sweep.json"
    sweep_csv = tmp_path / "val_sweep.csv"
    _run(
        "scripts/sweep_validation.py",
        "--merged", str(data_dir / "validation_merged.pickle"),
        "--single", str(data_dir / "validation_single.pickle"),
        "--candidates-json", str(cand_json),
        "--candidate-embeddings", str(cand_npz),
        "--checkpoint", str(ckpt),
        "--vocab-merged", str(vm),
        "--vocab-single", str(vs),
        "--pool-sizes", "1", "2",
        "--pool-n", "2",
        "--betas", "0.0", "0.5", "1.0",
        "--alphas", "0.0", "0.6", "1.0",
        "--device", "cpu",
        "--out", str(sweep_json),
        "--csv-out", str(sweep_csv),
    )
    assert sweep_csv.exists()
    sweep_data = json.loads(sweep_json.read_text())
    assert sweep_data["num_queries"] == 1
    assert len(sweep_data["records"]) > 0

    # 6. align_embeddings.py (train-fitted -> applied to train itself, n=2)
    aligned_npz = tmp_path / "aligned.npz"
    transform_npz = tmp_path / "transform.npz"
    metrics_json = tmp_path / "gap.json"
    _run(
        "scripts/align_embeddings.py",
        "--merged", str(data_dir / "train_merged.pickle"),
        "--single", str(data_dir / "train_single.pickle"),
        "--checkpoint", str(ckpt),
        "--vocab-merged", str(vm),
        "--vocab-single", str(vs),
        "--pool-size", "2",
        "--workers", "1",
        "--device", "cpu",
        "--out", str(aligned_npz),
        "--save-transform", str(transform_npz),
        "--metrics-out", str(metrics_json),
    )
    assert aligned_npz.exists() and transform_npz.exists() and metrics_json.exists()
    gap = json.loads(metrics_json.read_text())
    assert gap["num_compounds"] == 2
    assert gap["aligned"]["graph__merged"]["centroid_distance"] < 1e-6
