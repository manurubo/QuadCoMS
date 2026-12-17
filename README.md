# QuadCoMS

Code and pretrained weights for **"A four-branch contrastive learning framework for metabolite identification from tandem mass spectra"** (Ruiz-Botella, Capellades, Giné, Yanes, Sales-Pardo, Guimerà).

QuadCoMS aligns four views of a compound in a shared 512-dimensional space: its molecular graph, its Morgan fingerprint, a consensus (merged) MS/MS spectrum, and individual (single) MS/MS spectra. Spectra are tokenized directly from *m/z* using a data-driven peak vocabulary—no precursor formula is needed at encoding time. At inference, candidates combine graph and fingerprint embeddings (weight $\alpha$) and queries combine the merged spectrum with one or $N$ pooled single spectra (weight $\beta$).

---

## Setup

```bash
pip install -r requirements.txt
```

### Pretrained weights

The *m/z* vocabularies (`model/vocabulary_merged_pct2.5.json`, 939 tokens; `model/vocabulary_single_pct1.0.json`, 780 tokens) are included directly in this repository.

The reported epoch-150 checkpoint (`quadcoms_epoch150.pt`, 93 MB) is hosted on Zenodo ([doi:10.5281/zenodo.25324511](https://doi.org/10.5281/zenodo.25324511)). Download and verify it with:

```bash
python scripts/download_weights.py
```

Or download [`quadcoms_epoch150.pt`](https://zenodo.org/records/25324511/files/quadcoms_epoch150.pt?download=1) manually and save it to `model/quadcoms_epoch150.pt`.

---

## Quick start

Run the self-contained example to clean raw MS/MS peak lists, embed a small set of candidate isomers, and rank them—no external dataset needed:

```bash
python examples/infer_example.py
```

Or use the model directly from Python:

```python
from quadcoms.models import QuadCoMS
from quadcoms.vocabulary import load_vocabulary

model = QuadCoMS.from_checkpoint(
    "model/quadcoms_epoch150.pt",
    load_vocabulary("model/vocabulary_merged_pct2.5.json"),
    load_vocabulary("model/vocabulary_single_pct1.0.json"),
)
```

---

## Running on public data (MassSpecGym)

Anyone can run the full training and evaluation pipeline using only the public [MassSpecGym](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym) `[M+H]+` spectra:

```bash
# 1. Download MassSpecGym spectra and formula-matched candidates
python scripts/download_massspecgym.py --out-dir data/mass_spec_gym

# 2. Build train/validation/test pickles in QuadCoMS format
python scripts/prepare_massspecgym.py \
    --massspecgym-tsv data/mass_spec_gym/MassSpecGym.tsv \
    --out-dir data/

# 3. Embed test candidates and evaluate retrieval
python scripts/embed_candidates.py \
    --merged data/test_merged.pickle \
    --candidates-json data/mass_spec_gym/test_candidates.json \
    --out outputs/test_candidates.npz

python scripts/evaluate.py \
    --merged data/test_merged.pickle \
    --single data/test_single.pickle \
    --candidates-json data/mass_spec_gym/test_candidates.json \
    --candidate-embeddings outputs/test_candidates.npz \
    --out outputs/test_metrics.json
```

To train a model from scratch on these public splits (MassSpecGym folds already enforce $\mathrm{MCES} \ge 10$, so no extra leakage filtering is needed):

```bash
python scripts/train.py \
    --train-merged data/train_merged.pickle --train-single data/train_single.pickle \
    --val-merged data/validation_merged.pickle --val-single data/validation_single.pickle \
    --val-candidates-json data/mass_spec_gym/val_candidates.json \
    --out-dir runs/quadcoms_msgym
```

> **Note:** Numbers obtained on public MassSpecGym spectra alone will differ from Table 1 of the paper, which uses the larger multi-library training and evaluation corpus described below.

---

## Reproducing the paper

### Data availability

The paper evaluates on the official MassSpecGym validation and test splits, using spectra from the multi-library collection described in Giné et al. (*J. Am. Soc. Mass Spectrom.* 37, 1550–1561, 2026). That collection combines public repositories (GNPS2 and MS-DIAL 2025) with licensed commercial libraries (NIST23 and the reduced Agilent-METLIN library). Spectra from NIST23 and Agilent-METLIN cannot be redistributed due to licensing restrictions; details on the publicly released metadata and how licence holders can reconstruct the dataset are provided in Giné et al.

### Multi-library pipeline (for licence holders)

1. **Curate and split the raw spectral table** using MassSpecGym folds:
   ```bash
   python scripts/prepare_data.py --spectra data/raw_spectra.feather --out-dir data/
   ```
2. **Remove training compounds with $\mathrm{MCES} < 10$** to any validation or test compound:
   ```bash
   python scripts/mces_filter.py --data-dir data/ --n-jobs 32
   ```
3. **Train** (vocabularies are built automatically on the filtered training set):
   ```bash
   python scripts/train.py \
       --train-merged data/train_merged_clean.pickle --train-single data/train_single_clean.pickle \
       --val-merged data/validation_merged.pickle --val-single data/validation_single.pickle \
       --val-candidates-json data/mass_spec_gym/val_candidates.json \
       --out-dir runs/quadcoms
   ```
4. **Evaluate on test** (`embed_candidates.py` + `evaluate.py` as above; pass `--config N BETA ALPHA` to run a single setting).

Expected test results on the paper's corpus (2,785 queries, up to 256 formula-matched candidates; Table 1 & Supplementary Table 3):

| Query | $N$ | $\beta$ | $\alpha$ | R@1 | R@5 | R@20 |
|---|---|---|---|---|---|---|
| Merged-only | – | 1 | 1 | 17.8 | 44.6 | 72.2 |
| Single | 1 | 0 | 1 | 16.6 | 41.5 | 69.3 |
| Merged-only | – | 1 | 0.60 | 21.1 | 47.4 | 73.3 |
| Single | 1 | 0 | 0.60 | 19.8 | 44.7 | 70.7 |
| **Fused-1** | 1 | 0.45 | 0.60 | **23.6** | **49.8** | **75.6** |
| Single pool | 16 | 0 | 1 | 21.5 | 49.2 | 76.1 |
| Single pool | 16 | 0 | 0.60 | 25.0 | 53.1 | 77.2 |
| **Fused-16** | 16 | 0.20 | 0.60 | **25.9** | **53.8** | **78.4** |

### Additional paper analyses

- **Validation hyperparameter sweeps (Fig. 3a–f)** — sequential sweeps over pool size $N$, $\beta$, and $\alpha$:
  ```bash
  python scripts/sweep_validation.py \
      --merged data/validation_merged.pickle --single data/validation_single.pickle \
      --candidates-json data/mass_spec_gym/val_candidates.json \
      --candidate-embeddings outputs/val_candidates.npz \
      --out outputs/val_sweep.json --csv-out outputs/val_sweep.csv
  ```
- **Modality-gap analysis & Procrustes alignment (Fig. 4)** — per-view mean-centering and orthogonal Procrustes rotation into the graph frame in 512-D (add `--fit-merged` / `--fit-single` to fit on a separate split):
  ```bash
  python scripts/align_embeddings.py \
      --merged data/validation_merged.pickle --single data/validation_single.pickle \
      --out outputs/val_aligned.npz --metrics-out outputs/val_modality_gap.json
  ```

---

## Input file formats

If you want to prepare your own data without `prepare_massspecgym.py`, the scripts expect standard pandas tables:

- **Curated pickles** (used by `train.py`, `embed_candidates.py`, `evaluate.py`, `sweep_validation.py`, `align_embeddings.py`):
  - `*_merged.pickle` (one row per molecule): `smiles`, `inchikey_mol`, `formula`, `exactmass`, `combined_mz` (list of fragment + neutral-loss *m/z* values).
  - `*_single.pickle` (one row per spectrum): `smiles`, `inchikey_mol`, `exactmass`, `spectrum_id`, `mz`, `intensity`, `is_neutral_loss` (`0` fragment, `1` neutral loss).

<details>
<summary>Raw spectral table format for <code>scripts/prepare_data.py</code> (12 columns)</summary>

`scripts/prepare_data.py` accepts a `.feather` or `.pickle` table with one row per MS/MS spectrum:

| Column | Type | Notes |
|---|---|---|
| `smiles` | `str` | Compound SMILES |
| `inchikey` | `str` | Full InChIKey (first 14 chars matched to MassSpecGym folds) |
| `formula` | `str` | Molecular formula |
| `exactmass` | `float` | Neutral monoisotopic exact mass (Da) |
| `precursorMz` | `float` | Precursor *m/z* (filtered to `[M+H]+` within ±0.01 Da) |
| `frags` | `list[float]` | Fragment *m/z* values |
| `intensity` | `list[float]` | Fragment peak intensities |
| `originalSpectrumDb` | `str` | Source library (`NIST23`, `GNPS2`, `MSDIAL2025`, `Metlin`) |
| `instrument_type` | `str` | Instrument type (low-resolution quadrupoles are excluded) |
| `instrument` | `str` | Instrument model |
| `spectrum_id` | `str` / `int` | Unique spectrum identifier |
| `collisionEnergy` | `float` / `str` | Collision energy |

</details>

---

## Repository layout & tests

- `quadcoms/` — core library (`featurization`, `vocabulary`, `models`, `data`, `embedding`, `retrieval`, `preprocessing`, `alignment`)
- `scripts/` — CLI entry points for data prep, MCES filtering, training, evaluation, sweeps, and Procrustes alignment
- `examples/` — standalone inference script (`infer_example.py`)
- `model/` — *m/z* vocabularies (and where `quadcoms_epoch150.pt` goes)
- `tests/` — unit and end-to-end integration tests

Run the test suite with:

```bash
python -m pytest tests/
```

---

## License

MIT License — see [LICENSE](LICENSE).

## Citation

If you use QuadCoMS in your research, please cite:

```bibtex
@article{ruizbotella2026quadcoms,
  title   = {A four-branch contrastive learning framework for metabolite identification from tandem mass spectra},
  author  = {Ruiz-Botella, Manuel and Capellades, Jordi and Gin{\'e}, Roger and Yanes, Oscar and Sales-Pardo, Marta and Guimer{\`a}, Roger},
  journal = {bioRxiv},
  year    = {2026},
  note    = {Preprint (DOI to be added upon posting)}
}
```
