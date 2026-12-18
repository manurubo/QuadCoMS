"""Tests verifying vectorized SpectrumEncoder packing and sync-free GraphEncoder match reference behavior."""

import os
import sys

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from quadcoms.featurization import featurize_batch, smiles_to_graph
from quadcoms.models import GraphEncoder, QuadCoMS, SpectrumEncoder
from quadcoms.vocabulary import load_vocabulary

MODEL = os.path.join(ROOT, "model")


def _reference_pack(encoder: SpectrumEncoder, mz_lists, intensity_lists=None, peak_type_lists=None, dtype=torch.float32):
    token_lists = [
        encoder.tokenize(
            mz_lists[i],
            intensity_lists[i] if intensity_lists is not None else None,
            peak_type_lists[i] if peak_type_lists is not None else None,
        )
        for i in range(len(mz_lists))
    ]
    L = max((len(t) for t in token_lists), default=0)
    if L == 0:
        return 0, None, None, None, None, None
    pad = lambda t, k, v: [x[k] for x in t] + [v] * (L - len(t))
    idx = torch.tensor([pad(t, 0, 0) for t in token_lists], dtype=torch.long)
    mz = torch.tensor([pad(t, 1, 0.0) for t in token_lists], dtype=dtype)
    inten = torch.tensor([pad(t, 2, 0.0) for t in token_lists], dtype=dtype)
    ptype = torch.tensor([pad(t, 3, 0) for t in token_lists], dtype=torch.long)
    mask = torch.tensor([[1] * len(t) + [0] * (L - len(t)) for t in token_lists], dtype=torch.bool)
    return L, idx, mz, inten, ptype, mask


def test_pack_batch_matches_tokenize_edge_cases():
    vocab = {"bin_to_vocab": {1000: 0, 5000: 1, 12102: 2, 13803: 3, 99999: 4}}
    enc_single = SpectrumEncoder(vocab, max_seq_len=4, use_intensity=True, use_peak_type=True).eval()
    enc_merged = SpectrumEncoder(vocab, max_seq_len=4, use_intensity=False, use_peak_type=False).eval()

    mz_lists = [
        # Duplicates in same bin (121.028 & 121.029 -> bin 12102), out-of-range, NaN/inf, truncation (>3 valid tokens)
        [121.028, float("nan"), 121.029, -1.0, 1000.0, 138.031, 50.005, 10.001, 999.995, float("inf")],
        # Empty spectrum
        [],
        # Only OOV / out-of-range peaks
        [42.0, 1005.0, -5.0],
        # Normal peaks with boundary bin 99999
        [999.991, 10.002],
    ]
    inten_lists = [
        [0.8, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],  # shorter than mz_lists[0] -> fallback 1.0
        [],
        [0.5, 0.5, 0.5],
        None,  # None row -> fallback 1.0
    ]
    ptype_lists = [
        [1, 0, 0, 0, 0, 99, 0],  # invalid type 99 -> fallback 0; shorter -> fallback 0
        [],
        [0, 1, 0],
        [0],  # shorter -> fallback 0
    ]

    for dtype in (torch.float32, torch.float64):
        ref = _reference_pack(enc_single, mz_lists, inten_lists, ptype_lists, dtype=dtype)
        got = enc_single._pack_batch(mz_lists, inten_lists, ptype_lists, torch.device("cpu"), dtype)
        assert got[0] == ref[0] == 3  # truncated to max_seq_len - 1 = 3
        for g, r in zip(got[1:], ref[1:]):
            assert torch.equal(g, r)

        # Merged encoder skips creating unused inten / ptype tensors
        got_m = enc_merged._pack_batch(mz_lists, inten_lists, ptype_lists, torch.device("cpu"), dtype)
        assert got_m[0] == ref[0]
        assert torch.equal(got_m[1], ref[1])
        assert torch.equal(got_m[2], ref[2])
        assert got_m[3] is None and got_m[4] is None
        assert torch.equal(got_m[5], ref[5])


def test_pack_batch_empty_inputs():
    vocab = {"bin_to_vocab": {1000: 0, 5000: 1}}
    enc = SpectrumEncoder(vocab, use_intensity=True, use_peak_type=True).eval()

    with torch.inference_mode():
        out_all_empty = enc([[], []], [[], []], [[], []])
        assert out_all_empty.shape == (2, 512)
        assert torch.allclose(out_all_empty[0], out_all_empty[1])

        out_oov_only = enc([[42.0, 99.0]], [[0.5, 0.5]], [[0, 1]])
        assert out_oov_only.shape == (1, 512)
        assert torch.allclose(out_oov_only[0], out_all_empty[0], atol=1e-5)

        out_zero = enc([], [], [])
        assert out_zero.shape == (0, 512)


def test_graph_encoder_batch_vs_single_matches():
    torch.manual_seed(0)
    enc = GraphEncoder().eval()
    smiles = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
    graphs, _ = featurize_batch([smiles_to_graph(s) for s in smiles])
    g0, _ = featurize_batch([smiles_to_graph(smiles[0])])
    g1, _ = featurize_batch([smiles_to_graph(smiles[1])])

    with torch.inference_mode():
        batched = enc(graphs)
        single = torch.cat([enc(g0), enc(g1)], dim=0)
    assert torch.allclose(batched, single, atol=1e-5)


def test_state_dict_compatible_with_released_checkpoint():
    weights = os.path.join(MODEL, "quadcoms_epoch150.pt")
    if not os.path.exists(weights):
        return
    vm = load_vocabulary(os.path.join(MODEL, "vocabulary_merged_pct2.5.json"))
    vs = load_vocabulary(os.path.join(MODEL, "vocabulary_single_pct1.0.json"))
    state = torch.load(weights, map_location="cpu", weights_only=False)["model_state_dict"]
    model = QuadCoMS(vm, vs)
    assert set(model.state_dict().keys()) == set(state.keys())
    model.load_state_dict(state, strict=True)
