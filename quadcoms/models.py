"""QuadCoMS: four-branch contrastive model (graph, fingerprint, merged and single MS/MS).

Parameter names match the published checkpoint, so ``QuadCoMS.load_state_dict`` works
directly on ``checkpoint["model_state_dict"]``.
"""

from __future__ import annotations

import itertools
import math
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv
from torch_geometric.utils import to_dense_batch

from quadcoms.featurization import EDGE_DIM, GRAPH_DIM, NODE_DIM


class EnhancedGINEConv(GINEConv):
    """GINE layer that also adds a projection of the whole-molecule feature to every atom."""

    def __init__(self, nn: torch.nn.Module, global_feat_dim: int, edge_dim: int):
        super().__init__(nn, eps=0.0, train_eps=False, edge_dim=edge_dim)
        in_channels = self.nn[0].in_features
        self.global_features_transform = torch.nn.Linear(global_feat_dim, in_channels)

    def forward(self, x, edge_index, global_features, batch, edge_attr):
        g = self.global_features_transform(
            global_features.reshape(-1, self.global_features_transform.in_features)
        )
        out = self.propagate(edge_index, x=(x, x), edge_attr=edge_attr)
        out = out + (1 + self.eps) * x + g[batch]
        return self.nn(out)


class AttentionPooling(nn.Module):
    """A single learnable query attends over the atoms of each molecule."""

    def __init__(self, node_dim: int, num_heads: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, node_dim))
        self.attention = nn.MultiheadAttention(node_dim, num_heads=num_heads, batch_first=True)

    def forward(self, x, batch, batch_size: Optional[int] = None):
        nodes, mask = to_dense_batch(x, batch, batch_size=batch_size)
        query = self.query.expand(nodes.size(0), -1, -1)
        pooled, _ = self.attention(query, nodes, nodes, key_padding_mask=~mask)
        return pooled.squeeze(1)


class GraphEncoder(nn.Module):
    """Four EnhancedGINE layers (128 -> 256 -> 512 -> 1024), attention pooling, MLP to 512."""

    def __init__(self):
        super().__init__()
        widths = [(NODE_DIM, 128, 256, 128), (128, 256, 512, 256), (256, 512, 1024, 512), (512, 512, 1024, 1024)]
        for i, (d_in, d_hidden, d_conv, d_ff) in enumerate(widths, start=1):
            mlp = nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Linear(d_hidden, d_conv))
            setattr(self, f"conv{i}", EnhancedGINEConv(mlp, global_feat_dim=GRAPH_DIM, edge_dim=EDGE_DIM))
            setattr(self, f"ff{i}", nn.Linear(d_conv, d_ff))
        self.attention_pooling = AttentionPooling(1024, num_heads=16)
        self.final_graph_ff = nn.Sequential(
            nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(1024, 1024), nn.ReLU(),
            nn.Linear(1024, 512),
        )
        self.layer_norm_graph = nn.LayerNorm(512)

    def forward(self, data):
        x, batch = data.x, data.batch
        for i in range(1, 5):
            x = F.relu(getattr(self, f"conv{i}")(x, data.edge_index, data.xA, batch, data.edge_attr))
            x = getattr(self, f"ff{i}")(x)
            if i < 4:
                x = F.relu(x)
        x = self.attention_pooling(x, batch, batch_size=getattr(data, "num_graphs", None))
        return self.layer_norm_graph(self.final_graph_ff(x))


class FingerprintEncoder(nn.Module):
    """MLP 2048 -> 1024 -> 1024 -> 512 -> 512 with LayerNorm."""

    def __init__(self, input_dim=2048, hidden_dims=(1024, 1024, 512), output_dim=512, dropout=0.1):
        super().__init__()
        layers, prev = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, output_dim), nn.LayerNorm(output_dim)]
        self.encoder = nn.Sequential(*layers)

    def forward(self, fps):
        return self.encoder(fps.float())


def sinusoidal_mz_encoding(mz: torch.Tensor, d_model: int, mask: torch.Tensor) -> torch.Tensor:
    """Sinusoidal encoding of real-valued m/z ([B, L] -> [B, L, d_model]); padding rows are zero."""
    div_term = torch.exp(
        torch.arange(0, d_model, 2, device=mz.device, dtype=mz.dtype) * (-math.log(10000.0) / d_model)
    )
    angles = mz.unsqueeze(-1) * div_term
    pe = torch.zeros(*mz.shape, d_model, device=mz.device, dtype=mz.dtype)
    pe[:, :, 0::2] = torch.sin(angles)
    pe[:, :, 1::2] = torch.cos(angles)
    return pe * mask.unsqueeze(-1).to(mz.dtype)


class SpectrumEncoder(nn.Module):
    """Transformer over m/z vocabulary tokens with a CLS token and a learnable cross-attention query.

    Merged branch: ``use_intensity=use_peak_type=False`` (binary presence).
    Single branch: intensity (Linear+Tanh) and peak type (fragment / neutral loss) are summed
    into each token embedding.
    """

    def __init__(
        self,
        vocabulary: dict,
        d_model: int = 64,
        num_layers: int = 4,
        num_heads: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.1,
        min_mz: float = 0.0,
        max_mz: float = 1000.0,
        bin_size: float = 0.01,
        max_seq_len: int = 1024,
        use_intensity: bool = False,
        use_peak_type: bool = False,
    ):
        super().__init__()
        self.min_mz, self.max_mz, self.bin_size = min_mz, max_mz, bin_size
        self.num_bins = int((max_mz - min_mz) / bin_size)
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.bin_to_vocab = vocabulary["bin_to_vocab"]
        self._bin_lut = self._build_bin_lut()

        self.bin_embedding = nn.Embedding(len(self.bin_to_vocab), d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.query_tokens = nn.Parameter(torch.randn(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_ff, dropout=dropout,
            activation="relu", batch_first=True, norm_first=False,
        )
        self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.cross_attention_layers = nn.ModuleList(
            [nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True) for _ in range(num_layers)]
        )
        self.cross_attn_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.output_projection = nn.Sequential(
            nn.Linear(2 * d_model, 1024), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(1024, 512),
        )
        self.output_layer_norm = nn.LayerNorm(512)

        self.peak_type_embedding = nn.Embedding(2, d_model) if use_peak_type else None
        self.intensity_proj = nn.Sequential(nn.Linear(1, d_model), nn.Tanh()) if use_intensity else None

    def _build_bin_lut(self) -> np.ndarray:
        lut = np.full(self.num_bins, -1, dtype=np.int64)
        for b, v in self.bin_to_vocab.items():
            if 0 <= b < self.num_bins:
                lut[b] = v
        return lut

    def tokenize(self, mz, intensity=None, peak_type=None):
        """In-vocabulary peaks -> (vocab_idx, mz, intensity, type); one token per 0.01 Da bin (first occurrence)."""
        tokens, seen = [], set()
        for j, m in enumerate(mz):
            m = float(m)
            if not (self.min_mz <= m <= self.max_mz):
                continue
            b = int((m - self.min_mz) / self.bin_size)
            if b >= self.num_bins or b not in self.bin_to_vocab or b in seen:
                continue
            seen.add(b)
            inten = float(intensity[j]) if intensity is not None and j < len(intensity) else 1.0
            ptype = int(peak_type[j]) if peak_type is not None and j < len(peak_type) else 0
            tokens.append((self.bin_to_vocab[b], m, inten, ptype if ptype in (0, 1) else 0))
        return tokens[: self.max_seq_len - 1]

    def _pack_batch(
        self,
        mz_lists: Sequence[Sequence[float]],
        intensity_lists: Optional[Sequence[Sequence[float]]],
        peak_type_lists: Optional[Sequence[Sequence[int]]],
        device: torch.device,
        dtype: torch.dtype,
    ):
        """Vectorized LUT tokenization and padding matching ``tokenize`` bit-for-bit."""
        n = len(mz_lists)
        if n == 0:
            return 0, None, None, None, None, None

        lens = [len(m) for m in mz_lists]
        total = sum(lens)
        if total == 0:
            return 0, None, None, None, None, None

        flat_mz = np.fromiter(itertools.chain.from_iterable(mz_lists), dtype=np.float64, count=total)
        in_range = (flat_mz >= self.min_mz) & (flat_mz <= self.max_mz)
        safe_mz = np.where(in_range, flat_mz, self.min_mz)
        raw_bins = ((safe_mz - self.min_mz) / self.bin_size).astype(np.int64)
        valid = in_range & (raw_bins >= 0) & (raw_bins < self.num_bins)

        val_pos = np.flatnonzero(valid)
        if val_pos.size == 0:
            return 0, None, None, None, None, None

        val_bins = raw_bins[val_pos]
        val_vidx = self._bin_lut[val_bins]
        in_vocab = val_vidx >= 0
        if not in_vocab.any():
            return 0, None, None, None, None, None

        val_pos = val_pos[in_vocab]
        val_bins = val_bins[in_vocab]
        val_vidx = val_vidx[in_vocab]

        row_ends = np.cumsum(lens, dtype=np.int64)
        val_rows = np.searchsorted(row_ends, val_pos, side="right")

        # Keep first occurrence of each (row, bin) while preserving peak order
        keys = val_rows * self.num_bins + val_bins
        _, first_idx = np.unique(keys, return_index=True)
        first_idx.sort()

        keep_pos = val_pos[first_idx]
        keep_rows = val_rows[first_idx]
        keep_vidx = val_vidx[first_idx]
        keep_mz = flat_mz[keep_pos]

        counts = np.bincount(keep_rows, minlength=n)
        starts = np.zeros(n, dtype=np.int64)
        if n > 1:
            np.cumsum(counts[:-1], out=starts[1:])
        col_idx = np.arange(keep_rows.size, dtype=np.int64) - np.repeat(starts, counts)

        max_tok = self.max_seq_len - 1
        if int(counts.max()) > max_tok:
            within = col_idx < max_tok
            keep_pos = keep_pos[within]
            keep_rows = keep_rows[within]
            keep_vidx = keep_vidx[within]
            keep_mz = keep_mz[within]
            col_idx = col_idx[within]
            counts = np.minimum(counts, max_tok)

        L = int(counts.max())
        if L == 0:
            return 0, None, None, None, None, None

        np_float = np.float32 if dtype == torch.float32 else np.float64
        idx_arr = np.zeros((n, L), dtype=np.int64)
        mz_arr = np.zeros((n, L), dtype=np_float)
        mask_arr = np.zeros((n, L), dtype=bool)
        idx_arr[keep_rows, col_idx] = keep_vidx
        mz_arr[keep_rows, col_idx] = keep_mz
        mask_arr[keep_rows, col_idx] = True

        idx = torch.from_numpy(idx_arr).to(device=device)
        mz = torch.from_numpy(mz_arr).to(device=device, dtype=dtype)
        mask = torch.from_numpy(mask_arr).to(device=device)

        need_inten = self.intensity_proj is not None and intensity_lists is not None
        need_ptype = self.peak_type_embedding is not None and peak_type_lists is not None
        inten = ptype = None
        if need_inten or need_ptype:
            row_starts = np.zeros(n, dtype=np.int64)
            if n > 1:
                row_starts[1:] = row_ends[:-1]
            local_j = (keep_pos - row_starts[keep_rows]).tolist()
            rows_list = keep_rows.tolist()

            if need_inten:
                inten_arr = np.zeros((n, L), dtype=np_float)
                inten_vals = np.fromiter(
                    (
                        float(row[j]) if (row := intensity_lists[r]) is not None and j < len(row) else 1.0
                        for r, j in zip(rows_list, local_j)
                    ),
                    dtype=np_float,
                    count=len(rows_list),
                )
                inten_arr[keep_rows, col_idx] = inten_vals
                inten = torch.from_numpy(inten_arr).to(device=device, dtype=dtype)

            if need_ptype:
                ptype_arr = np.zeros((n, L), dtype=np.int64)
                ptype_vals = np.fromiter(
                    (
                        (v if (v := int(row[j])) in (0, 1) else 0)
                        if (row := peak_type_lists[r]) is not None and j < len(row)
                        else 0
                        for r, j in zip(rows_list, local_j)
                    ),
                    dtype=np.int64,
                    count=len(rows_list),
                )
                ptype_arr[keep_rows, col_idx] = ptype_vals
                ptype = torch.from_numpy(ptype_arr).to(device=device)

        return L, idx, mz, inten, ptype, mask

    def forward(
        self,
        mz_lists: Sequence[Sequence[float]],
        intensity_lists: Optional[Sequence[Sequence[float]]] = None,
        peak_type_lists: Optional[Sequence[Sequence[int]]] = None,
    ):
        n = len(mz_lists)
        param = next(self.parameters())
        device, dtype = param.device, param.dtype
        L, idx, mz, inten, ptype, mask = self._pack_batch(
            mz_lists, intensity_lists, peak_type_lists, device, dtype
        )
        cls = self.cls_token.expand(n, -1, -1)
        if L > 0:
            emb = self.bin_embedding(idx) + sinusoidal_mz_encoding(mz, self.d_model, mask)
            if ptype is not None:
                emb = emb + self.peak_type_embedding(ptype)
            if inten is not None:
                emb = emb + self.intensity_proj(inten.unsqueeze(-1))
            x = torch.cat([cls, emb], dim=1)
            mask = torch.cat([torch.ones(n, 1, dtype=torch.bool, device=device), mask], dim=1)
        else:
            x = cls
            mask = torch.ones(n, 1, dtype=torch.bool, device=device)

        query = self.query_tokens.expand(n, -1, -1)
        for layer, cross_attn, norm in zip(self.transformer_encoder.layers, self.cross_attention_layers, self.cross_attn_norms):
            x = layer(x, src_key_padding_mask=~mask)
            if x.shape[1] > 1:
                attn, _ = cross_attn(query=query, key=x, value=x, key_padding_mask=~mask)
                query = norm(attn + query)

        combined = torch.cat([x[:, 0, :], query.squeeze(1)], dim=1)
        return self.output_layer_norm(self.output_projection(combined))


def _projection_head(embed_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(512, 1024), nn.ReLU(), nn.Dropout(dropout), nn.Linear(1024, embed_dim))


class QuadCoMS(nn.Module):
    """Four encoders, each followed by its own projection head into a shared L2-normalized space."""

    def __init__(
        self,
        vocabulary_merged: dict,
        vocabulary_single: dict,
        embed_dim: int = 512,
        temperature: float = 0.07,
        dropout: float = 0.1,
        d_model: int = 64,
        num_heads: int = 8,
    ):
        super().__init__()
        self.molecule_encoder = GraphEncoder()
        self.spectrum_encoder = SpectrumEncoder(vocabulary_merged, d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.spectrum_single_encoder = SpectrumEncoder(
            vocabulary_single, d_model=d_model, num_heads=num_heads, dropout=dropout,
            use_intensity=True, use_peak_type=True,
        )
        self.fps_encoder = FingerprintEncoder(dropout=dropout)
        self.molecule_projection = _projection_head(embed_dim, dropout)
        self.spectrum_projection = _projection_head(embed_dim, dropout)
        self.spectrum_single_projection = _projection_head(embed_dim, dropout)
        self.fps_projection = _projection_head(embed_dim, dropout)
        self.temperature = nn.Parameter(torch.ones([]) * temperature)

    def encode_molecule(self, graph_batch):
        return F.normalize(self.molecule_projection(self.molecule_encoder(graph_batch)), dim=-1)

    def encode_fingerprint(self, fingerprints):
        return F.normalize(self.fps_projection(self.fps_encoder(fingerprints)), dim=-1)

    def encode_merged(self, mz_lists):
        return F.normalize(self.spectrum_projection(self.spectrum_encoder(mz_lists)), dim=-1)

    def encode_single(self, mz_lists, intensity_lists, peak_type_lists):
        feats = self.spectrum_single_encoder(mz_lists, intensity_lists, peak_type_lists)
        return F.normalize(self.spectrum_single_projection(feats), dim=-1)

    def forward(self, graph_batch, fingerprints, merged_mz, single_mz, single_intensity, single_peak_type):
        return (
            self.encode_molecule(graph_batch),
            self.encode_fingerprint(fingerprints),
            self.encode_merged(merged_mz),
            self.encode_single(single_mz, single_intensity, single_peak_type),
        )

    def contrastive_loss(self, *embeddings: torch.Tensor) -> torch.Tensor:
        """Symmetric InfoNCE averaged over all pairs of views (six pairs for four views)."""
        labels = torch.arange(embeddings[0].shape[0], device=embeddings[0].device)
        losses = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                logits = embeddings[i] @ embeddings[j].T / self.temperature
                losses.append((F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2)
        return torch.stack(losses).mean()

    @classmethod
    def from_checkpoint(cls, checkpoint_path, vocabulary_merged, vocabulary_single, map_location="cpu", **kwargs):
        model = cls(vocabulary_merged, vocabulary_single, **kwargs)
        state = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        return model.eval()
