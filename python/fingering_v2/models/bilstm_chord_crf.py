"""Family A: Residual BiLSTM + Top-Layer Intra-Chord/Local Attention + Unified 25-dim CRF."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .heads import DropPath, LockedDropout, UnifiedCRFHeads


class SliceAndLocalAttention(nn.Module):
    """Attention restricted to same onset slice OR within a +-window local phrase window."""

    def __init__(self, d_model: int, n_heads: int = 8, window: int = 32, dropout: float = 0.25):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = int(window)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.bias_mlp = nn.Sequential(
            nn.Linear(3, n_heads * 2),
            nn.GELU(),
            nn.Linear(n_heads * 2, n_heads),
        )

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        slice_ids: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        idx = torch.arange(T, device=x.device)
        same_slice = slice_ids[:, None, :] == slice_ids[:, :, None]
        local_win = (idx[None, :] - idx[:, None]).abs() <= self.window
        allow = (same_slice | local_win.unsqueeze(0)) & valid_mask[:, None, :]

        dp = (pos[:, None, :] - pos[:, :, None]) / 14.0
        rel = torch.stack([dp, dp.abs(), same_slice.to(x.dtype)], dim=-1).to(x.dtype)
        bias = self.bias_mlp(rel).permute(0, 3, 1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) + bias
        scores = scores.masked_fill(~allow.unsqueeze(1), -1e4)
        probs = self.drop(F.softmax(scores.float(), dim=-1).to(x.dtype))
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.out(out)


class BiLSTMBlock(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.30, drop_path: float = 0.10):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.lstm = nn.LSTM(d_model, d_model // 2, batch_first=True, bidirectional=True)
        self.drop = LockedDropout(dropout)
        self.drop_path = DropPath(drop_path)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        lengths: torch.Tensor | None = None,
        all_valid: bool = False,
    ) -> torch.Tensor:
        h_in = self.norm(x).float()
        self.lstm.flatten_parameters()
        if all_valid:
            lstm_out, _ = self.lstm(h_in)
        else:
            if lengths is None:
                lengths = valid_mask.sum(dim=1).clamp_min(1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                h_in, lengths, batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.lstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=x.shape[1]
            )
        return x + self.drop_path(self.drop(lstm_out.to(x.dtype)))


class BiLSTMChordCRF(nn.Module):
    def __init__(
        self,
        in_dim: int,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 8,
        dropout: float = 0.35,
        drop_path: float = 0.08,
        local_window: int = 32,
        crf_order: int = 1,
        use_top_attn: bool = False,
        use_head_norm: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_top_attn = bool(use_top_attn)
        self.crf_order = int(crf_order)
        self.use_head_norm = bool(use_head_norm)
        if self.use_top_attn:
            self.repr_dim = d_model
            self.in_proj = nn.Sequential(
                nn.Linear(in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                LockedDropout(min(0.20, dropout * 0.6)),
            )
            dp_rates = [drop_path * i / max(1, n_layers - 1) for i in range(n_layers)]
            self.blocks = nn.ModuleList(
                [BiLSTMBlock(d_model, dropout=dropout, drop_path=dp_rates[i]) for i in range(n_layers)]
            )
            self.top_norm = nn.LayerNorm(d_model)
            self.top_attn = SliceAndLocalAttention(d_model, n_heads=n_heads, window=local_window, dropout=dropout * 0.7)
            self.top_drop = DropPath(drop_path)
            self.heads = UnifiedCRFHeads(
                d_model,
                dropout=dropout,
                crf_order=self.crf_order,
                use_locked_dropout=True,
                use_head_norm=True,
            )
        else:
            self.repr_dim = d_model * 2
            self.lstm = nn.LSTM(
                in_dim,
                d_model,
                num_layers=n_layers,
                batch_first=True,
                bidirectional=True,
                dropout=(dropout if n_layers > 1 else 0.0),
            )
            self.heads = UnifiedCRFHeads(
                self.repr_dim,
                dropout=dropout,
                crf_order=self.crf_order,
                use_locked_dropout=False,
                use_head_norm=self.use_head_norm,
            )

    def encode(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        slice_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        lengths: torch.Tensor | None = None,
        all_valid: bool | None = None,
    ) -> torch.Tensor:
        if all_valid is None:
            all_valid = bool(valid_mask.all().item())
        if not all_valid and lengths is None:
            lengths = valid_mask.sum(dim=1).clamp_min(1).cpu()
        if self.use_top_attn:
            h = self.in_proj(x)
            for blk in self.blocks:
                h = blk(h, valid_mask, lengths=lengths, all_valid=all_valid)
            h = h + self.top_drop(self.top_attn(self.top_norm(h), pos, slice_ids, valid_mask))
            return h

        h_in = x.float()
        self.lstm.flatten_parameters()
        if all_valid:
            lstm_out, _ = self.lstm(h_in)
        else:
            packed = nn.utils.rnn.pack_padded_sequence(
                h_in, lengths, batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.lstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=x.shape[1]
            )
        return lstm_out.to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        midis: torch.Tensor,
        t_sec: torch.Tensor,
        slice_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        dur_sec: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        all_valid: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(x, pos, slice_ids, valid_mask, lengths=lengths, all_valid=all_valid)
        crf_logits = self.heads.forward_crf(h)
        return h, crf_logits


class SliceContextGate(nn.Module):
    """Inject a chord-only leave-one-out same-onset context residual.

    Notes in one onset slice are contiguous by construction.  Leave-one-out
    segment aggregation gives every chord note the mean of its *partner* notes
    without materialising a ``T x T`` attention matrix.  Single-note slices
    (``count == 1``) are strictly masked to zero so monophonic passages remain
    exact-invariant, and zero-initialising the output projection guarantees an
    exact identity at step 0 while providing full-strength step-1 gradients.
    """

    def __init__(self, repr_dim: int, dropout: float = 0.25):
        super().__init__()
        self.repr_dim = int(repr_dim)
        self.norm_h = nn.LayerNorm(self.repr_dim)
        self.norm_other = nn.LayerNorm(self.repr_dim)
        mid = max(64, self.repr_dim // 4)
        self.mlp = nn.Sequential(
            nn.Linear(self.repr_dim * 3, mid),
            nn.SiLU(),
            nn.Dropout(min(0.25, float(dropout))),
            nn.Linear(mid, self.repr_dim),
        )
        # Exact identity at construction without a zero-scalar gradient saddle.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    @staticmethod
    def _segment_other_mean(
        h: torch.Tensor, slice_ids: torch.Tensor, valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (leave-one-out partner mean [B, T, D], is_chord_mask [B, T, 1])."""
        B, T, D = h.shape
        sid = (slice_ids - slice_ids[:, :1]).clamp_min(0).clamp_max(T - 1)
        batch_offsets = torch.arange(B, device=h.device, dtype=torch.long)[:, None] * T
        flat_idx = (sid + batch_offsets).reshape(-1)
        flat_valid = valid_mask.reshape(-1)
        flat_valid_f = flat_valid.to(h.dtype)
        flat_h = h.reshape(B * T, D)
        masked_h = flat_h * flat_valid_f[:, None]

        sums = h.new_zeros((B * T, D))
        sums.scatter_add_(0, flat_idx.unsqueeze(-1).expand(-1, D), masked_h)
        counts = h.new_zeros(B * T)
        counts.scatter_add_(0, flat_idx, flat_valid_f)

        c_note = counts.index_select(0, flat_idx)
        s_note = sums.index_select(0, flat_idx)
        is_chord = ((c_note > 1.5) & flat_valid).to(h.dtype).view(B, T, 1)
        other_mean = ((s_note - masked_h) / (c_note - 1.0).clamp_min(1.0)[:, None]).view(B, T, D)
        return other_mean, is_chord

    def forward(self, h: torch.Tensor, slice_ids: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        other_mean, is_chord = self._segment_other_mean(h, slice_ids, valid_mask)
        h_n = self.norm_h(h)
        o_n = self.norm_other(other_mean)
        feat = torch.cat([h_n, o_n, h_n - o_n], dim=-1)
        return self.mlp(feat) * is_chord


class SliceContextBiLSTMCRF(BiLSTMChordCRF):
    """BiLSTM CRF with an explicit chord-only same-onset context residual.

    This is a separate adapter so existing ``bilstm`` checkpoints and their
    ONNX export path remain unchanged.  It uses the same forward interface and
    can be trained or fine-tuned through the regular model factory.
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 8,
        dropout: float = 0.35,
        drop_path: float = 0.08,
        local_window: int = 32,
        crf_order: int = 1,
        use_head_norm: bool = True,
    ):
        super().__init__(
            in_dim=in_dim,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
            drop_path=drop_path,
            local_window=local_window,
            crf_order=crf_order,
            use_top_attn=False,
            use_head_norm=use_head_norm,
        )
        self.slice_context = SliceContextGate(self.repr_dim, dropout=dropout)

    def encode(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        slice_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        lengths: torch.Tensor | None = None,
        all_valid: bool | None = None,
    ) -> torch.Tensor:
        h = super().encode(x, pos, slice_ids, valid_mask, lengths=lengths, all_valid=all_valid)
        return h + self.slice_context(h, slice_ids, valid_mask)
