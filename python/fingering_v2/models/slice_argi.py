"""Slice-Level Asymmetric Role-Gated Dual-Hand Interaction (Slice-ARGI, adapted from PianoFlow §3.2.1).

Encodes `other_hand_notes` directly in the primary hand's D4 coordinate frame into onset-slice
tokens (requiring zero paired-hand batching and working identically whether the opposite hand
is labeled, unlabeled, or absent), runs a lightweight phrase-level opposite-hand BiLSTM, and
injects cross-hand context at the Slice bottleneck via:
  1. Asymmetric hand-role query embedding (`RH` vs `LH` melody/accompaniment roles).
  2. Time-windowed spatio-temporal relative geometry bias (`dt`, simultaneous sustain overlap,
     inter-hand pitch gap, and hand crossing).
  3. Framewise dynamic sigmoid gate `g_s = sigmoid(MLP([S, proximity]))` + zero-initialized
     output projection + hard `has_local_other` mask -> strictly zero residual on single-hand
     excerpts or dropped opposite hand (`drop_other_p`), preventing noise leakage.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from features import BLACK_SEMITONES, to_hand_frame_pos

OTHER_SLICE_DIM = 14


def encode_other_hand_slices(
    other_hand_notes: list | np.ndarray | None,
    primary_tick0: int,
    sec: float,
    hand_sign: int,
) -> dict[str, np.ndarray]:
    """Encode opposite-hand raw notes `[[tick, dur, midi], ...]` into D4-aligned onset slices."""
    if not other_hand_notes:
        return {
            "other_x": np.zeros((0, OTHER_SLICE_DIM), dtype=np.float32),
            "other_pos": np.zeros(0, dtype=np.float32),
            "other_min_pos": np.zeros(0, dtype=np.float32),
            "other_max_pos": np.zeros(0, dtype=np.float32),
            "other_t_sec": np.zeros(0, dtype=np.float32),
            "other_end_sec": np.zeros(0, dtype=np.float32),
        }
    arr = np.asarray(other_hand_notes, dtype=np.float64)
    if arr.ndim != 2 or len(arr) == 0:
        return {
            "other_x": np.zeros((0, OTHER_SLICE_DIM), dtype=np.float32),
            "other_pos": np.zeros(0, dtype=np.float32),
            "other_min_pos": np.zeros(0, dtype=np.float32),
            "other_max_pos": np.zeros(0, dtype=np.float32),
            "other_t_sec": np.zeros(0, dtype=np.float32),
            "other_end_sec": np.zeros(0, dtype=np.float32),
        }

    order = np.lexsort((arr[:, 2] * hand_sign, arr[:, 0]))
    notes = arr[order]
    ticks = notes[:, 0].astype(np.int64)
    dur_ticks = np.maximum(1, notes[:, 1].astype(np.int64))
    midis = notes[:, 2].astype(np.int64)

    t_sec = ((ticks - int(primary_tick0)) * float(sec)).astype(np.float32)
    dur_sec = np.maximum(0.05, dur_ticks.astype(np.float32) * np.float32(sec))
    end_sec = t_sec + dur_sec
    pos = to_hand_frame_pos(midis, int(hand_sign)).astype(np.float32)
    black = BLACK_SEMITONES[midis % 12]

    _, starts = np.unique(ticks, return_index=True)
    ends = np.append(starts[1:], len(ticks))
    counts = (ends - starts).astype(np.float32)
    M = len(starts)

    sl_mean_pos = np.add.reduceat(pos, starts) / counts
    sl_min_pos = np.minimum.reduceat(pos, starts)
    sl_max_pos = np.maximum.reduceat(pos, starts)
    sl_blk_frac = np.add.reduceat(black, starts) / counts
    sl_t = t_sec[starts]
    sl_end = np.maximum.reduceat(end_sec, starts)
    sl_dur = np.maximum(0.05, sl_end - sl_t)

    dp_prev = np.zeros(M, dtype=np.float32)
    dp_next = np.zeros(M, dtype=np.float32)
    dt_prev = np.zeros(M, dtype=np.float32)
    dt_next = np.zeros(M, dtype=np.float32)
    if M > 1:
        dp = np.diff(sl_mean_pos)
        dt = np.maximum(0.0, np.diff(sl_t))
        dp_prev[1:] = dp
        dp_next[:-1] = dp
        dt_prev[1:] = dt
        dt_next[:-1] = dt

    ox = np.zeros((M, OTHER_SLICE_DIM), dtype=np.float32)
    ox[:, 0] = np.clip(sl_mean_pos / 42.0, -2.0, 2.0)
    ox[:, 1] = np.clip(sl_min_pos / 42.0, -2.0, 2.0)
    ox[:, 2] = np.clip(sl_max_pos / 42.0, -2.0, 2.0)
    ox[:, 3] = np.clip((sl_max_pos - sl_min_pos) / 14.0, 0.0, 2.0)
    ox[:, 4] = np.minimum(counts, 5.0) / 5.0
    ox[:, 5] = (counts >= 2.0).astype(np.float32)
    ox[:, 6] = sl_blk_frac
    ox[:, 7] = np.minimum(1.0, sl_dur)
    ox[:, 8] = np.clip(dp_prev / 14.0, -2.0, 2.0)
    ox[:, 9] = np.clip(dp_next / 14.0, -2.0, 2.0)
    ox[:, 10] = np.minimum(1.0, dt_prev)
    ox[:, 11] = np.minimum(1.0, dt_next)
    ox[:, 12] = np.sign(dp_prev)
    ox[:, 13] = np.sign(dp_next)

    return {
        "other_x": ox,
        "other_pos": sl_mean_pos.astype(np.float32),
        "other_min_pos": sl_min_pos.astype(np.float32),
        "other_max_pos": sl_max_pos.astype(np.float32),
        "other_t_sec": sl_t.astype(np.float32),
        "other_end_sec": sl_end.astype(np.float32),
    }


def slice_other_hand_for_window(
    enc: dict,
    t_start: float,
    t_end: float,
    margin_sec: float = 1.5,
    max_slices: int = 384,
) -> dict[str, np.ndarray]:
    """Extract opposite-hand slices overlapping `[t_start - margin, t_end + margin]`."""
    ox = enc.get("other_x")
    if ox is None or len(ox) == 0:
        return encode_other_hand_slices(None, 0, 0.0, 1)
    ot = enc["other_t_sec"]
    oe = enc["other_end_sec"]
    m = (oe >= t_start - margin_sec) & (ot <= t_end + margin_sec)
    idxs = np.flatnonzero(m)
    if len(idxs) == 0:
        return encode_other_hand_slices(None, 0, 0.0, 1)
    if len(idxs) > max_slices:
        mid = len(idxs) // 2
        half = max_slices // 2
        idxs = idxs[mid - half : mid - half + max_slices]
    return {
        "other_x": ox[idxs],
        "other_pos": enc["other_pos"][idxs],
        "other_min_pos": enc["other_min_pos"][idxs],
        "other_max_pos": enc["other_max_pos"][idxs],
        "other_t_sec": ot[idxs],
        "other_end_sec": oe[idxs],
    }


class OtherHandSliceEncoder(nn.Module):
    """Lightweight phrase-level BiLSTM encoding opposite-hand onset slices into `d_slice`."""

    def __init__(self, d_slice: int, d_other: int = 128, dropout: float = 0.25):
        super().__init__()
        self.d_slice = int(d_slice)
        self.d_other = int(d_other)
        self.in_proj = nn.Sequential(
            nn.Linear(OTHER_SLICE_DIM, d_other),
            nn.LayerNorm(d_other),
            nn.SiLU(),
        )
        self.lstm = nn.LSTM(
            d_other,
            d_other // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.drop = nn.Dropout(dropout)
        self.out_proj = nn.Sequential(
            nn.Linear(d_other, d_slice),
            nn.LayerNorm(d_slice),
        )

    def forward(self, other_x: torch.Tensor, other_valid: torch.Tensor) -> torch.Tensor:
        B, Mo, _ = other_x.shape
        if Mo == 0:
            return other_x.new_zeros((B, 0, self.d_slice))
        h = self.in_proj(other_x)
        h_f = h.float()
        self.lstm.flatten_parameters()
        lens = other_valid.sum(dim=1).clamp_min(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(h_f, lens, batch_first=True, enforce_sorted=False)
        p_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(p_out, batch_first=True, total_length=Mo)
        h = h + self.drop(out.to(h.dtype))
        return self.out_proj(h) * other_valid.unsqueeze(-1).to(h.dtype)


class SliceARGIBlock(nn.Module):
    """Asymmetric Role-Gated Dual-Hand Cross-Attention at the Slice Bottleneck.

    Output projection is strictly zero-initialized and gated by `has_local_other * sigmoid(MLP(...))`
    so single-hand excerpts suffer zero perturbation while close/crossing/synchronized dual-hand
    passages receive dynamic phrase-aware opposite-hand coordination.
    """

    def __init__(
        self,
        d_slice: int,
        n_heads: int = 4,
        time_window_sec: float = 1.5,
        dropout: float = 0.25,
    ):
        super().__init__()
        assert d_slice % n_heads == 0
        self.d_slice = int(d_slice)
        self.n_heads = int(n_heads)
        self.head_dim = d_slice // n_heads
        self.time_window_sec = float(time_window_sec)

        # Asymmetric role identity (0=RH, 1=LH) injected on Query stream
        self.hand_id_emb = nn.Embedding(2, d_slice)
        self.q_norm = nn.LayerNorm(d_slice)
        self.kv_norm = nn.LayerNorm(d_slice)
        self.q_proj = nn.Linear(d_slice, d_slice, bias=False)
        self.kv_proj = nn.Linear(d_slice, d_slice * 2, bias=False)

        # 6-dim cross-hand spatio-temporal bias -> n_heads
        self.rel_bias = nn.Sequential(
            nn.Linear(6, n_heads * 2),
            nn.SiLU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        self.attn_drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(d_slice, d_slice)

        # Dynamic framewise role gate conditioned on [S, has_other, min_gap, is_close, is_cross]
        self.role_gate = nn.Sequential(
            nn.LayerNorm(d_slice + 4),
            nn.Linear(d_slice + 4, d_slice // 2),
            nn.SiLU(),
            nn.Linear(d_slice // 2, d_slice),
        )
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        S: torch.Tensor,
        sl_pos: torch.Tensor,
        sl_t: torch.Tensor,
        sl_valid: torch.Tensor,
        is_lh: torch.Tensor,
        S_other: torch.Tensor | None,
        other_pos: torch.Tensor | None,
        other_min_pos: torch.Tensor | None,
        other_max_pos: torch.Tensor | None,
        other_t: torch.Tensor | None,
        other_end: torch.Tensor | None,
        other_valid: torch.Tensor | None,
    ) -> torch.Tensor:
        if S_other is None or other_valid is None or S_other.shape[1] == 0:
            return torch.zeros_like(S)
        B, M, D = S.shape
        Mo = S_other.shape[1]

        # Local temporal window mask: (B, M, Mo)
        dt = other_t[:, None, :] - sl_t[:, :, None]  # (B, M, Mo)
        dt_abs = dt.abs()
        is_ovl = (other_t[:, None, :] <= sl_t[:, :, None] + 0.08) & (other_end[:, None, :] >= sl_t[:, :, None] - 0.08)
        allow = other_valid[:, None, :] & ((dt_abs <= self.time_window_sec) | is_ovl) & sl_valid[:, :, None]
        has_local = allow.any(dim=-1)  # (B, M)
        if not has_local.any():
            return torch.zeros_like(S)

        # Cross-hand spatio-temporal relative geometry (B, M, Mo, 6)
        dt_signed = torch.sign(dt) * torch.log1p(dt_abs)
        dp_mean = ((other_pos[:, None, :] - sl_pos[:, :, None]) / 14.0).clamp(-3.0, 3.0)
        # Gap between primary slice center and opposite slice pitch interval [o_min, o_max]
        gap_hi = F.relu(sl_pos[:, :, None] - other_max_pos[:, None, :])
        gap_lo = F.relu(other_min_pos[:, None, :] - sl_pos[:, :, None])
        min_gap = (torch.maximum(gap_hi, gap_lo) / 14.0).clamp(0.0, 3.0)
        is_cross = (other_pos[:, None, :] > sl_pos[:, :, None] + 2.0).to(S.dtype)

        rel = torch.stack(
            [
                dt_signed.to(S.dtype),
                (dt_abs.clamp(0.0, 2.0) / 2.0).to(S.dtype),
                is_ovl.to(S.dtype),
                dp_mean.to(S.dtype),
                min_gap.to(S.dtype),
                is_cross,
            ],
            dim=-1,
        )
        bias = self.rel_bias(rel).permute(0, 3, 1, 2)  # (B, H, M, Mo)

        q_in = self.q_norm(S) + self.hand_id_emb(is_lh.clamp(0, 1))[:, None, :].to(S.dtype)
        q = self.q_proj(q_in).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, M, Dh)
        kv = self.kv_proj(self.kv_norm(S_other)).view(B, Mo, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]  # (B, H, Mo, Dh)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) + bias
        # Prevent all-masked rows from producing NaN softmax
        safe_allow = allow.clone()
        safe_allow[~has_local, 0] = True
        scores = scores.masked_fill(~safe_allow.unsqueeze(1), -1e4)
        attn = self.attn_drop(F.softmax(scores.float(), dim=-1).to(S.dtype))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, M, D)
        msg = self.out_proj(ctx)

        # Per-slice proximity summary for dynamic role gate (focused on simultaneous/nearby opposite slices)
        near_mask = allow & ((dt_abs <= 0.35) | is_ovl)
        eff_mask = torch.where(near_mask.any(dim=-1, keepdim=True), near_mask, allow)
        min_gap_m = min_gap.masked_fill(~eff_mask, 3.0).amin(dim=-1)
        min_gap_m = torch.where(has_local, min_gap_m, torch.full_like(min_gap_m, 3.0))
        is_close_m = (has_local & (min_gap_m < (8.0 / 14.0))).to(S.dtype)  # < 4 white keys
        is_cross_m = ((is_cross > 0.5) & eff_mask).any(dim=-1).to(S.dtype)
        has_f = has_local.to(S.dtype)
        prox = torch.stack([has_f, min_gap_m.to(S.dtype), is_close_m, is_cross_m], dim=-1)  # (B, M, 4)

        g = torch.sigmoid(self.role_gate(torch.cat([S, prox], dim=-1)))
        return has_f.unsqueeze(-1) * g * msg
