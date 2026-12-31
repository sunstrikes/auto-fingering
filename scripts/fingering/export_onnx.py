"""Export V2.9 PyTorch fingering ensemble checkpoints to optimized ONNX Runtime models.

Produces:
- `<output_dir>/<stem>.onnx` (or `.int8.onnx`): backbone + unified CRF logits head.
  - BiLSTM (without top attention): pure dynamic `(B, T, in_dim) -> (h, crf_logits)`.
  - Conformer (with local_window > 0): exact O(T * 3W) tiled local attention using dense
    BLAS GEMMs, shared RoPE cos/sin across layers, and B=1 relative bias broadcasting
    (mathematically identical to dense attention up to ~1e-5 FP32 precision when every
    onset chord has <= local_window + 1 notes).
- `<output_dir>/<stem>.pair.onnx`: auxiliary pairwise MLP head (`h_u, h_v, rel -> pair_logits`).
- `<output_dir>/manifest.json`: ONNX ensemble manifest with source manifest SHA-256 tracking.

Usage:
  python3 scripts/fingering/export_onnx.py --model-dir models/local-service
  python3 scripts/fingering/export_onnx.py --model-dir models/local-service --quantize int8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tarfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
V2_PY_DIR = ROOT / "python" / "fingering_v2"
if sys.path[:1] != [str(V2_PY_DIR)]:
    sys.path = [p for p in sys.path if p != str(V2_PY_DIR)]
    sys.path.insert(0, str(V2_PY_DIR))

from crf_np import extract_held_edges_np  # noqa: E402
from models.bilstm_chord_crf import BiLSTMChordCRF, SliceContextBiLSTMCRF  # noqa: E402
from models.conformer_crf import ConformerCRF, _apply_rope, compute_rel_attn_input  # noqa: E402
from models.dual_hand_physics_refiner import DualHandPhysicsRefiner  # noqa: E402
from models.v4_architectures import (  # noqa: E402
    HierarchicalSliceNoteNet,
    HybridConformerGraph,
    PhysicsSliceBiLSTM,
    PolyGraphBiLSTM,
    V4FingeringBase,
)
from predict_eval import load_any_checkpoint  # noqa: E402


class BiLSTMOnnxWrapper(nn.Module):
    """Export wrapper for standard BiLSTMChordCRF (use_top_attn=False)."""

    def __init__(self, model: BiLSTMChordCRF):
        super().__init__()
        self.lstm = model.lstm
        self.heads = model.heads

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.lstm(x)
        crf_logits = self.heads.forward_crf(h)
        return h, crf_logits


class SliceContextBiLSTMOnnxWrapper(nn.Module):
    """Export wrapper for SliceContextBiLSTMCRF (takes x [B, T, in_dim] and slice_ids [1, T])."""

    def __init__(self, model: SliceContextBiLSTMCRF):
        super().__init__()
        self.lstm = model.lstm
        self.slice_context = model.slice_context
        self.heads = model.heads

    def forward(self, x: torch.Tensor, slice_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        h, _ = self.lstm(x)
        sl = slice_ids.expand(B, T)
        valid = torch.ones((B, T), dtype=torch.bool, device=x.device)
        h = h + self.slice_context(h, sl, valid)
        crf_logits = self.heads.forward_crf(h)
        return h, crf_logits


class BiLSTMTopAttnOnnxWrapper(nn.Module):
    """Export wrapper for BiLSTMChordCRF with top-layer SliceAndLocalAttention."""

    def __init__(self, model: BiLSTMChordCRF):
        super().__init__()
        self.in_proj = model.in_proj
        self.blocks = model.blocks
        self.top_norm = model.top_norm
        self.top_attn = model.top_attn
        self.heads = model.heads

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        slice_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        h = self.in_proj(x)
        for blk in self.blocks:
            lstm_out, _ = blk.lstm(blk.norm(h))
            h = h + lstm_out

        attn = self.top_attn
        hx = self.top_norm(h)
        qkv = attn.qkv(hx).reshape(B, T, 3, attn.n_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        idx = torch.arange(T, device=x.device)
        same_slice = slice_ids[:, None, :] == slice_ids[:, :, None]
        local_win = (idx[None, :] - idx[:, None]).abs() <= attn.window
        allow = same_slice | local_win.unsqueeze(0)
        dp = (pos[:, None, :] - pos[:, :, None]) / 14.0
        rel = torch.stack([dp, dp.abs(), same_slice.to(h.dtype)], dim=-1)
        bias = attn.bias_mlp(rel).permute(0, 3, 1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.head_dim)) + bias
        scores = torch.where(allow.unsqueeze(1), scores, torch.tensor(-1e4, dtype=h.dtype, device=x.device))
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).reshape(B, T, D)
        h = h + attn.out(out)
        crf_logits = self.heads.forward_crf(h)
        return h, crf_logits


class TiledConformerOnnxWrapper(nn.Module):
    """Exact O(T * 3W) tiled/chunked local-attention Conformer for fast CPU/CoreML ONNX inference.

    Shares RoPE cos/sin, chunk indices, and B=1 relative bias inputs across all layers,
    converting O(T^2) attention into cache-friendly batched BLAS GEMMs of tile size (W, 3W).
    Mathematically identical to dense ConformerCRF whenever every onset slice has <= W + 1 notes.
    """

    def __init__(self, model: ConformerCRF):
        super().__init__()
        self.in_proj = model.in_proj
        self.blocks = model.blocks
        self.heads = model.heads
        self.local_window = int(model.blocks[0].attn.local_window)
        self.head_dim = int(model.blocks[0].attn.head_dim)
        self.register_buffer("inv_freq", model.blocks[0].attn.inv_freq.clone())
        W = self.local_window
        qi = torch.arange(W, dtype=torch.long).unsqueeze(1)
        kj = torch.arange(3 * W, dtype=torch.long).unsqueeze(0)
        self.register_buffer("tile_band_mask", ((kj - W) - qi).abs() <= W)
        self.register_buffer("kv_offsets", torch.arange(3 * W, dtype=torch.long))
        self.register_buffer("q_offsets", torch.arange(W, dtype=torch.long))
        self.register_buffer("mask_val", torch.tensor(-1e4, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        t_sec: torch.Tensor,
        slice_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        W = self.local_window
        h = self.in_proj(x)

        # Shared RoPE cos/sin across all layers
        idx = torch.arange(T, device=x.device, dtype=self.inv_freq.dtype)
        freqs = idx.unsqueeze(1) * self.inv_freq.unsqueeze(0)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos()[None, None, :, :]
        sin = emb.sin()[None, None, :, :]

        # Pad T to a multiple of W -> M chunks, T_pad = M * W
        rem = T % W
        pad_r = (W - rem) % W
        T_pad = T + pad_r
        M = T_pad // W

        chunk_starts = torch.arange(M, device=x.device, dtype=torch.long) * W
        kv_pad_idx = chunk_starts.unsqueeze(1) + self.kv_offsets.unsqueeze(0)  # (M, 3W)
        raw_j = kv_pad_idx - W
        j_valid = (raw_j >= 0) & (raw_j < T)
        j_clamped = raw_j.clamp(0, T - 1)

        raw_i = chunk_starts.unsqueeze(1) + self.q_offsets.unsqueeze(0)
        i_clamped = raw_i.clamp(0, T - 1)

        allow_tile = (self.tile_band_mask.unsqueeze(0) & j_valid.unsqueeze(1)).unsqueeze(0).unsqueeze(0)

        # Shared B=1 relative features across all layers & both TTA halves
        pos_1d = pos[0]
        t_1d = t_sec[0]
        sl_1d = slice_ids[0]
        dp = (pos_1d[j_clamped].unsqueeze(1) - pos_1d[i_clamped].unsqueeze(2)) / 14.0
        dt = t_1d[j_clamped].unsqueeze(1) - t_1d[i_clamped].unsqueeze(2)
        dt_feat = torch.sign(dt) * torch.log1p(dt.abs())
        same_sl = (sl_1d[j_clamped].unsqueeze(1) == sl_1d[i_clamped].unsqueeze(2)).to(h.dtype)
        rel_in = torch.stack([dp, dp.abs(), dt_feat, same_sl], dim=-1)  # (M, W, 3W, 4)

        mask_val = self.mask_val.to(h.dtype)

        for blk in self.blocks:
            h = h + 0.5 * blk.ffn1(blk.norm1(h))

            hx = blk.norm_attn(h)
            attn = blk.attn
            qkv = attn.qkv(hx).reshape(B, T, 3, attn.n_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            q, k = _apply_rope(q, k, cos, sin)

            q_blk = F.pad(q, (0, 0, 0, pad_r)).reshape(B, attn.n_heads, M, W, attn.head_dim)
            k_pad = F.pad(k, (0, 0, W, W + pad_r))
            v_pad = F.pad(v, (0, 0, W, W + pad_r))
            k_blk = k_pad[:, :, kv_pad_idx, :]
            v_blk = v_pad[:, :, kv_pad_idx, :]

            scores = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * (1.0 / math.sqrt(attn.head_dim))
            bias = attn.rel_bias(rel_in).permute(3, 0, 1, 2).unsqueeze(0)
            scores = torch.where(allow_tile, scores + bias, mask_val)
            probs = F.softmax(scores, dim=-1)
            out_blk = torch.matmul(probs, v_blk)
            out = out_blk.reshape(B, attn.n_heads, T_pad, attn.head_dim)[:, :, :T, :]
            out = out.transpose(1, 2).reshape(B, T, -1)
            h = h + attn.out(out)

            c = blk.conv_pw1(blk.norm_conv(h))
            a, b = c.chunk(2, dim=-1)
            c = a * torch.sigmoid(b)
            c = blk.conv_dw(c.transpose(1, 2))
            c = F.silu(blk.conv_norm(c)).transpose(1, 2)
            c = blk.conv_pw2(c)
            h = h + c

            h = h + 0.5 * blk.ffn2(blk.norm2(h))
            h = blk.final_norm(h)

        crf_logits = self.heads.forward_crf(h)
        return h, crf_logits


class DenseConformerOnnxWrapper(nn.Module):
    """Optimized dense Conformer export for global-attention configs (local_window == 0)."""

    def __init__(self, model: ConformerCRF):
        super().__init__()
        self.in_proj = model.in_proj
        self.blocks = model.blocks
        self.heads = model.heads
        self.register_buffer("inv_freq", model.blocks[0].attn.inv_freq.clone())

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        t_sec: torch.Tensor,
        slice_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        h = self.in_proj(x)
        idx = torch.arange(T, device=x.device, dtype=self.inv_freq.dtype)
        freqs = idx.unsqueeze(1) * self.inv_freq.unsqueeze(0)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos()[None, None, :, :]
        sin = emb.sin()[None, None, :, :]

        dp = (pos[:, None, :] - pos[:, :, None]) / 14.0
        dt = t_sec[:, None, :] - t_sec[:, :, None]
        dt_feat = torch.sign(dt) * torch.log1p(dt.abs())
        same_sl = (slice_ids[:, None, :] == slice_ids[:, :, None]).to(h.dtype)
        rel_in = torch.stack([dp, dp.abs(), dt_feat, same_sl], dim=-1)

        for blk in self.blocks:
            h = h + 0.5 * blk.ffn1(blk.norm1(h))
            hx = blk.norm_attn(h)
            attn = blk.attn
            qkv = attn.qkv(hx).reshape(B, T, 3, attn.n_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            q, k = _apply_rope(q, k, cos, sin)
            bias = attn.rel_bias(rel_in).permute(0, 3, 1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.head_dim)) + bias
            probs = F.softmax(scores, dim=-1)
            out = torch.matmul(probs, v).transpose(1, 2).reshape(B, T, -1)
            h = h + attn.out(out)

            c = blk.conv_pw1(blk.norm_conv(h))
            a, b = c.chunk(2, dim=-1)
            c = a * torch.sigmoid(b)
            c = blk.conv_dw(c.transpose(1, 2))
            c = F.silu(blk.conv_norm(c)).transpose(1, 2)
            c = blk.conv_pw2(c)
            h = h + c

            h = h + 0.5 * blk.ffn2(blk.norm2(h))
            h = blk.final_norm(h)

        crf_logits = self.heads.forward_crf(h)
        return h, crf_logits


class PairHeadOnnxWrapper(nn.Module):
    """Export wrapper for UnifiedCRFHeads.score_pairs."""

    def __init__(self, heads: nn.Module):
        super().__init__()
        self.pair = heads.pair

    def forward(self, h_u: torch.Tensor, h_v: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([h_u, h_v, h_u * h_v, rel], dim=-1)
        return self.pair(feat)


# =============================================================================
# V4 3D-MuJoCo Physics + Polyphonic Graph / Hierarchical ONNX Export Wrappers
# =============================================================================
def _compute_step_transition_physics_onnx(
    engine: nn.Module,
    pos: torch.Tensor,
    midis: torch.Tensor,
    black: torch.Tensor,
    t_sec: torch.Tensor,
    dur_sec: torch.Tensor,
    slice_ids: torch.Tensor,
    anatomy_vec: torch.Tensor | None = None,
) -> torch.Tensor:
    """ONNX-safe dynamic-T >= 1 equivalent of `BiomechanicalPhysicsEngine.compute_step_transition_physics`."""
    T = pos.shape[1]
    idx = torch.arange(T, device=pos.device, dtype=torch.long)
    prev_i = (idx - 1).clamp_min(0)
    has_prev = (idx > 0).to(pos.dtype)
    same_sl = slice_ids[:, idx] == slice_ids[:, prev_i]
    step_phys = engine.compute_pair_physics(
        pos[:, prev_i],
        pos[:, idx],
        midis[:, prev_i],
        midis[:, idx],
        black[:, prev_i],
        black[:, idx],
        t_sec[:, prev_i],
        t_sec[:, idx],
        dur_u=dur_sec[:, prev_i],
        same_slice_mask=same_sl,
        anatomy_vec=anatomy_vec,
    )
    return step_phys * has_prev[None, :, None, None]


def _compute_trigram_physics_onnx(
    engine: nn.Module,
    pos: torch.Tensor,
    midis: torch.Tensor,
    black: torch.Tensor,
    t_sec: torch.Tensor,
    slice_ids: torch.Tensor,
    include_chord: bool = False,
    anatomy_vec: torch.Tensor | None = None,
    include_ulnar_osc: bool = False,
) -> torch.Tensor:
    """ONNX-safe dynamic-T >= 1 equivalent of `BiomechanicalPhysicsEngine.compute_trigram_physics`."""
    T = pos.shape[1]
    idx = torch.arange(T, device=pos.device, dtype=torch.long)
    i0 = (idx - 2).clamp_min(0)
    i1 = (idx - 1).clamp_min(0)
    i2 = idx
    v3 = (idx >= 2).unsqueeze(0)
    seq3 = (
        v3
        & (slice_ids[:, i2] > slice_ids[:, i1])
        & (slice_ids[:, i1] > slice_ids[:, i0])
    ).to(pos.dtype)

    b_idx = (black > 0.5).long()
    sw_x_tbl = (engine.single_wrist_rel[:, :, 0] / (23.5 / 1000.0)).T.contiguous()
    sw_y_tbl = ((engine.single_wrist_rel[:, :, 1] - 0.24) / 0.05).T.contiguous()

    wx_abs = (pos * 0.5).unsqueeze(-1) + sw_x_tbl[b_idx]  # (B, T, 5)
    wy_n = sw_y_tbl[b_idx]

    wx0 = wx_abs[:, i0][:, :, engine.fa3_125]
    wx1 = wx_abs[:, i1][:, :, engine.fb3_125]
    wx2 = wx_abs[:, i2][:, :, engine.fc3_125]
    wy0 = wy_n[:, i0][:, :, engine.fa3_125]
    wy1 = wy_n[:, i1][:, :, engine.fb3_125]
    wy2 = wy_n[:, i2][:, :, engine.fc3_125]

    dt1 = (t_sec[:, i1] - t_sec[:, i0]).clamp_min(0.05).unsqueeze(-1)
    dt2 = (t_sec[:, i2] - t_sec[:, i1]).clamp_min(0.05).unsqueeze(-1)
    dt_avg = 0.5 * (dt1 + dt2)

    acc_x = (wx2 - 2.0 * wx1 + wx0).abs().clamp(0.0, 10.0) / 4.0
    acc_y = (wy2 - 2.0 * wy1 + wy0).abs().clamp(0.0, 4.0) / 2.0
    v1 = (wx1 - wx0) / (dt1 + 0.08)
    v2 = (wx2 - wx1) / (dt2 + 0.08)
    dyn_acc = ((v2 - v1).abs() / (dt_avg + 0.12) / 30.0).clamp(0.0, 4.0)

    dp1 = (pos[:, i1] - pos[:, i0]).unsqueeze(-1)
    dp2 = (pos[:, i2] - pos[:, i1]).unsqueeze(-1)
    m0, m1, m2 = midis[:, i0].unsqueeze(-1), midis[:, i1].unsqueeze(-1), midis[:, i2].unsqueeze(-1)

    p_up = (dp1 > 0.1) & (dp2 > 0.1) & (dp1 <= 5.0) & (dp2 <= 5.0)
    p_dn = (dp1 < -0.1) & (dp2 < -0.1) & (dp1 >= -5.0) & (dp2 >= -5.0)
    p_mono = (p_up | p_dn).to(pos.dtype)

    smooth_scale = (
        p_up.to(pos.dtype) * engine.trig_mono_up_125.view(1, 1, 125)
        + p_dn.to(pos.dtype) * engine.trig_mono_dn_125.view(1, 1, 125)
    )
    zigzag_pen = p_mono * (
        engine.trig_zigzag_125.view(1, 1, 125) + 0.5 * engine.trig_ac_eq_125.view(1, 1, 125)
    )
    is_alberti = ((m2 == m0) & (m1 != m0) & ((dt1 + dt2) < 1.2)).to(pos.dtype)
    alberti_consist = is_alberti * engine.trig_ac_eq_125.view(1, 1, 125)
    is_rep3 = ((m0 == m1) & (m1 == m2) & (dt1 < 0.35) & (dt2 < 0.35)).to(pos.dtype)
    rep3_rot = is_rep3 * engine.trig_rep_rot_125.view(1, 1, 125)

    base_feats = [
        acc_x * seq3[:, :, None],
        acc_y * seq3[:, :, None],
        dyn_acc * seq3[:, :, None],
        smooth_scale * seq3[:, :, None],
        zigzag_pen * seq3[:, :, None],
        alberti_consist * seq3[:, :, None],
        rep3_rot * seq3[:, :, None],
    ]
    if include_chord:
        c_in = (v3 & (slice_ids[:, i1] == slice_ids[:, i0]) & (slice_ids[:, i2] > slice_ids[:, i1])).to(pos.dtype)
        c_out = (v3 & (slice_ids[:, i1] > slice_ids[:, i0]) & (slice_ids[:, i2] == slice_ids[:, i1])).to(pos.dtype)
        ab_inc = engine.trig_ab_inc_125.view(1, 1, 125)
        bc_inc = engine.trig_bc_inc_125.view(1, 1, 125)
        coh_in = c_in.unsqueeze(-1) * ab_inc * ((wx1 - wx0).abs() / 4.0).clamp(0.0, 4.0)
        coh_out = c_out.unsqueeze(-1) * bc_inc * ((wx2 - wx1).abs() / 4.0).clamp(0.0, 4.0)
        w_prev_mid = 0.5 * (wx0 + wx1)
        w_curr_mid = 0.5 * (wx1 + wx2)
        shift_in = c_in.unsqueeze(-1) * ab_inc * ((wx2 - w_prev_mid).abs() / (dt2 + 0.08) / 15.0).clamp(0.0, 4.0)
        shift_out = c_out.unsqueeze(-1) * bc_inc * ((w_curr_mid - wx0).abs() / (dt1 + 0.08) / 15.0).clamp(0.0, 4.0)
        dp02 = (pos[:, i2] - pos[:, i0]).abs().unsqueeze(-1)
        is_step_voice = (dp02 <= 6.0).to(pos.dtype)
        voice_smooth = (c_in.unsqueeze(-1) * ab_inc + c_out.unsqueeze(-1) * bc_inc) * is_step_voice * (
            (wx2 - wx0).abs() / 4.0
        ).clamp(0.0, 4.0)
        base_feats.extend([coh_in + coh_out, shift_in + shift_out, voice_smooth])

    if include_ulnar_osc:
        if anatomy_vec is not None:
            av = anatomy_vec.float()
            s34 = (1.0 - av[:, 1].clamp(0.0, 1.0)).view(-1, 1, 1)
            s45 = (1.0 - av[:, 2].clamp(0.0, 1.0)).view(-1, 1, 1)
            s35 = 0.6 * s34 + 0.4 * s45
            dt_win = (t_sec[:, i2] - t_sec[:, i0]).clamp_min(0.05).unsqueeze(-1)
            osc_decay = F.relu((0.70 - dt_win) / 0.70) / (dt_win + 0.12)
            roll_decay = F.relu((0.32 - dt_win) / 0.32)
            ulnar_osc = (
                (
                    0.65 * s34 * engine.trig_osc34_125.view(1, 1, 125)
                    + 0.50 * s45 * engine.trig_osc45_125.view(1, 1, 125)
                )
                * osc_decay
                + 0.25 * s35 * engine.trig_roll345_125.view(1, 1, 125) * roll_decay
            ).clamp(0.0, 6.0) * seq3[:, :, None]
        else:
            ulnar_osc = torch.zeros_like(acc_x)
        base_feats.append(ulnar_osc)

    return torch.stack(base_feats, dim=-1)


def _intra_chord_attn_onnx(
    mod: nn.Module,
    h: torch.Tensor,
    pos: torch.Tensor,
    black: torch.Tensor,
    slice_ids: torch.Tensor,
) -> torch.Tensor:
    """ONNX-safe IntraChordEdgeAttention (explicit 2r+1 slice stack instead of unfold)."""
    B, T, D = h.shape
    r = mod.radius
    k_win_sz = mod.k_win
    hn = mod.norm(h)
    qkv = mod.qkv(hn).reshape(B, T, 3, mod.n_heads, mod.head_dim)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

    k_pad = F.pad(k, (0, 0, 0, 0, r, r))
    v_pad = F.pad(v, (0, 0, 0, 0, r, r))
    sid_pad = F.pad(slice_ids, (r, r), value=-999999)
    pos_pad = F.pad(pos, (r, r), value=0.0)
    blk_pad = F.pad(black, (r, r), value=0.0)

    k_win = torch.stack([k_pad[:, o : o + T] for o in range(k_win_sz)], dim=2)
    v_win = torch.stack([v_pad[:, o : o + T] for o in range(k_win_sz)], dim=2)
    sid_win = torch.stack([sid_pad[:, o : o + T] for o in range(k_win_sz)], dim=2)
    pos_win = torch.stack([pos_pad[:, o : o + T] for o in range(k_win_sz)], dim=2)
    blk_win = torch.stack([blk_pad[:, o : o + T] for o in range(k_win_sz)], dim=2)

    same_sl = sid_win == slice_ids.unsqueeze(-1)
    is_chord = (same_sl.to(torch.int64).sum(dim=-1, keepdim=True) > 1).to(h.dtype)

    dp = (pos_win - pos.unsqueeze(-1)) / 14.0
    deltas = torch.arange(-r, r + 1, device=h.device, dtype=h.dtype).view(1, 1, k_win_sz)
    is_self = (deltas == 0.0).to(h.dtype).expand(B, T, k_win_sz)
    ef = torch.stack(
        [
            dp.to(h.dtype),
            dp.abs().to(h.dtype),
            black.unsqueeze(-1).expand_as(blk_win).to(h.dtype),
            blk_win.to(h.dtype),
            (deltas / 4.0).expand(B, T, k_win_sz),
            is_self,
        ],
        dim=-1,
    )
    bias = mod.edge_bias(ef)
    scores = (q.unsqueeze(2) * k_win).sum(dim=-1) * (1.0 / math.sqrt(mod.head_dim)) + bias
    scores = torch.where(same_sl.unsqueeze(-1), scores, torch.tensor(-1e4, dtype=h.dtype, device=h.device))
    attn = F.softmax(scores, dim=2)
    out = (attn.unsqueeze(-1) * v_win).sum(dim=2).reshape(B, T, D)
    return mod.out(out) * is_chord


def _sparse_mpnn_onnx(
    mod: nn.Module,
    h: torch.Tensor,
    eu: torch.Tensor,
    ev: torch.Tensor,
    ew: torch.Tensor,
    pos: torch.Tensor,
    black: torch.Tensor,
    t_sec: torch.Tensor,
    dur_sec: torch.Tensor,
) -> torch.Tensor:
    """ONNX-safe SparseEdgeMPNN for B=1 using masked edges (supports E=0 via 1 dummy edge with ew=0)."""
    T = h.shape[1]
    D = h.shape[2]
    hn = mod.norm(h)
    pu, pv = pos[0, eu], pos[0, ev]
    dp = (pv - pu) / 14.0
    dt = (t_sec[0, ev] - t_sec[0, eu]).abs()
    ovl = (t_sec[0, eu] + dur_sec[0, eu] - t_sec[0, ev]).clamp(-1.0, 2.0) / 2.0
    bu, bv = black[0, eu], black[0, ev]
    ef = torch.stack(
        [dp, dp.abs(), torch.sign(dp), torch.log1p(dt), ovl, bu, bv, (dp.abs() < 1e-4).to(h.dtype)],
        dim=-1,
    )
    hu = hn[0, eu]
    hv = hn[0, ev]
    z_fwd = mod.src_proj(hu) + mod.dst_proj(hv) + mod.edge_proj(ef)
    z_bwd = mod.src_proj(hv) + mod.dst_proj(hu) + mod.edge_proj(ef)
    w_col = ew.to(h.dtype).unsqueeze(-1)
    m_fwd = mod.fwd_msg(z_fwd) * w_col
    m_bwd = mod.bwd_msg(z_bwd) * w_col

    flat_sum = torch.zeros((T, D), dtype=h.dtype, device=h.device)
    flat_cnt = torch.zeros((T, 1), dtype=h.dtype, device=h.device)
    ev_d = ev.unsqueeze(-1).expand(-1, D)
    eu_d = eu.unsqueeze(-1).expand(-1, D)
    ev_1 = ev.unsqueeze(-1)
    eu_1 = eu.unsqueeze(-1)
    flat_sum = flat_sum.scatter_add(0, ev_d, m_fwd).scatter_add(0, eu_d, m_bwd)
    flat_cnt = flat_cnt.scatter_add(0, ev_1, w_col).scatter_add(0, eu_1, w_col)

    agg = (flat_sum / flat_cnt.clamp_min(1.0)).unsqueeze(0)
    has_e = (flat_cnt > 0.5).to(h.dtype).unsqueeze(0)
    g = torch.sigmoid(mod.gate(torch.cat([hn, agg], dim=-1)))
    return g * agg * has_e


def _ms_conv_onnx(mod: nn.Module, h: torch.Tensor) -> torch.Tensor:
    a, b = mod.pw1(mod.norm(h)).chunk(2, dim=-1)
    gt = (a * torch.sigmoid(b)).transpose(1, 2)
    c = (mod.dw3(gt) + mod.dw7(gt) + mod.dw15(gt)) / 3.0
    c = F.silu(mod.gn(c)).transpose(1, 2)
    return mod.pw2(c)


def _poly_graph_block_onnx(
    blk: nn.Module,
    h: torch.Tensor,
    pos: torch.Tensor,
    black: torch.Tensor,
    t_sec: torch.Tensor,
    dur_sec: torch.Tensor,
    slice_ids: torch.Tensor,
    voice_u: torch.Tensor,
    voice_v: torch.Tensor,
    voice_w: torch.Tensor,
    held_u: torch.Tensor,
    held_v: torch.Tensor,
    held_w: torch.Tensor,
) -> torch.Tensor:
    h = h + _intra_chord_attn_onnx(blk.chord_attn, h, pos, black, slice_ids)
    h = h + _sparse_mpnn_onnx(blk.voice_mpnn, h, voice_u, voice_v, voice_w, pos, black, t_sec, dur_sec)
    h = h + _sparse_mpnn_onnx(blk.held_mpnn, h, held_u, held_v, held_w, pos, black, t_sec, dur_sec)
    h = h + _ms_conv_onnx(blk.ms_conv, h)
    return h


def _bilstm_block_onnx(blk: nn.Module, h: torch.Tensor) -> torch.Tensor:
    out, _ = blk.lstm(blk.norm(h))
    return h + out


def _slice_pool_onnx(
    pool: nn.Module,
    h: torch.Tensor,
    pos: torch.Tensor,
    t_sec: torch.Tensor,
    slice_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """ONNX-safe SliceAttentionPool for B=1 using dynamic M via index_add."""
    T = h.shape[1]
    D = h.shape[2]
    idx = torch.arange(T, device=h.device, dtype=torch.long)
    prev_i = (idx - 1).clamp_min(0)
    sl_1d = slice_ids[0]
    is_new = (idx == 0) | (sl_1d != sl_1d[prev_i])
    sl_idx = is_new.to(torch.long).cumsum(dim=0) - 1  # (T,)
    M = sl_idx[-1] + 1

    raw_sc = pool.score(h)[0, :, 0].clamp(-10.0, 10.0)  # (T,)
    w_exp = raw_sc.exp()
    w_sum = torch.zeros((M,), dtype=torch.float32, device=h.device).scatter_add(0, sl_idx, w_exp)
    w_norm = w_exp / w_sum[sl_idx].clamp_min(1e-6)

    h0 = h[0]
    sl_idx_d = sl_idx.unsqueeze(-1).expand(-1, D)
    sl_attn_h = torch.zeros((M, D), dtype=torch.float32, device=h.device).scatter_add(0, sl_idx_d, h0 * w_norm.unsqueeze(-1))
    ones = torch.ones((T,), dtype=torch.float32, device=h.device)
    sl_cnt = torch.zeros((M,), dtype=torch.float32, device=h.device).scatter_add(0, sl_idx, ones)
    sl_mean_h = torch.zeros((M, D), dtype=torch.float32, device=h.device).scatter_add(0, sl_idx_d, h0) / sl_cnt.clamp_min(1.0).unsqueeze(-1)

    p0 = pos[0]
    t0 = t_sec[0]
    sl_pos = torch.zeros((M,), dtype=torch.float32, device=h.device).scatter_add(0, sl_idx, p0) / sl_cnt.clamp_min(1.0)
    sl_t = torch.zeros((M,), dtype=torch.float32, device=h.device).scatter_add(0, sl_idx, t0) / sl_cnt.clamp_min(1.0)
    pos_dev = (p0 - sl_pos[sl_idx]).abs()
    sl_span = (2.0 * torch.zeros((M,), dtype=torch.float32, device=h.device).scatter_add(0, sl_idx, pos_dev) / sl_cnt.clamp_min(1.0)) / 14.0

    geo = torch.stack(
        [
            (sl_pos / 42.0).clamp(-2.0, 2.0),
            sl_span.clamp(0.0, 2.0),
            (sl_cnt / 5.0).clamp(0.0, 1.5),
            (sl_cnt > 1.5).to(torch.float32),
        ],
        dim=-1,
    )
    S = pool.norm(pool.proj(torch.cat([sl_attn_h, sl_mean_h, geo], dim=-1))).unsqueeze(0)
    return S, sl_pos.unsqueeze(0), sl_t.unsqueeze(0), sl_idx.unsqueeze(0)


def _slice_rope_attn_onnx(
    attn: nn.Module,
    S: torch.Tensor,
    sl_pos: torch.Tensor,
    sl_t: torch.Tensor,
) -> torch.Tensor:
    """Lossless O(M * 3W) tiled local RoPE attention for SliceRoPEAttention (B=1, dynamic M>=1)."""
    B, M, D = S.shape
    hn = attn.norm(S)
    qkv = attn.qkv(hn).reshape(B, M, 3, attn.n_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]

    idx = torch.arange(M, device=S.device, dtype=attn.inv_freq.dtype)
    freqs = idx.unsqueeze(1) * attn.inv_freq.unsqueeze(0)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos()[None, None, :, :]
    sin = emb.sin()[None, None, :, :]
    q, k = _apply_rope(q, k, cos, sin)

    W = int(attn.local_window)
    if W > 0:
        rem = M % W
        pad_r = (W - rem) % W
        M_pad = M + pad_r
        n_tiles = M_pad // W

        tile_starts = torch.arange(n_tiles, device=S.device, dtype=torch.long) * W
        kv_offsets = torch.arange(3 * W, device=S.device, dtype=torch.long)
        q_offsets = torch.arange(W, device=S.device, dtype=torch.long)
        kv_pad_idx = tile_starts.unsqueeze(1) + kv_offsets.unsqueeze(0)  # (n_tiles, 3W)
        raw_j = kv_pad_idx - W
        j_valid = (raw_j >= 0) & (raw_j < M)
        j_clamped = raw_j.clamp(0, M - 1)
        i_clamped = (tile_starts.unsqueeze(1) + q_offsets.unsqueeze(0)).clamp(0, M - 1)

        qi = q_offsets.unsqueeze(1)
        kj = kv_offsets.unsqueeze(0)
        band = ((kj - W) - qi).abs() <= W
        allow_tile = (band.unsqueeze(0) & j_valid.unsqueeze(1)).unsqueeze(0).unsqueeze(0)

        p1 = sl_pos[0]
        t1 = sl_t[0]
        dp = (p1[j_clamped].unsqueeze(1) - p1[i_clamped].unsqueeze(2)) / 14.0
        dt = t1[j_clamped].unsqueeze(1) - t1[i_clamped].unsqueeze(2)
        dt_f = torch.sign(dt) * torch.log1p(dt.abs())
        same_p = (dp.abs() < 0.02).to(S.dtype)
        rel = torch.stack([dp, dp.abs(), dt_f, same_p], dim=-1)  # (n_tiles, W, 3W, 4)
        bias = attn.rel_bias(rel).permute(3, 0, 1, 2).unsqueeze(0)  # (1, H, n_tiles, W, 3W)

        q_blk = F.pad(q, (0, 0, 0, pad_r)).reshape(B, attn.n_heads, n_tiles, W, attn.head_dim)
        k_pad = F.pad(k, (0, 0, W, W + pad_r))
        v_pad = F.pad(v, (0, 0, W, W + pad_r))
        k_blk = k_pad[:, :, kv_pad_idx, :]
        v_blk = v_pad[:, :, kv_pad_idx, :]

        scores = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * (1.0 / math.sqrt(attn.head_dim)) + bias
        scores = torch.where(allow_tile, scores, torch.tensor(-1e4, dtype=S.dtype, device=S.device))
        probs = F.softmax(scores, dim=-1)
        out_blk = torch.matmul(probs, v_blk)
        out = out_blk.reshape(B, attn.n_heads, M_pad, attn.head_dim)[:, :, :M, :].transpose(1, 2).reshape(B, M, D)
        return attn.out(out)

    dp = (sl_pos[:, None, :] - sl_pos[:, :, None]) / 14.0
    dt = sl_t[:, None, :] - sl_t[:, :, None]
    dt_f = torch.sign(dt) * torch.log1p(dt.abs())
    same_p = (dp.abs() < 0.02).to(S.dtype)
    rel = torch.stack([dp, dp.abs(), dt_f, same_p], dim=-1)
    bias = attn.rel_bias(rel).permute(0, 3, 1, 2)
    scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.head_dim)) + bias
    probs = F.softmax(scores, dim=-1)
    out = torch.matmul(probs, v).transpose(1, 2).reshape(B, M, D)
    return attn.out(out)


def _parallel_sticky_scan_onnx(gate: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """Branch-free exact O(log M) associative sticky scan for dynamic 1 <= M <= 4096 in ONNX.

    Uses fixed 12-stage left-identity padding (`a_pad=1, b_pad=0`), mathematically bit-exact
    to `_parallel_sticky_scan` for every dynamic M in [1, 4096] with zero dynamic loops.
    """
    B, M, D = cand.shape
    a = (1.0 - gate.float()).expand(B, M, D)
    b = gate.float() * cand.float()
    step0 = (torch.arange(M, device=cand.device) == 0).view(1, M, 1)
    a = torch.where(step0, torch.zeros_like(a), a)
    b = torch.where(step0, cand.float(), b)
    for shift in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
        a_prev = F.pad(a, (0, 0, shift, 0), value=1.0)[:, :M, :]
        b_prev = F.pad(b, (0, 0, shift, 0), value=0.0)[:, :M, :]
        b = a * b_prev + b
        a = a * a_prev
    return b.to(cand.dtype)


def _hand_frame_shift_gate_onnx(
    gate_mod: nn.Module,
    S: torch.Tensor,
    sl_pos: torch.Tensor,
    sl_t: torch.Tensor,
) -> torch.Tensor:
    """Branch-free ONNX wrapper for bidirectional `HandFrameShiftGate` (B=1, dynamic M>=1)."""
    B, M, _ = S.shape
    Sn = gate_mod.norm(S)
    z_tilde = gate_mod.cand_proj(Sn)
    Dz = gate_mod.d_state

    # Shift-by-1 with safe zero-padding so M=1 works without empty-slice errors!
    Sn_prev = torch.cat([Sn[:, :1, :], Sn[:, :-1, :]], dim=1)
    p_prev = torch.cat([sl_pos[:, :1], sl_pos[:, :-1]], dim=1)
    t_prev = torch.cat([sl_t[:, :1], sl_t[:, :-1]], dim=1)
    dp = (sl_pos - p_prev).float() / 14.0
    dt = (sl_t - t_prev).float().clamp_min(0.0)
    geo = torch.stack([dp, dp.abs(), torch.log1p(dt), (dt >= 0.5).float()], dim=-1).to(S.dtype)

    fg_all = gate_mod.fwd_gate(torch.cat([Sn_prev, Sn, geo], dim=-1))
    g_f_step = torch.sigmoid(fg_all[..., :-1] + 0.5 * fg_all[..., -1:])
    step0 = (torch.arange(M, device=S.device) == 0).view(1, M, 1)
    g_f = torch.where(step0, torch.ones_like(g_f_step), g_f_step)
    z_fwd = _parallel_sticky_scan_onnx(g_f, z_tilde)

    g_b_step = torch.sigmoid(gate_mod.bwd_gate(torch.cat([Sn, Sn_prev, geo], dim=-1)))
    # In original HandFrameShiftGate, g_b_step[:, s] corresponds to transition (s+1 -> s),
    # which in flipped order is index (M - 1 - s) with step 0 = 1.0:
    # Here g_b_step[:, 1:] matches original g_b_step[:, :M-1]!
    g_b_rev_body = torch.flip(g_b_step[:, 1:, :], dims=[1])
    g_b_rev = torch.cat([S.new_ones((B, 1, Dz)), g_b_rev_body], dim=1)
    z_bwd = torch.flip(_parallel_sticky_scan_onnx(g_b_rev, torch.flip(z_tilde, dims=[1])), dims=[1])

    fused = gate_mod.out_proj(torch.cat([z_fwd, z_bwd], dim=-1))
    # Match M<=1 zero return cleanly
    is_gt1 = (M > 1).to(fused.dtype) if isinstance(M, torch.Tensor) else (1.0 if M > 1 else 0.0)
    return fused * is_gt1


def _motif_rope_attn_onnx(
    attn: nn.Module,
    x: torch.Tensor,
    pos: torch.Tensor,
    t_sec: torch.Tensor,
    dur_sec: torch.Tensor,
    slice_ids: torch.Tensor,
) -> torch.Tensor:
    B, T, D = x.shape
    hn = attn.norm(x)
    qkv = attn.qkv(hn).reshape(B, T, 3, attn.n_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    idx = torch.arange(T, device=x.device, dtype=attn.inv_freq.dtype)
    freqs = idx.unsqueeze(1) * attn.inv_freq.unsqueeze(0)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos()[None, None, :, :]
    sin = emb.sin()[None, None, :, :]
    q, k = _apply_rope(q, k, cos, sin)

    dp = (pos[:, None, :] - pos[:, :, None]) / 14.0
    dt = t_sec[:, None, :] - t_sec[:, :, None]
    dt_feat = torch.sign(dt) * torch.log1p(dt.abs())
    same_sl = (slice_ids[:, None, :] == slice_ids[:, :, None]).to(x.dtype)
    same_pitch = (dp.abs() < 1e-4).to(x.dtype)
    end_t = t_sec + dur_sec
    j_holds_i = (t_sec[:, None, :] < t_sec[:, :, None] - 1e-4) & (end_t[:, None, :] > t_sec[:, :, None] + 0.015)
    i_holds_j = (t_sec[:, :, None] < t_sec[:, None, :] - 1e-4) & (end_t[:, :, None] > t_sec[:, None, :] + 0.015)
    held_ovl = (j_holds_i | i_holds_j).to(x.dtype)

    rel = torch.stack([dp, dp.abs(), dt_feat, same_sl, same_pitch, held_ovl], dim=-1)
    bias = attn.rel_bias(rel).permute(0, 3, 1, 2)
    scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(attn.head_dim)) + bias
    if attn.local_window > 0:
        pos_i = torch.arange(T, device=x.device, dtype=torch.long)
        local = (pos_i[None, :] - pos_i[:, None]).abs() <= attn.local_window
        allow = (local.unsqueeze(0) | (same_sl > 0.5) | j_holds_i | i_holds_j).unsqueeze(1)
        scores = torch.where(allow, scores, torch.tensor(-1e4, dtype=x.dtype, device=x.device))
    probs = F.softmax(scores, dim=-1)
    out = torch.matmul(probs, v).transpose(1, 2).reshape(B, T, D)
    return attn.out(out)


def _conformer_block_tiled_onnx(
    blk: nn.Module,
    h: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rel_in_tile: torch.Tensor,
    allow_tile: torch.Tensor,
    kv_pad_idx: torch.Tensor,
    pad_r: torch.Tensor,
    n_tiles: torch.Tensor,
    W: int,
) -> torch.Tensor:
    B, T, D = h.shape
    h = h + 0.5 * blk.ffn1(blk.norm1(h))
    hx = blk.norm_attn(h)
    attn = blk.attn
    qkv = attn.qkv(hx).reshape(B, T, 3, attn.n_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    q, k = _apply_rope(q, k, cos, sin)

    T_pad = T + pad_r
    q_blk = F.pad(q, (0, 0, 0, pad_r)).reshape(B, attn.n_heads, n_tiles, W, attn.head_dim)
    k_pad = F.pad(k, (0, 0, W, W + pad_r))
    v_pad = F.pad(v, (0, 0, W, W + pad_r))
    k_blk = k_pad[:, :, kv_pad_idx, :]
    v_blk = v_pad[:, :, kv_pad_idx, :]

    scores = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * (1.0 / math.sqrt(attn.head_dim))
    bias = attn.rel_bias(rel_in_tile).permute(3, 0, 1, 2).unsqueeze(0)
    scores = torch.where(allow_tile, scores + bias, torch.tensor(-1e4, dtype=h.dtype, device=h.device))
    probs = F.softmax(scores, dim=-1)
    out_blk = torch.matmul(probs, v_blk)
    out = out_blk.reshape(B, attn.n_heads, T_pad, attn.head_dim)[:, :, :T, :].transpose(1, 2).reshape(B, T, D)
    h = h + attn.out(out)

    c = blk.conv_pw1(blk.norm_conv(h))
    a, b = c.chunk(2, dim=-1)
    c = a * torch.sigmoid(b)
    c = blk.conv_dw(c.transpose(1, 2))
    c = F.silu(blk.conv_norm(c)).transpose(1, 2)
    c = blk.conv_pw2(c)
    h = h + c

    h = h + 0.5 * blk.ffn2(blk.norm2(h))
    return blk.final_norm(h)


def _compute_slice_geometry_onnx(
    pos: torch.Tensor,
    t_sec: torch.Tensor,
    slice_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """ONNX-safe slice geometry for B=1 using scatter_add: returns (sl_idx [1,T], sl_pos [1,M], sl_t [1,M], sl_cnt [1,M])."""
    T = pos.shape[1]
    idx = torch.arange(T, device=pos.device, dtype=torch.long)
    prev_i = (idx - 1).clamp_min(0)
    sl_1d = slice_ids[0]
    is_new = (idx == 0) | (sl_1d != sl_1d[prev_i])
    sl_idx = is_new.to(torch.long).cumsum(dim=0) - 1  # (T,)
    M = sl_idx[-1] + 1
    ones = torch.ones((T,), dtype=torch.float32, device=pos.device)
    sl_cnt = torch.zeros((M,), dtype=torch.float32, device=pos.device).scatter_add(0, sl_idx, ones)
    denom = sl_cnt.clamp_min(1.0)
    sl_pos = torch.zeros((M,), dtype=torch.float32, device=pos.device).scatter_add(0, sl_idx, pos[0].float()) / denom
    sl_t = torch.zeros((M,), dtype=torch.float32, device=pos.device).scatter_add(0, sl_idx, t_sec[0].float()) / denom
    return sl_idx.unsqueeze(0), sl_pos.unsqueeze(0), sl_t.unsqueeze(0), sl_cnt.unsqueeze(0)


def _build_wrist_kinematic_context_onnx(
    w_pred: torch.Tensor,
    sl_pos: torch.Tensor,
    sl_t: torch.Tensor,
    sl_idx: torch.Tensor,
    pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Branch-free ONNX-safe wrist kinematic context for B=1, dynamic M>=1."""
    w_f = w_pred.float()
    wx_abs = sl_pos.float() * 0.5 + w_f[..., 0]  # (1, M)
    wy = w_f[..., 1]                             # (1, M)
    M = wx_abs.shape[1]
    idx_m = torch.arange(M, device=wx_abs.device, dtype=torch.long)
    prev_m = (idx_m - 1).clamp_min(0)
    next_m = (idx_m + 1).clamp_max(M - 1)
    has_prev = (idx_m > 0).to(torch.float32).unsqueeze(0)
    has_next = (idx_m < (M - 1)).to(torch.float32).unsqueeze(0)

    sl_t_f = sl_t.float()
    dw_prev = (wx_abs - wx_abs[:, prev_m]) * has_prev
    dt_prev = (sl_t_f - sl_t_f[:, prev_m]).clamp_min(0.05)
    vel_prev = (dw_prev / (dt_prev + 0.10)) * has_prev

    dw_next = (wx_abs[:, next_m] - wx_abs) * has_next
    dt_next = (sl_t_f[:, next_m] - sl_t_f).clamp_min(0.05)
    vel_next = (dw_next / (dt_next + 0.10)) * has_next

    si = sl_idx[0]
    wx_abs_note = wx_abs[:, si]
    wy_note = wy[:, si]
    note_rel_x = (wx_abs_note - pos.float() * 0.5).clamp(-6.0, 6.0) / 3.0
    ctx = torch.stack(
        [
            note_rel_x,
            wy_note.clamp(-3.0, 3.0),
            dw_prev[:, si].clamp(-10.0, 10.0) / 5.0,
            dw_next[:, si].clamp(-10.0, 10.0) / 5.0,
            vel_prev[:, si].clamp(-45.0, 45.0) / 15.0,
            vel_next[:, si].clamp(-45.0, 45.0) / 15.0,
        ],
        dim=-1,
    )
    return ctx, wx_abs_note, wy_note


class V4PhysicsHeadOnnxMixin(nn.Module):
    """Shared V4 StyleHandFiLM + HandAnatomyFiLM + 1st/2nd-order 3D MuJoCo Physics CRF head for ONNX export."""

    def _init_v4_head(self, model: V4FingeringBase, fixed_style_id: int = 0) -> None:
        self.style_film = model.style_film
        self.anatomy_film = getattr(model, "anatomy_film", None)
        self.use_style_film = bool(model.use_style_film)
        self.use_hand_role = bool(model.use_hand_role)
        self.use_chord_trigram = bool(getattr(model, "use_chord_trigram", False))
        self.use_ulnar_trigram = bool(getattr(model, "use_ulnar_trigram", False))
        self.use_wrist_feedback = bool(getattr(model, "use_wrist_feedback", False))
        self.final_slice_wrist_head = getattr(model, "final_slice_wrist_head", None)
        self.wrist_crf_gate = getattr(model, "wrist_crf_gate", None)
        self.multi_mode_head = getattr(model, "multi_mode_head", None)
        self.supports_anatomy = bool(getattr(model, "use_anatomy_film", False) or self.use_ulnar_trigram)
        self.heads = model.heads
        self.physics_engine = model.physics_engine
        self.physics_pot = model.physics_pot
        self.trigram_phys_pot = model.trigram_phys_pot
        self.same_slice_barrier = float(model.same_slice_barrier)
        self.register_buffer("fixed_style_id", torch.tensor([int(fixed_style_id)], dtype=torch.long))

    def _apply_v4_head(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        pos: torch.Tensor,
        midis: torch.Tensor,
        black: torch.Tensor,
        t_sec: torch.Tensor,
        dur_sec: torch.Tensor,
        slice_ids: torch.Tensor,
        hand_role_id: torch.Tensor,
        anatomy: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.style_film is not None:
            sid = self.fixed_style_id if self.use_style_film else torch.zeros_like(hand_role_id)
            rid = hand_role_id if self.use_hand_role else torch.zeros_like(hand_role_id)
            h = self.style_film(h, style_ids=sid, hand_role_ids=rid)
        if self.anatomy_film is not None and anatomy is not None:
            h = self.anatomy_film(h, anatomy_vec=anatomy)

        crf_logits = self.heads.forward_crf(h)
        wrist_unary_pot = None
        if (
            self.use_wrist_feedback
            and self.physics_engine is not None
            and self.final_slice_wrist_head is not None
            and self.wrist_crf_gate is not None
        ):
            sl_idx, sl_pos, sl_t, sl_cnt = _compute_slice_geometry_onnx(pos, t_sec, slice_ids)
            D = h.shape[2]
            M = sl_pos.shape[1]
            si = sl_idx[0]
            h_sl = torch.zeros((M, D), dtype=torch.float32, device=h.device).scatter_add(
                0, si.unsqueeze(-1).expand(-1, D), h[0].float()
            )
            h_sl = (h_sl / sl_cnt[0].clamp_min(1.0).unsqueeze(-1)).to(h.dtype).unsqueeze(0)
            w_fin = self.final_slice_wrist_head(h_sl)
            _, wx_abs_n, wy_n = _build_wrist_kinematic_context_onnx(w_fin, sl_pos, sl_t, sl_idx, pos)
            err_x, err_y = self.physics_engine.compute_wrist_finger_errors(wx_abs_n, wy_n, pos, black)
            gw = self.wrist_crf_gate(h)
            wrist_unary_pot = -(gw[..., 0:1] * err_x.to(h.dtype) + gw[..., 1:2] * err_y.to(h.dtype))

        if self.physics_pot is not None and self.physics_engine is not None:
            phi_unary = self.physics_engine.compute_unary_physics(x, black, anatomy_vec=anatomy)
            phi_trans = _compute_step_transition_physics_onnx(
                self.physics_engine, pos, midis, black, t_sec, dur_sec, slice_ids, anatomy_vec=anatomy
            )
            phys_25 = self.physics_pot(h, phi_unary, phi_trans)
            if wrist_unary_pot is not None:
                B, T, _ = phys_25.shape
                phys_25 = (phys_25.reshape(B, T, 5, 5) + wrist_unary_pot.to(phys_25.dtype).reshape(B, T, 1, 5)).reshape(B, T, 25)
            if self.same_slice_barrier > 0.0:
                k_est = (x[:, :, 4] * 4.0).round() + (x[:, :, 5] * 4.0).round() + 1.0
                safe_k = (k_est <= 5.5).to(phys_25.dtype).unsqueeze(-1)
                phys_25 = phys_25 - self.same_slice_barrier * phi_trans[..., 13].to(phys_25.dtype) * safe_k
            if crf_logits.shape[-1] == 125:
                B, T, _ = phys_25.shape
                phys_lifted = phys_25.reshape(B, T, 1, 5, 5).expand(B, T, 5, 5, 5).reshape(B, T, 125)
                crf_logits = crf_logits + phys_lifted
                if self.trigram_phys_pot is not None:
                    phi_trig = _compute_trigram_physics_onnx(
                        self.physics_engine,
                        pos,
                        midis,
                        black,
                        t_sec,
                        slice_ids,
                        include_chord=self.use_chord_trigram,
                        anatomy_vec=anatomy,
                        include_ulnar_osc=self.use_ulnar_trigram,
                    )
                    crf_logits = crf_logits + self.trigram_phys_pot(h, phi_trig)
            else:
                crf_logits = crf_logits + phys_25
        if self.multi_mode_head is not None:
            valid_1 = torch.ones((h.shape[0], h.shape[1]), dtype=torch.bool, device=h.device)
            m_lg, r_lg = self.multi_mode_head(h, crf_logits, valid_1)
            k_best = r_lg.argmax(dim=-1)  # (1,)
            # Gather single winning mode cleanly without advanced indexing issues
            k_idx = k_best.view(1, 1, 1, 1).expand(1, 1, crf_logits.shape[1], crf_logits.shape[2])
            crf_logits = m_lg.gather(1, k_idx).squeeze(1)
        return h, crf_logits


class V4PhysicsSliceBiLSTMOnnxWrapper(V4PhysicsHeadOnnxMixin):
    """ONNX wrapper for V4 `PhysicsSliceBiLSTM` (B=1, dynamic T>=1, zero torch at runtime)."""

    def __init__(self, model: PhysicsSliceBiLSTM, fixed_style_id: int = 0):
        super().__init__()
        self.lstm = model.lstm
        self.slice_context = model.slice_context
        self._init_v4_head(model, fixed_style_id=fixed_style_id)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        midis: torch.Tensor,
        t_sec: torch.Tensor,
        dur_sec: torch.Tensor,
        slice_ids: torch.Tensor,
        hand_role_id: torch.Tensor,
        anatomy: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        h, _ = self.lstm(x)
        valid = torch.ones((B, T), dtype=torch.bool, device=x.device)
        h = h + self.slice_context(h, slice_ids, valid)
        black = x[:, :, 1]
        return self._apply_v4_head(h, x, pos, midis, black, t_sec, dur_sec, slice_ids, hand_role_id, anatomy=anatomy)


class V4HierarchicalSliceNoteOnnxWrapper(V4PhysicsHeadOnnxMixin):
    """ONNX wrapper for V4 `HierarchicalSliceNoteNet` (B=1, dynamic T>=1, dynamic M>=1, dynamic edges)."""

    def __init__(self, model: HierarchicalSliceNoteNet, fixed_style_id: int = 0):
        super().__init__()
        self.in_proj = model.in_proj
        self.note_stem = model.note_stem
        self.pools = model.pools
        self.slice_lstms = model.slice_lstms
        self.slice_attns = model.slice_attns
        self.top_down_films = model.top_down_films
        self.note_lstms = model.note_lstms
        self.note_graphs = model.note_graphs
        self.slice_res_proj = model.slice_res_proj
        self.hand_frame_gates = getattr(model, "hand_frame_gates", None)
        self.cycle_wrist_heads = getattr(model, "cycle_wrist_heads", None)
        self.wrist_fb_films = getattr(model, "wrist_fb_films", None)
        self.final_norm = model.final_norm
        self._init_v4_head(model, fixed_style_id=fixed_style_id)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        midis: torch.Tensor,
        t_sec: torch.Tensor,
        dur_sec: torch.Tensor,
        slice_ids: torch.Tensor,
        hand_role_id: torch.Tensor,
        voice_u: torch.Tensor,
        voice_v: torch.Tensor,
        voice_w: torch.Tensor,
        held_u: torch.Tensor,
        held_v: torch.Tensor,
        held_w: torch.Tensor,
        anatomy: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        black = x[:, :, 1]
        h = _bilstm_block_onnx(self.note_stem, self.in_proj(x))
        S_prev = None
        for c_idx, (pool, s_lstm, s_attn, td_film, n_lstm, n_graph) in enumerate(
            zip(self.pools, self.slice_lstms, self.slice_attns, self.top_down_films, self.note_lstms, self.note_graphs)
        ):
            S, sl_pos, sl_t, sl_idx = _slice_pool_onnx(pool, h, pos, t_sec, slice_ids)
            if S_prev is not None:
                S = S + 0.5 * self.slice_res_proj(S_prev)
            S = _bilstm_block_onnx(s_lstm, S)
            S = S + _slice_rope_attn_onnx(s_attn, S, sl_pos, sl_t)
            if self.hand_frame_gates is not None:
                S = S + _hand_frame_shift_gate_onnx(self.hand_frame_gates[c_idx], S, sl_pos, sl_t)
            S_prev = S

            gb = td_film(S)
            gb_note = gb[:, sl_idx[0], :]
            gamma, beta = gb_note.chunk(2, dim=-1)
            h = h * (1.0 + 0.5 * torch.tanh(gamma)) + beta

            if self.cycle_wrist_heads is not None and self.wrist_fb_films is not None:
                w_c = self.cycle_wrist_heads[c_idx](S)
                w_ctx, _, _ = _build_wrist_kinematic_context_onnx(w_c, sl_pos, sl_t, sl_idx, pos)
                wgb = self.wrist_fb_films[c_idx](w_ctx.to(h.dtype))
                wg, wb = wgb.chunk(2, dim=-1)
                h = h * (1.0 + 0.5 * torch.tanh(wg)) + wb

            h = _bilstm_block_onnx(n_lstm, h)
            h = _poly_graph_block_onnx(
                n_graph, h, pos, black, t_sec, dur_sec, slice_ids,
                voice_u, voice_v, voice_w, held_u, held_v, held_w,
            )
        h = self.final_norm(h)
        return self._apply_v4_head(h, x, pos, midis, black, t_sec, dur_sec, slice_ids, hand_role_id, anatomy=anatomy)


class V4HybridConformerGraphOnnxWrapper(V4PhysicsHeadOnnxMixin):
    """Lossless O(T * 3W) tiled-attention ONNX wrapper for V4/V5 `HybridConformerGraph` (B=1, dynamic T>=1)."""

    def __init__(self, model: HybridConformerGraph, fixed_style_id: int = 0):
        super().__init__()
        self.in_proj = model.in_proj
        self.conf_blocks = model.conf_blocks
        self.lstm_early = model.lstm_early
        self.lstm_late = model.lstm_late
        self.graph_mid = model.graph_mid
        self.graph_top = model.graph_top
        self.final_norm = model.final_norm
        self.local_window = int(model.conf_blocks[0].attn.local_window)
        self.register_buffer("inv_freq", model.conf_blocks[0].attn.inv_freq.clone())
        if self.local_window > 0:
            W = self.local_window
            qi = torch.arange(W, dtype=torch.long).unsqueeze(1)
            kj = torch.arange(3 * W, dtype=torch.long).unsqueeze(0)
            self.register_buffer("tile_band_mask", ((kj - W) - qi).abs() <= W)
            self.register_buffer("kv_offsets", torch.arange(3 * W, dtype=torch.long))
            self.register_buffer("q_offsets", torch.arange(W, dtype=torch.long))
        self._init_v4_head(model, fixed_style_id=fixed_style_id)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        midis: torch.Tensor,
        t_sec: torch.Tensor,
        dur_sec: torch.Tensor,
        slice_ids: torch.Tensor,
        hand_role_id: torch.Tensor,
        voice_u: torch.Tensor,
        voice_v: torch.Tensor,
        voice_w: torch.Tensor,
        held_u: torch.Tensor,
        held_v: torch.Tensor,
        held_w: torch.Tensor,
        anatomy: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T = x.shape[1]
        black = x[:, :, 1]
        h = self.in_proj(x)

        idx = torch.arange(T, device=x.device, dtype=self.inv_freq.dtype)
        freqs = idx.unsqueeze(1) * self.inv_freq.unsqueeze(0)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos()[None, None, :, :]
        sin = emb.sin()[None, None, :, :]

        W = self.local_window
        rem = T % W
        pad_r = (W - rem) % W
        T_pad = T + pad_r
        n_tiles = T_pad // W
        tile_starts = torch.arange(n_tiles, device=x.device, dtype=torch.long) * W
        kv_pad_idx = tile_starts.unsqueeze(1) + self.kv_offsets.unsqueeze(0)
        raw_j = kv_pad_idx - W
        j_valid = (raw_j >= 0) & (raw_j < T)
        j_clamped = raw_j.clamp(0, T - 1)
        i_clamped = (tile_starts.unsqueeze(1) + self.q_offsets.unsqueeze(0)).clamp(0, T - 1)
        allow_tile = (self.tile_band_mask.unsqueeze(0) & j_valid.unsqueeze(1)).unsqueeze(0).unsqueeze(0)

        pos_1d = pos[0]
        t_1d = t_sec[0]
        sl_1d = slice_ids[0]
        dp = (pos_1d[j_clamped].unsqueeze(1) - pos_1d[i_clamped].unsqueeze(2)) / 14.0
        dt = t_1d[j_clamped].unsqueeze(1) - t_1d[i_clamped].unsqueeze(2)
        dt_feat = torch.sign(dt) * torch.log1p(dt.abs())
        same_sl = (sl_1d[j_clamped].unsqueeze(1) == sl_1d[i_clamped].unsqueeze(2)).to(h.dtype)
        rel_in_tile = torch.stack([dp, dp.abs(), dt_feat, same_sl], dim=-1)

        n_l = len(self.conf_blocks)
        mid_idx = max(0, n_l // 2 - 1)
        for i, blk in enumerate(self.conf_blocks):
            h = _conformer_block_tiled_onnx(blk, h, cos, sin, rel_in_tile, allow_tile, kv_pad_idx, pad_r, n_tiles, W)
            if i == 0:
                h = _bilstm_block_onnx(self.lstm_early, h)
            if i == mid_idx:
                h = _poly_graph_block_onnx(
                    self.graph_mid, h, pos, black, t_sec, dur_sec, slice_ids,
                    voice_u, voice_v, voice_w, held_u, held_v, held_w,
                )
            if i == n_l - 1:
                h = _bilstm_block_onnx(self.lstm_late, h)
                h = _poly_graph_block_onnx(
                    self.graph_top, h, pos, black, t_sec, dur_sec, slice_ids,
                    voice_u, voice_v, voice_w, held_u, held_v, held_w,
                )
        h = self.final_norm(h)
        return self._apply_v4_head(h, x, pos, midis, black, t_sec, dur_sec, slice_ids, hand_role_id, anatomy=anatomy)


class V4PolyGraphBiLSTMOnnxWrapper(V4PhysicsHeadOnnxMixin):
    """ONNX wrapper for V4/V5 `PolyGraphBiLSTM` (B=1, dynamic T>=1, dynamic edges)."""

    def __init__(self, model: PolyGraphBiLSTM, fixed_style_id: int = 0):
        super().__init__()
        self.in_proj = model.in_proj
        self.lstm_blocks = model.lstm_blocks
        self.graph_blocks = model.graph_blocks
        self.motif_attn = model.motif_attn
        self.final_norm = model.final_norm
        self._init_v4_head(model, fixed_style_id=fixed_style_id)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        midis: torch.Tensor,
        t_sec: torch.Tensor,
        dur_sec: torch.Tensor,
        slice_ids: torch.Tensor,
        hand_role_id: torch.Tensor,
        voice_u: torch.Tensor,
        voice_v: torch.Tensor,
        voice_w: torch.Tensor,
        held_u: torch.Tensor,
        held_v: torch.Tensor,
        held_w: torch.Tensor,
        anatomy: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        black = x[:, :, 1]
        h = self.in_proj(x)
        n_l = len(self.lstm_blocks)
        for i in range(n_l):
            h = _bilstm_block_onnx(self.lstm_blocks[i], h)
            h = _poly_graph_block_onnx(
                self.graph_blocks[i], h, pos, black, t_sec, dur_sec, slice_ids,
                voice_u, voice_v, voice_w, held_u, held_v, held_w,
            )
            if i == min(1, n_l - 1):
                h = h + _motif_rope_attn_onnx(self.motif_attn, h, pos, t_sec, dur_sec, slice_ids)
        h = self.final_norm(h)
        return self._apply_v4_head(h, x, pos, midis, black, t_sec, dur_sec, slice_ids, hand_role_id, anatomy=anatomy)


class Stage2DualHandRefinerOnnxWrapper(nn.Module):
    """FP32 ONNX wrapper for Stage-2 `DualHandPhysicsRefiner` (B=1, dynamic T>=1)."""

    def __init__(self, model: DualHandPhysicsRefiner):
        super().__init__()
        self.in_proj = model.in_proj
        self.lstms = model.lstms
        self.chord_attn = model.chord_attn
        self.motif_attn = model.motif_attn
        self.ms_conv = model.ms_conv
        self.anatomy_film = getattr(model, "anatomy_film", None)
        self.final_norm = model.final_norm
        self.heads = model.heads
        self.physics_engine = model.physics_engine
        self.physics_pot = model.physics_pot

    def forward(
        self,
        x: torch.Tensor,
        s2_feat: torch.Tensor,
        pos: torch.Tensor,
        midis: torch.Tensor,
        t_sec: torch.Tensor,
        dur_sec: torch.Tensor,
        slice_ids: torch.Tensor,
        anatomy: torch.Tensor | None = None,
    ) -> torch.Tensor:
        black = x[:, :, 1]
        h = self.in_proj(torch.cat([x, s2_feat.to(x.dtype)], dim=-1))
        for i, blk in enumerate(self.lstms):
            h = _bilstm_block_onnx(blk, h)
            if i == 0:
                h = h + _intra_chord_attn_onnx(self.chord_attn, h, pos, black, slice_ids)
                h = h + _ms_conv_onnx(self.ms_conv, h)
        h = h + _motif_rope_attn_onnx(self.motif_attn, h, pos, t_sec, dur_sec, slice_ids)
        h = self.final_norm(h)
        if self.anatomy_film is not None and anatomy is not None:
            h = self.anatomy_film(h, anatomy_vec=anatomy)
        res_lg = self.heads.forward_crf(h)
        if self.physics_pot is not None and self.physics_engine is not None:
            phi_u = self.physics_engine.compute_unary_physics(x, black, anatomy_vec=anatomy)
            phi_t = _compute_step_transition_physics_onnx(
                self.physics_engine, pos, midis, black, t_sec, dur_sec, slice_ids, anatomy_vec=anatomy
            )
            phys_25 = self.physics_pot(h, phi_u, phi_t)
            if res_lg.shape[-1] == 125:
                B, T, _ = phys_25.shape
                res_lg = res_lg + phys_25.reshape(B, T, 1, 5, 5).expand(B, T, 5, 5, 5).reshape(B, T, 125)
            else:
                res_lg = res_lg + phys_25
        return res_lg


class V4PhysicsPairHeadOnnxWrapper(nn.Module):
    """Unified V4 physics-informed voice/intra/held pair head ONNX wrapper (embeds 3D MuJoCo atlas)."""

    def __init__(self, model: V4FingeringBase):
        super().__init__()
        self.physics_engine = model.physics_engine
        self.voice_pair_head = model.voice_pair_head
        self.intra_pair_head = model.intra_pair_head
        self.held_pair_head = model.held_pair_head

    def forward(
        self,
        h_u: torch.Tensor,
        h_v: torch.Tensor,
        rel: torch.Tensor,
        pos_u: torch.Tensor,
        pos_v: torch.Tensor,
        midi_u: torch.Tensor,
        midi_v: torch.Tensor,
        blk_u: torch.Tensor,
        blk_v: torch.Tensor,
        t_u: torch.Tensor,
        t_v: torch.Tensor,
        dur_u: torch.Tensor,
        is_intra: torch.Tensor,
        is_held: torch.Tensor,
        anatomy: torch.Tensor | None = None,
    ) -> torch.Tensor:
        phi = None
        if self.physics_engine is not None:
            sm = is_intra.expand_as(pos_u)
            hm = is_held.expand_as(pos_u)
            phi = self.physics_engine.compute_pair_physics(
                pos_u, pos_v, midi_u, midi_v, blk_u, blk_v, t_u, t_v,
                dur_u=dur_u, same_slice_mask=sm, held_overlap_mask=hm,
                anatomy_vec=anatomy,
            )
        v_lg = self.voice_pair_head(h_u, h_v, rel, phi_phys=phi)
        i_lg = self.intra_pair_head(h_u, h_v, rel, phi_phys=phi)
        h_lg = self.held_pair_head(h_u, h_v, rel, phi_phys=phi)
        vi_lg = torch.where(is_intra.view(1, 1) > 0.5, i_lg, v_lg)
        return torch.where(is_held.view(1, 1) > 0.5, h_lg, vi_lg)


def _export_single_onnx(
    module: nn.Module,
    dummy_inputs: tuple[torch.Tensor, ...],
    output_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    opset: int,
) -> None:
    module.eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            module,
            dummy_inputs,
            str(output_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )


def _quantize_onnx_int8(src_path: Path, dst_path: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        quantize_dynamic(
            model_input=str(src_path),
            model_output=str(dst_path),
            weight_type=QuantType.QUInt8,
        )


def _verify_exported_model(
    pt_model: nn.Module,
    backbone_onnx: Path,
    pair_onnx: Path,
    input_names: list[str],
    in_dim: int,
    repr_dim: int,
    tol_fp32: float,
) -> dict[str, float]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    sess_bb = ort.InferenceSession(str(backbone_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    sess_pr = ort.InferenceSession(str(pair_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(2026)
    max_lg_diff = 0.0
    max_h_diff = 0.0
    max_pr_diff = 0.0

    with torch.inference_mode():
        for B in (1, 2):
            for T in (1, 17, 135):
                x_np = rng.standard_normal((B, T, in_dim)).astype(np.float32) * 0.5
                pos_1d = np.cumsum(rng.integers(-3, 4, size=T)).astype(np.float32)
                t_1d = np.cumsum(rng.uniform(0.05, 0.35, size=T)).astype(np.float32)
                sl_1d = np.arange(T, dtype=np.int64)
                if T >= 6:
                    # Include a realistic 3-note chord slice
                    sl_1d[3] = sl_1d[2]
                    sl_1d[4] = sl_1d[2]
                    t_1d[3] = t_1d[2]
                    t_1d[4] = t_1d[2]

                bx = torch.from_numpy(x_np)
                bpos = torch.from_numpy(pos_1d).unsqueeze(0).expand(B, -1)
                bmid = torch.full((B, T), 60, dtype=torch.long)
                bt = torch.from_numpy(t_1d).unsqueeze(0).expand(B, -1)
                bsl = torch.from_numpy(sl_1d).unsqueeze(0).expand(B, -1)
                bval = torch.ones((B, T), dtype=torch.bool)

                h_pt, lg_pt = pt_model(bx, bpos, bmid, bt, bsl, bval)
                h_pt_np = h_pt.numpy()
                lg_pt_np = lg_pt.numpy()

                feeds: dict[str, np.ndarray] = {"x": x_np}
                if "pos" in input_names:
                    feeds["pos"] = pos_1d[None, :]
                if "t_sec" in input_names:
                    feeds["t_sec"] = t_1d[None, :]
                if "slice_ids" in input_names:
                    feeds["slice_ids"] = sl_1d[None, :]

                h_ort, lg_ort = sess_bb.run(None, feeds)
                max_h_diff = max(max_h_diff, float(np.abs(h_ort - h_pt_np).max()))
                max_lg_diff = max(max_lg_diff, float(np.abs(lg_ort - lg_pt_np).max()))

        # Verify pair head
        E = 24
        hu_np = rng.standard_normal((E, repr_dim)).astype(np.float32)
        hv_np = rng.standard_normal((E, repr_dim)).astype(np.float32)
        rel_np = rng.standard_normal((E, 18)).astype(np.float32)
        pr_pt = pt_model.heads.score_pairs(
            torch.from_numpy(hu_np), torch.from_numpy(hv_np), torch.from_numpy(rel_np)
        ).numpy()
        pr_ort = sess_pr.run(None, {"h_u": hu_np, "h_v": hv_np, "rel": rel_np})[0]
        max_pr_diff = float(np.abs(pr_ort - pr_pt).max())

    if max_lg_diff > tol_fp32 or max_pr_diff > tol_fp32:
        raise RuntimeError(
            f"ONNX verification exceeded tolerance ({tol_fp32}): "
            f"lg_diff={max_lg_diff:.3e}, h_diff={max_h_diff:.3e}, pair_diff={max_pr_diff:.3e}"
        )
    return {"max_lg_diff": max_lg_diff, "max_h_diff": max_h_diff, "max_pair_diff": max_pr_diff}


def _verify_v4_exported_model(
    pt_model: V4FingeringBase,
    backbone_onnx: Path,
    pair_onnx: Path,
    input_names: list[str],
    in_dim: int,
    repr_dim: int,
    fixed_style_id: int,
    tol_fp32: float,
) -> dict[str, float]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    sess_bb = ort.InferenceSession(str(backbone_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    sess_pr = ort.InferenceSession(str(pair_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(2026)
    max_lg_diff = 0.0
    max_h_diff = 0.0
    max_pr_diff = 0.0

    has_anatomy = "anatomy" in input_names
    anat_probes = (
        [np.array([[1.0, 1.0, 1.0]], dtype=np.float32), np.array([[1.0, 0.2, 0.3]], dtype=np.float32), np.array([[0.85, 0.6, 0.2]], dtype=np.float32)]
        if has_anatomy
        else [None]
    )

    with torch.inference_mode():
        for anat_np in anat_probes:
            anat_t = torch.from_numpy(anat_np) if anat_np is not None else None
            for rid_val in (0, 1):
                for T in (1, 2, 17, 135):
                    x_np = rng.standard_normal((1, T, in_dim)).astype(np.float32) * 0.5
                    x_np[:, :, 1] = (rng.random((1, T)) > 0.7).astype(np.float32)
                    x_np[:, :, 4] = 0.0
                    x_np[:, :, 5] = 0.0
                    pos_1d = np.cumsum(rng.integers(-3, 4, size=T)).astype(np.float32)
                    mid_1d = np.clip(60 + rng.integers(-12, 13, size=T), 21, 108).astype(np.int64)
                    t_1d = np.cumsum(rng.uniform(0.05, 0.35, size=T)).astype(np.float32)
                    dur_1d = rng.uniform(0.10, 0.80, size=T).astype(np.float32)
                    sl_1d = np.arange(T, dtype=np.int64)
                    if T >= 6:
                        sl_1d[3] = sl_1d[2]
                        sl_1d[4] = sl_1d[2]
                        t_1d[3] = t_1d[2]
                        t_1d[4] = t_1d[2]
                        x_np[0, 2, 4], x_np[0, 2, 5] = 0.0, 0.5
                        x_np[0, 3, 4], x_np[0, 3, 5] = 0.25, 0.25
                        x_np[0, 4, 4], x_np[0, 4, 5] = 0.5, 0.0

                    vu_np = np.arange(max(0, T - 1), dtype=np.int64)
                    vv_np = vu_np + 1
                    hu_np, hv_np = extract_held_edges_np(t_1d, dur_1d, sl_1d)
                    if T == 17:
                        hu_np = np.zeros(0, dtype=np.int64)
                        hv_np = np.zeros(0, dtype=np.int64)

                    bx = torch.from_numpy(x_np)
                    bpos = torch.from_numpy(pos_1d)[None, :]
                    bmid = torch.from_numpy(mid_1d)[None, :]
                    bt = torch.from_numpy(t_1d)[None, :]
                    bdur = torch.from_numpy(dur_1d)[None, :]
                    bsl = torch.from_numpy(sl_1d)[None, :]
                    bval = torch.ones((1, T), dtype=torch.bool)
                    vu_t = torch.from_numpy(vu_np)
                    vv_t = torch.from_numpy(vv_np)
                    vb_t = torch.zeros_like(vu_t)
                    hu_t = torch.from_numpy(hu_np)
                    hv_t = torch.from_numpy(hv_np)
                    hb_t = torch.zeros_like(hu_t)
                    sid_t = torch.tensor([fixed_style_id], dtype=torch.long)
                    rid_t = torch.tensor([rid_val], dtype=torch.long)

                    out_pt = pt_model.forward_v4(
                        bx, bpos, bmid, bt, bdur, bsl, bval,
                        voice_edges=(vb_t, vu_t, vv_t),
                        held_edges=(hb_t, hu_t, hv_t),
                        style_ids=sid_t,
                        hand_role_ids=rid_t,
                        anatomy_vec=anat_t,
                        all_valid=True,
                    )
                    h_pt_np = out_pt["h"].numpy()
                    lg_pt_np = out_pt["crf_logits"].numpy()

                    feeds: dict[str, np.ndarray] = {
                        "x": x_np,
                        "pos": pos_1d[None, :],
                        "midis": mid_1d[None, :],
                        "t_sec": t_1d[None, :],
                        "dur_sec": dur_1d[None, :],
                        "slice_ids": sl_1d[None, :],
                        "hand_role_id": np.array([rid_val], dtype=np.int64),
                    }
                    if "voice_u" in input_names:
                        if len(vu_np) > 0:
                            feeds["voice_u"], feeds["voice_v"], feeds["voice_w"] = vu_np, vv_np, np.ones(len(vu_np), dtype=np.float32)
                        else:
                            feeds["voice_u"], feeds["voice_v"], feeds["voice_w"] = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.float32)
                        if len(hu_np) > 0:
                            feeds["held_u"], feeds["held_v"], feeds["held_w"] = hu_np, hv_np, np.ones(len(hu_np), dtype=np.float32)
                        else:
                            feeds["held_u"], feeds["held_v"], feeds["held_w"] = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.float32)
                    if anat_np is not None:
                        feeds["anatomy"] = anat_np

                    h_ort, lg_ort = sess_bb.run(None, feeds)
                    max_h_diff = max(max_h_diff, float(np.abs(h_ort - h_pt_np).max()))
                    max_lg_diff = max(max_lg_diff, float(np.abs(lg_ort - lg_pt_np).max()))

        # Verify voice_pair_head (0,0), intra_pair_head (1,0), and held_pair_head (0,1)
        E = 24
        hu_np = rng.standard_normal((E, repr_dim)).astype(np.float32)
        hv_np = rng.standard_normal((E, repr_dim)).astype(np.float32)
        rel_np = rng.standard_normal((E, 18)).astype(np.float32)
        pu_np = rng.uniform(-10, 10, size=E).astype(np.float32)
        pv_np = pu_np + rng.uniform(-5, 5, size=E).astype(np.float32)
        mu_np = rng.integers(40, 80, size=E).astype(np.int64)
        mv_np = np.clip(mu_np + rng.integers(-8, 9, size=E), 21, 108).astype(np.int64)
        bu_np = (rng.random(E) > 0.7).astype(np.float32)
        bv_np = (rng.random(E) > 0.7).astype(np.float32)
        tu_np = rng.uniform(0, 10, size=E).astype(np.float32)
        tv_np = tu_np + rng.uniform(0.05, 0.5, size=E).astype(np.float32)
        du_np = rng.uniform(0.1, 0.6, size=E).astype(np.float32)
        pr_inputs = {inp.name for inp in sess_pr.get_inputs()}
        for anat_np in anat_probes:
            anat_t = torch.from_numpy(anat_np) if anat_np is not None else None
            for is_intra_val, is_held_val, head in (
                (0.0, 0.0, pt_model.voice_pair_head),
                (1.0, 0.0, pt_model.intra_pair_head),
                (0.0, 1.0, pt_model.held_pair_head),
            ):
                if is_held_val > 0.5 and "is_held" not in pr_inputs:
                    continue
                sm = torch.full((E,), is_intra_val)
                hm = torch.full((E,), is_held_val)
                phi_pt = pt_model.physics_engine.compute_pair_physics(
                    torch.from_numpy(pu_np), torch.from_numpy(pv_np),
                    torch.from_numpy(mu_np), torch.from_numpy(mv_np),
                    torch.from_numpy(bu_np), torch.from_numpy(bv_np),
                    torch.from_numpy(tu_np), torch.from_numpy(tv_np),
                    dur_u=torch.from_numpy(du_np), same_slice_mask=sm, held_overlap_mask=hm,
                    anatomy_vec=anat_t,
                )
                pr_pt = head(torch.from_numpy(hu_np), torch.from_numpy(hv_np), torch.from_numpy(rel_np), phi_phys=phi_pt).numpy()
                pr_feeds: dict[str, np.ndarray] = {
                    "h_u": hu_np, "h_v": hv_np, "rel": rel_np,
                    "pos_u": pu_np, "pos_v": pv_np, "midi_u": mu_np, "midi_v": mv_np,
                    "blk_u": bu_np, "blk_v": bv_np, "t_u": tu_np, "t_v": tv_np,
                    "is_intra": np.array([is_intra_val], dtype=np.float32),
                }
                if "dur_u" in pr_inputs:
                    pr_feeds["dur_u"] = du_np
                if "is_held" in pr_inputs:
                    pr_feeds["is_held"] = np.array([is_held_val], dtype=np.float32)
                if "anatomy" in pr_inputs and anat_np is not None:
                    pr_feeds["anatomy"] = anat_np
                pr_ort = sess_pr.run(None, pr_feeds)[0]
                max_pr_diff = max(max_pr_diff, float(np.abs(pr_ort - pr_pt).max()))

    if max_lg_diff > tol_fp32 or max_pr_diff > tol_fp32:
        raise RuntimeError(
            f"V4 ONNX verification exceeded tolerance ({tol_fp32}): "
            f"lg_diff={max_lg_diff:.3e}, h_diff={max_h_diff:.3e}, pair_diff={max_pr_diff:.3e}"
        )
    return {"max_lg_diff": max_lg_diff, "max_h_diff": max_h_diff, "max_pair_diff": max_pr_diff}


def export_ensemble(
    model_dir: Path,
    output_dir: Path | None = None,
    quantize: str = "none",
    opset: int = 18,
    verify: bool = True,
) -> Path:
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing model manifest: {manifest_path}")

    raw_manifest_bytes = manifest_path.read_bytes()
    source_sha = hashlib.sha256(raw_manifest_bytes).hexdigest()
    src_manifest = json.loads(raw_manifest_bytes.decode("utf-8"))
    fixed_style_id = int(src_manifest.get("style_id", 0))

    out_dir = output_dir or (model_dir / "onnx")
    out_dir.mkdir(parents=True, exist_ok=True)

    exported_entries: list[dict[str, Any]] = []
    total_bytes = 0

    for entry in src_manifest.get("models", []):
        ckpt_file = entry["file"]
        ckpt_path = model_dir / ckpt_file
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

        model, ckpt = load_any_checkpoint(ckpt_path, torch.device("cpu"))
        model.eval()
        cfg = ckpt.get("config", {})
        arch = str(cfg.get("arch", type(model).__name__.lower()))
        in_dim = int(getattr(model, "in_dim", cfg.get("in_dim", 240)))
        repr_dim = int(getattr(model, "repr_dim", model.d_model))
        crf_order = int(getattr(model, "crf_order", cfg.get("crf_order", 1)))
        is_v4 = isinstance(model, V4FingeringBase)
        supports_anatomy = is_v4 and bool(
            getattr(model, "use_anatomy_film", False) or getattr(model, "use_ulnar_trigram", False)
        )
        use_tta_default = False if is_v4 else bool(getattr(model, "use_tta_default", True))
        local_window = int(cfg.get("local_window", 0))
        stem = ckpt_path.stem

        bb_fp32 = out_dir / f"{stem}.onnx"
        pr_fp32 = out_dir / f"{stem}.pair.onnx"
        pair_mode = ("v4_physics_held_anatomy" if supports_anatomy else "v4_physics_held") if is_v4 else "v2"

        if isinstance(model, PhysicsSliceBiLSTM):
            wrapper: nn.Module = V4PhysicsSliceBiLSTMOnnxWrapper(model, fixed_style_id=fixed_style_id)
            input_names = ["x", "pos", "midis", "t_sec", "dur_sec", "slice_ids", "hand_role_id"]
            dummy_inputs: tuple[torch.Tensor, ...] = (
                torch.randn(1, 32, in_dim),
                torch.randn(1, 32),
                torch.full((1, 32), 60, dtype=torch.long),
                torch.arange(32, dtype=torch.float32).unsqueeze(0) * 0.25,
                torch.full((1, 32), 0.30, dtype=torch.float32),
                torch.arange(32, dtype=torch.long).unsqueeze(0),
                torch.zeros(1, dtype=torch.long),
            )
            if supports_anatomy:
                input_names.append("anatomy")
                dummy_inputs = dummy_inputs + (torch.tensor([[1.0, 0.5, 0.5]], dtype=torch.float32),)
            dynamic_axes: dict[str, dict[int, str]] = {
                "x": {1: "T"},
                "pos": {1: "T"},
                "midis": {1: "T"},
                "t_sec": {1: "T"},
                "dur_sec": {1: "T"},
                "slice_ids": {1: "T"},
                "h": {1: "T"},
                "crf_logits": {1: "T"},
            }
            max_slice_exact = 0
        elif isinstance(model, (HierarchicalSliceNoteNet, HybridConformerGraph, PolyGraphBiLSTM)):
            if isinstance(model, HierarchicalSliceNoteNet):
                wrapper = V4HierarchicalSliceNoteOnnxWrapper(model, fixed_style_id=fixed_style_id)
            elif isinstance(model, HybridConformerGraph):
                wrapper = V4HybridConformerGraphOnnxWrapper(model, fixed_style_id=fixed_style_id)
            else:
                wrapper = V4PolyGraphBiLSTMOnnxWrapper(model, fixed_style_id=fixed_style_id)
            input_names = [
                "x", "pos", "midis", "t_sec", "dur_sec", "slice_ids", "hand_role_id",
                "voice_u", "voice_v", "voice_w", "held_u", "held_v", "held_w",
            ]
            sl_d = torch.arange(32, dtype=torch.long)
            sl_d[5] = sl_d[4]
            dummy_inputs = (
                torch.randn(1, 32, in_dim),
                torch.randn(1, 32),
                torch.full((1, 32), 60, dtype=torch.long),
                torch.arange(32, dtype=torch.float32).unsqueeze(0) * 0.25,
                torch.full((1, 32), 0.40, dtype=torch.float32),
                sl_d.unsqueeze(0),
                torch.zeros(1, dtype=torch.long),
                torch.arange(0, 31, dtype=torch.long),
                torch.arange(1, 32, dtype=torch.long),
                torch.ones(31, dtype=torch.float32),
                torch.arange(0, 8, dtype=torch.long),
                torch.arange(1, 9, dtype=torch.long),
                torch.ones(8, dtype=torch.float32),
            )
            if supports_anatomy:
                input_names.append("anatomy")
                dummy_inputs = dummy_inputs + (torch.tensor([[1.0, 0.5, 0.5]], dtype=torch.float32),)
            dynamic_axes = {
                "x": {1: "T"},
                "pos": {1: "T"},
                "midis": {1: "T"},
                "t_sec": {1: "T"},
                "dur_sec": {1: "T"},
                "slice_ids": {1: "T"},
                "voice_u": {0: "Ev"},
                "voice_v": {0: "Ev"},
                "voice_w": {0: "Ev"},
                "held_u": {0: "Eh"},
                "held_v": {0: "Eh"},
                "held_w": {0: "Eh"},
                "h": {1: "T"},
                "crf_logits": {1: "T"},
            }
            max_slice_exact = 0
        elif isinstance(model, SliceContextBiLSTMCRF):
            wrapper = SliceContextBiLSTMOnnxWrapper(model)
            input_names = ["x", "slice_ids"]
            dummy_inputs = (
                torch.randn(2, 32, in_dim),
                torch.arange(32, dtype=torch.long).unsqueeze(0),
            )
            dynamic_axes = {
                "x": {0: "B", 1: "T"},
                "slice_ids": {1: "T"},
                "h": {0: "B", 1: "T"},
                "crf_logits": {0: "B", 1: "T"},
            }
            max_slice_exact = 0
        elif isinstance(model, BiLSTMChordCRF) and not model.use_top_attn:
            wrapper = BiLSTMOnnxWrapper(model)
            input_names = ["x"]
            dummy_inputs = (torch.randn(2, 32, in_dim),)
            dynamic_axes = {
                "x": {0: "B", 1: "T"},
                "h": {0: "B", 1: "T"},
                "crf_logits": {0: "B", 1: "T"},
            }
            max_slice_exact = 0
        elif isinstance(model, BiLSTMChordCRF) and model.use_top_attn:
            wrapper = BiLSTMTopAttnOnnxWrapper(model)
            input_names = ["x", "pos", "slice_ids"]
            dummy_inputs = (
                torch.randn(2, 32, in_dim),
                torch.randn(1, 32),
                torch.arange(32, dtype=torch.long).unsqueeze(0),
            )
            dynamic_axes = {
                "x": {0: "B", 1: "T"},
                "pos": {1: "T"},
                "slice_ids": {1: "T"},
                "h": {0: "B", 1: "T"},
                "crf_logits": {0: "B", 1: "T"},
            }
            max_slice_exact = 0
        elif isinstance(model, ConformerCRF):
            if local_window > 0:
                wrapper = TiledConformerOnnxWrapper(model)
                max_slice_exact = local_window + 1
            else:
                wrapper = DenseConformerOnnxWrapper(model)
                max_slice_exact = 0
            input_names = ["x", "pos", "t_sec", "slice_ids"]
            dummy_inputs = (
                torch.randn(2, 32, in_dim),
                torch.randn(1, 32),
                torch.arange(32, dtype=torch.float32).unsqueeze(0) * 0.25,
                torch.arange(32, dtype=torch.long).unsqueeze(0),
            )
            dynamic_axes = {
                "x": {0: "B", 1: "T"},
                "pos": {1: "T"},
                "t_sec": {1: "T"},
                "slice_ids": {1: "T"},
                "h": {0: "B", 1: "T"},
                "crf_logits": {0: "B", 1: "T"},
            }
        else:
            raise NotImplementedError(
                f"ONNX export currently supports V4/BiLSTMChordCRF/ConformerCRF; got {type(model).__name__}"
            )

        _export_single_onnx(
            wrapper,
            dummy_inputs,
            bb_fp32,
            input_names=input_names,
            output_names=["h", "crf_logits"],
            dynamic_axes=dynamic_axes,
            opset=opset,
        )

        if is_v4:
            pair_wrapper: nn.Module = V4PhysicsPairHeadOnnxWrapper(model)
            pr_dummy: tuple[torch.Tensor, ...] = (
                torch.randn(8, repr_dim),
                torch.randn(8, repr_dim),
                torch.randn(8, 18),
                torch.randn(8),
                torch.randn(8),
                torch.full((8,), 60, dtype=torch.long),
                torch.full((8,), 62, dtype=torch.long),
                torch.zeros(8),
                torch.zeros(8),
                torch.arange(8, dtype=torch.float32) * 0.25,
                torch.arange(8, dtype=torch.float32) * 0.25 + 0.2,
                torch.full((8,), 0.4, dtype=torch.float32),
                torch.zeros(1, dtype=torch.float32),
                torch.zeros(1, dtype=torch.float32),
            )
            pr_in_names = [
                "h_u", "h_v", "rel", "pos_u", "pos_v", "midi_u", "midi_v",
                "blk_u", "blk_v", "t_u", "t_v", "dur_u", "is_intra", "is_held",
            ]
            if supports_anatomy:
                pr_dummy = pr_dummy + (torch.tensor([[1.0, 0.5, 0.5]], dtype=torch.float32),)
                pr_in_names.append("anatomy")
            _export_single_onnx(
                pair_wrapper,
                pr_dummy,
                pr_fp32,
                input_names=pr_in_names,
                output_names=["pair_logits"],
                dynamic_axes={
                    k: {0: "E"}
                    for k in ("h_u", "h_v", "rel", "pos_u", "pos_v", "midi_u", "midi_v", "blk_u", "blk_v", "t_u", "t_v", "dur_u", "pair_logits")
                },
                opset=opset,
            )
        else:
            pair_wrapper = PairHeadOnnxWrapper(model.heads)
            _export_single_onnx(
                pair_wrapper,
                (torch.randn(8, repr_dim), torch.randn(8, repr_dim), torch.randn(8, 18)),
                pr_fp32,
                input_names=["h_u", "h_v", "rel"],
                output_names=["pair_logits"],
                dynamic_axes={"h_u": {0: "E"}, "h_v": {0: "E"}, "rel": {0: "E"}, "pair_logits": {0: "E"}},
                opset=opset,
            )

        final_bb = bb_fp32
        final_pr = pr_fp32
        if quantize == "int8":
            bb_q8 = out_dir / f"{stem}.int8.onnx"
            pr_q8 = out_dir / f"{stem}.pair.int8.onnx"
            _quantize_onnx_int8(bb_fp32, bb_q8)
            _quantize_onnx_int8(pr_fp32, pr_q8)
            bb_fp32.unlink(missing_ok=True)
            pr_fp32.unlink(missing_ok=True)
            final_bb = bb_q8
            final_pr = pr_q8

        metrics_str = ""
        if verify:
            tol = 0.5 if quantize == "int8" else 1e-3
            if is_v4:
                diffs = _verify_v4_exported_model(
                    model, final_bb, final_pr, input_names, in_dim, repr_dim, fixed_style_id, tol
                )
            else:
                diffs = _verify_exported_model(model, final_bb, final_pr, input_names, in_dim, repr_dim, tol)
            metrics_str = (
                f" | verified lg_diff={diffs['max_lg_diff']:.2e}, "
                f"h_diff={diffs['max_h_diff']:.2e}, pair_diff={diffs['max_pair_diff']:.2e}"
            )

        sz = final_bb.stat().st_size + final_pr.stat().st_size
        total_bytes += sz
        print(
            f"[export-onnx] {stem} ({arch}, in={in_dim}, repr={repr_dim}, o={crf_order}, "
            f"tta={use_tta_default}, pair={pair_mode}) -> {final_bb.name} + {final_pr.name} "
            f"({sz / (1024 * 1024):.2f} MiB){metrics_str}",
            flush=True,
        )

        exported_entries.append(
            {
                "file": final_bb.name,
                "pair_file": final_pr.name,
                "pair_mode": pair_mode,
                "source_file": ckpt_file,
                "arch": arch,
                "in_dim": in_dim,
                "sem_mode": str(cfg.get("sem_mode", "none")),
                "atlas_version": str(cfg.get("atlas_version", "v1")),
                "repr_dim": repr_dim,
                "crf_order": crf_order,
                "local_window": local_window,
                "max_slice_size_exact": max_slice_exact,
                "use_tta_default": use_tta_default,
                "supports_anatomy": supports_anatomy,
                "inputs": input_names,
                "weight": float(entry.get("weight", 1.0)),
                "temperature": float(entry.get("temperature", ckpt.get("temperature", 1.0))),
            }
        )

    stage2_meta = None
    s2_spec = src_manifest.get("stage2_refiner")
    if isinstance(s2_spec, dict) and s2_spec.get("file"):
        s2_path = model_dir / s2_spec["file"]
        if not s2_path.exists():
            raise FileNotFoundError(f"Missing stage2_refiner checkpoint: {s2_path}")
        from predict_eval_v4 import load_stage2_refiner
        s2_model, s2_ck = load_stage2_refiner(s2_path, torch.device("cpu"))
        s2_cfg = s2_ck["config"]
        s2_in_dim = int(s2_cfg.get("in_dim", 240))
        s2_anat = bool(s2_cfg.get("use_anatomy_film", False))
        s2_wrap = Stage2DualHandRefinerOnnxWrapper(s2_model).eval()
        s2_onnx = out_dir / f"{s2_path.stem}.onnx"
        s2_in_names = ["x", "s2_feat", "pos", "midis", "t_sec", "dur_sec", "slice_ids"]
        s2_dummy: tuple[torch.Tensor, ...] = (
            torch.randn(1, 32, s2_in_dim),
            torch.randn(1, 32, 66),
            torch.randn(1, 32),
            torch.full((1, 32), 60, dtype=torch.long),
            torch.arange(32, dtype=torch.float32).unsqueeze(0) * 0.25,
            torch.full((1, 32), 0.30, dtype=torch.float32),
            torch.arange(32, dtype=torch.long).unsqueeze(0),
        )
        if s2_anat:
            s2_in_names.append("anatomy")
            s2_dummy = s2_dummy + (torch.tensor([[1.0, 0.5, 0.5]], dtype=torch.float32),)
        _export_single_onnx(
            s2_wrap,
            s2_dummy,
            s2_onnx,
            input_names=s2_in_names,
            output_names=["res_logits"],
            dynamic_axes={k: {1: "T"} for k in ("x", "s2_feat", "pos", "midis", "t_sec", "dur_sec", "slice_ids", "res_logits")},
            opset=opset,
        )
        total_bytes += s2_onnx.stat().st_size
        stage2_meta = {
            "file": s2_onnx.name,
            "alpha": float(s2_spec.get("alpha", 1.0)),
            "in_dim": s2_in_dim,
            "sem_mode": str(s2_cfg.get("sem_mode", "none")),
            "atlas_version": str(s2_cfg.get("atlas_version", "v1")),
            "supports_anatomy": s2_anat,
            "inputs": s2_in_names,
        }
        print(f"[export-onnx] stage2 {s2_onnx.name} ({s2_onnx.stat().st_size/(1024*1024):.2f} MiB)", flush=True)

    out_manifest = {
        "format": "onnx-v1",
        "precision": "int8" if quantize == "int8" else "fp32",
        "version": src_manifest.get("version", "v4.0"),
        "source_manifest_sha256": source_sha,
        "style_id": fixed_style_id,
        "use_tta": bool(src_manifest.get("use_tta", False)),
        "use_marginals": bool(src_manifest.get("use_marginals", True)),
        "motif_pool": float(src_manifest.get("motif_pool", 0.0)),
        "ar_alpha": float(src_manifest.get("ar_alpha", 0.0)),
        "ar_beam": int(src_manifest.get("ar_beam", 8)),
        "transition_mode": str(src_manifest.get("transition_mode", "legacy")),
        "aux_voice_weight": float(src_manifest.get("aux_voice_weight", 0.15)),
        "supports_anatomy": any(bool(e.get("supports_anatomy", False)) for e in exported_entries),
        "structured_weights": src_manifest.get("structured_weights", {}),
        "models": exported_entries,
        **({"stage2_refiner": stage2_meta} if stage2_meta is not None else {}),
    }
    out_manifest_path = out_dir / "manifest.json"
    out_manifest_path.write_text(json.dumps(out_manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[export-onnx] Wrote {out_manifest_path} ({len(exported_entries)} models, "
        f"{total_bytes / (1024 * 1024):.2f} MiB total, precision={out_manifest['precision']})",
        flush=True,
    )
    return out_manifest_path


def package_onnx_bundle(onnx_dir: Path, archive_path: Path | None = None) -> tuple[Path, Path]:
    """Create a deterministic tar.gz + .sha256 release archive from an exported ONNX directory."""
    manifest_path = onnx_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing ONNX manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "onnx-v1":
        raise ValueError(f"Expected onnx-v1 manifest in {manifest_path}")

    version = str(manifest.get("version", "v2.9"))
    precision = str(manifest.get("precision", "fp32"))
    suffix = "" if precision == "fp32" else f"-{precision}"
    out_archive = archive_path or (onnx_dir.parent / f"auto-fingering-{version}-onnx{suffix}.tar.gz")
    out_archive.parent.mkdir(parents=True, exist_ok=True)

    files_to_pack: list[Path] = [manifest_path]
    for entry in manifest.get("models", []):
        for key in ("file", "pair_file"):
            rel = entry.get(key)
            if rel:
                p = onnx_dir / rel
                if not p.exists():
                    raise FileNotFoundError(f"Missing ONNX asset referenced in manifest: {p}")
                files_to_pack.append(p)

    # Sort & zero metadata for reproducible release archives
    seen: set[str] = set()
    unique_files: list[Path] = []
    for p in files_to_pack:
        if p.name not in seen:
            seen.add(p.name)
            unique_files.append(p)
    unique_files.sort(key=lambda p: p.name)

    def _normalize_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.uid = 0
        ti.gid = 0
        ti.uname = ""
        ti.gname = ""
        ti.mtime = 0
        ti.mode = 0o644
        return ti

    with tarfile.open(out_archive, "w:gz", compresslevel=6) as tf:
        for p in unique_files:
            tf.add(p, arcname=p.name, filter=_normalize_tarinfo)

    sha256 = hashlib.sha256()
    with out_archive.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)
    digest = sha256.hexdigest()
    sha_path = Path(f"{out_archive}.sha256")
    sha_path.write_text(f"{digest}  {out_archive.name}\n", encoding="utf-8")

    sz_mb = out_archive.stat().st_size / (1024 * 1024)
    print(
        f"[package-onnx] Wrote {out_archive} ({sz_mb:.2f} MiB, {len(unique_files)} files) "
        f"and {sha_path.name} (sha256={digest[:16]}...)",
        flush=True,
    )
    return out_archive, sha_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "local-service")
    parser.add_argument("--output-dir", type=Path, default=None, help="Defaults to <model-dir>/onnx")
    parser.add_argument("--quantize", choices=("none", "int8"), default="none")
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--package", action="store_true", help="Also package exported ONNX files into a release .tar.gz + .sha256.")
    parser.add_argument("--package-only", action="store_true", help="Package existing <output-dir> without re-exporting from .pt checkpoints.")
    parser.add_argument("--archive-path", type=Path, default=None, help="Optional custom output path for the .tar.gz archive.")
    args = parser.parse_args(argv)

    out_dir = args.output_dir or (args.model_dir / "onnx")
    if not args.package_only:
        export_ensemble(
            model_dir=args.model_dir,
            output_dir=out_dir,
            quantize=args.quantize,
            opset=args.opset,
            verify=not args.no_verify,
        )
    if args.package or args.package_only:
        package_onnx_bundle(out_dir, archive_path=args.archive_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
