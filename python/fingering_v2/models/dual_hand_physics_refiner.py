"""Stage-2 Dual-Hand + 3D-MuJoCo-Trajectory + Motif-Consensus Physics Refiner.

Takes calibrated Stage-1 ensemble marginals `q[t]` (and optionally partner-hand Stage-1
marginals when both hands exist) and computes a 66-dim continuous biomechanical & structural
trajectory state:
  - 0..24  : Stage-1 marginal neighborhood `q[t-2], q[t-1], q[t], q[t+1], q[t+2]` (25 dims)
  - 25..26 : Entropy `H(q[t])`, top1-top2 margin (2 dims)
  - 27..31 : Exact expected active HELD-FINGER occupancy `h_occ[t, 0..4]` (5 dims)
  - 32..46 : Per-finger recency `[used_f, (last_pos_f - pos[t])/14, log1p(dt_f)]` (15 dims)
  - 47..53 : Expected 3D MuJoCo wrist trajectory kinematics:
             `[w_x_rel, w_y_norm, dw_x_prev, dw_x_next, wrist_vel_prev, wrist_accel, dw_y_prev]` (7 dims)
  - 54..59 : Piece-wide 4-note pitch-contour motif posterior consensus `[q_motif(5), has_motif(1)]` (6 dims)
  - 60..65 : Simultaneous other-hand posterior & 3D wrist proximity `[q_other_mirror(5), has_other(1)]` (6 dims)

Predicts a zero-initialized residual 125-dim (or 25-dim) CRF logit refinement + PhysicsPotentialLayer.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .bilstm_chord_crf import BiLSTMBlock
from .heads import DropPath, LockedDropout, UnifiedCRFHeads
from .v4_blocks import HandAnatomyFiLM, IntraChordEdgeAttention, MotifRoPEAttention, MultiScaleGatedConv
from physics_prior import BiomechanicalPhysicsEngine, PhysicsPotentialLayer, load_mujoco_atlas, resolve_atlas_paths

STAGE2_PHYS_DIM = 66

_ATLAS_CACHE: dict[str, dict[str, np.ndarray]] = {}


def _get_atlas(atlas_version: str = "v1") -> dict[str, np.ndarray]:
    if atlas_version not in _ATLAS_CACHE:
        p, _ = resolve_atlas_paths(atlas_version)
        _ATLAS_CACHE[atlas_version] = load_mujoco_atlas(p)
    return _ATLAS_CACHE[atlas_version]


def compute_stage2_physics_trajectory_features(
    probs: np.ndarray,
    enc: dict,
    partner_probs: np.ndarray | None = None,
    partner_enc: dict | None = None,
    atlas_version: str = "v1",
) -> np.ndarray:
    """Compute exact 66-dim 3D-MuJoCo-trajectory, held-occupancy, motif, & dual-hand features `(N, 66)`."""
    n = len(probs)
    out = np.zeros((n, STAGE2_PHYS_DIM), dtype=np.float32)
    if n == 0:
        return out

    p = np.asarray(probs, dtype=np.float32)
    pos = np.asarray(enc["pos"], dtype=np.float32)
    t_sec = np.asarray(enc["t_sec"], dtype=np.float32)
    dur_sec = np.asarray(enc["dur_sec"], dtype=np.float32)
    slice_ids = np.asarray(enc["slice_ids"], dtype=np.int64)
    black = (np.asarray(enc["x"][:, 1], dtype=np.float32) > 0.5).astype(np.int64)

    # 1. Local probability neighborhood q[t-2..t+2] (0..24) + entropy & margin (25..26)
    out[:, 10:15] = p
    if n > 1:
        out[1:, 5:10] = p[:-1]
        out[:-1, 15:20] = p[1:]
    if n > 2:
        out[2:, 0:5] = p[:-2]
        out[:-2, 20:25] = p[2:]
    p_safe = np.clip(p, 1e-6, 1.0)
    out[:, 25] = -(p_safe * np.log(p_safe)).sum(axis=1) / np.log(5.0)
    part_s = np.sort(p, axis=1)
    out[:, 26] = part_s[:, -1] - part_s[:, -2]

    # 2. Exact expected ACTIVE HELD-FINGER occupancy (27..31) & causal finger recency (32..46)
    end_sec = t_sec + dur_sec
    _, starts = np.unique(slice_ids, return_index=True)
    ends = np.append(starts[1:], n)

    active: list[tuple[float, np.ndarray]] = []
    used = np.zeros(5, dtype=np.float32)
    last_pos_num = np.zeros(5, dtype=np.float32)
    last_t_num = np.zeros(5, dtype=np.float32)

    for st, en in zip(starts, ends):
        tk = float(t_sec[st])
        active = [(et, pf) for et, pf in active if et > tk + 0.015]
        if active:
            # Probability that each finger f is currently held by at least one active note
            not_held = np.ones(5, dtype=np.float32)
            for _, pf in active:
                not_held *= np.clip(1.0 - pf, 0.0, 1.0)
            held_occ = 1.0 - not_held
            out[st:en, 27:32] = held_occ[None, :]

        safe_u = np.maximum(used, 1e-4)
        mean_pos = np.where(used > 1e-3, last_pos_num / safe_u, 0.0)
        mean_t = np.where(used > 1e-3, last_t_num / safe_u, 0.0)
        for t in range(int(st), int(en)):
            for f in range(5):
                base = 32 + f * 3
                if used[f] > 1e-3:
                    out[t, base + 0] = min(1.0, float(used[f]))
                    out[t, base + 1] = float(np.clip((mean_pos[f] - pos[t]) / 14.0, -2.0, 2.0))
                    out[t, base + 2] = float(np.log1p(max(0.0, t_sec[t] - mean_t[f])))

        for t in range(int(st), int(en)):
            pt = p[t]
            used = used * (1.0 - pt) + pt
            last_pos_num = last_pos_num * (1.0 - pt) + pt * pos[t]
            last_t_num = last_t_num * (1.0 - pt) + pt * t_sec[t]
            active.append((float(end_sec[t]), pt))

    # 3. Expected 3D MuJoCo wrist trajectory kinematics (47..53)
    atlas = _get_atlas(atlas_version)
    # single_wrist_rel: (5, 2, 4) -> [wx_rel_m, wy_m, wz_m, wyaw_rad]
    sw = atlas["single_wrist_rel"]
    wx_rel_wk_tbl = sw[:, :, 0] / 0.0235  # (5, 2) in white-key units
    wy_norm_tbl = (sw[:, :, 1] - 0.24) / 0.05  # (5, 2)

    wx_rel_t = (p * wx_rel_wk_tbl[:, black].T).sum(axis=1)  # (N,)
    wx_abs_t = pos * 0.5 + wx_rel_t                        # expected absolute wrist X (white keys)
    wy_t = (p * wy_norm_tbl[:, black].T).sum(axis=1)       # expected wrist depth Y

    # Compute slice-mean wrist trajectory so chords have one coherent wrist coordinate
    sl_cnt = (ends - starts).astype(np.float32)
    sl_wx = np.add.reduceat(wx_abs_t, starts) / sl_cnt
    sl_wy = np.add.reduceat(wy_t, starts) / sl_cnt
    sl_t0 = t_sec[starts]
    m_sl = len(starts)

    dwx_p = np.zeros(m_sl, dtype=np.float32)
    dwx_n = np.zeros(m_sl, dtype=np.float32)
    dwy_p = np.zeros(m_sl, dtype=np.float32)
    vel_p = np.zeros(m_sl, dtype=np.float32)
    acc = np.zeros(m_sl, dtype=np.float32)
    if m_sl > 1:
        dx = np.diff(sl_wx)
        dy = np.diff(sl_wy)
        dt = np.maximum(0.05, np.diff(sl_t0))
        dwx_p[1:] = dx
        dwx_n[:-1] = dx
        dwy_p[1:] = dy
        vel_p[1:] = dx / (dt + 0.08)
        if m_sl > 2:
            vel_n = np.zeros(m_sl, dtype=np.float32)
            vel_n[:-1] = dx / (dt + 0.08)
            acc = vel_n - vel_p

    sl_local = np.repeat(np.arange(m_sl, dtype=np.int64), ends - starts)
    out[:, 47] = np.clip(wx_rel_t / 3.0, -2.0, 2.0)
    out[:, 48] = np.clip(wy_t, -2.0, 2.0)
    out[:, 49] = np.clip(dwx_p[sl_local] / 7.0, -2.0, 2.0)
    out[:, 50] = np.clip(dwx_n[sl_local] / 7.0, -2.0, 2.0)
    out[:, 51] = np.clip(vel_p[sl_local] / 15.0, -3.0, 3.0)
    out[:, 52] = np.clip(acc[sl_local] / 20.0, -3.0, 3.0)
    out[:, 53] = np.clip(dwy_p[sl_local] / 2.0, -2.0, 2.0)

    # 4. Piece-wide 4-note pitch-contour motif posterior consensus (54..59)
    if n >= 4:
        groups: dict[tuple[int, int, int], list[int]] = {}
        for i in range(1, n - 2):
            if slice_ids[i - 1] < slice_ids[i] < slice_ids[i + 1] < slice_ids[i + 2]:
                key = (
                    int(round(float(pos[i] - pos[i - 1]) * 2.0)),
                    int(round(float(pos[i + 1] - pos[i]) * 2.0)),
                    int(round(float(pos[i + 2] - pos[i + 1]) * 2.0)),
                )
                groups.setdefault(key, []).append(i)
        for idxs in groups.values():
            if len(idxs) >= 2:
                # Leave-one-out mean posterior across all OTHER occurrences of the same motif!
                sum_p = p[idxs].sum(axis=0)
                cnt_m = len(idxs) - 1
                conf = min(1.0, cnt_m / 4.0)
                for idx in idxs:
                    out[idx, 54:59] = (sum_p - p[idx]) / cnt_m
                    out[idx, 59] = conf

    # 5. Simultaneous Dual-Hand Partner Posterior & Coordination (60..65)
    if partner_probs is not None and partner_enc is not None and len(partner_probs) > 0:
        pt_o = np.asarray(partner_enc["t_sec"], dtype=np.float32)
        pp_o = np.asarray(partner_probs, dtype=np.float32)
        # Align each note's onset to nearest simultaneous partner notes within +-0.08s
        j_left = np.searchsorted(pt_o, t_sec - 0.08, side="left")
        j_right = np.searchsorted(pt_o, t_sec + 0.08, side="right")
        for i in range(n):
            a, b = int(j_left[i]), int(j_right[i])
            if b > a:
                out[i, 60:65] = pp_o[a:b].mean(axis=0)
                out[i, 65] = 1.0

    return out


class DualHandPhysicsRefiner(nn.Module):
    """Lightweight residual Stage-2 refiner over (240 score + 66 physics-trajectory/dual-hand features).

    Zero-initialized CRF output head guarantees exact Stage-1 identity at step 0 so training
    strictly learns trajectory-level corrections (wrist smoothness, held-finger conflicts,
    motif consistency, chord coordination, and dual-hand coupling).
    """

    def __init__(
        self,
        in_dim: int = 240,
        d_model: int = 256,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.30,
        drop_path: float = 0.08,
        local_window: int = 64,
        crf_order: int = 2,
        use_physics: bool = True,
        atlas_version: str = "v1",
        use_anatomy_film: bool = False,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.repr_dim = int(d_model)
        self.crf_order = int(crf_order)
        self.use_physics = bool(use_physics)
        self.atlas_version = str(atlas_version)
        self.use_anatomy_film = bool(use_anatomy_film)

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim + STAGE2_PHYS_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            LockedDropout(min(0.20, dropout * 0.6)),
        )
        dp_rates = [drop_path * i / max(1, n_layers - 1) for i in range(n_layers)]
        self.lstms = nn.ModuleList([BiLSTMBlock(d_model, dropout=dropout, drop_path=dp_rates[i]) for i in range(n_layers)])
        self.chord_attn = IntraChordEdgeAttention(d_model, n_heads=n_heads, dropout=dropout * 0.8)
        self.motif_attn = MotifRoPEAttention(d_model, n_heads=n_heads, local_window=local_window, dropout=dropout * 0.75)
        self.ms_conv = MultiScaleGatedConv(d_model, dropout=dropout)
        self.anatomy_film = HandAnatomyFiLM(d_model) if self.use_anatomy_film else None
        self.final_norm = nn.LayerNorm(d_model)

        self.heads = UnifiedCRFHeads(
            d_model,
            dropout=dropout,
            detach_pair_grad=False,
            crf_order=self.crf_order,
            use_locked_dropout=False,
            use_head_norm=True,
        )
        nn.init.zeros_(self.heads.crf[-1].weight)
        nn.init.zeros_(self.heads.crf[-1].bias)
        if self.heads.crf_trigram is not None:
            nn.init.zeros_(self.heads.crf_trigram[-1].weight)
            nn.init.zeros_(self.heads.crf_trigram[-1].bias)

        self.physics_engine = BiomechanicalPhysicsEngine(atlas_version=self.atlas_version) if self.use_physics else None
        self.physics_pot = PhysicsPotentialLayer(d_model, hidden=32, dropout=min(0.20, dropout * 0.5)) if self.use_physics else None

    def forward(
        self,
        x: torch.Tensor,
        s2_feat: torch.Tensor,
        pos: torch.Tensor,
        midis: torch.Tensor,
        t_sec: torch.Tensor,
        dur_sec: torch.Tensor,
        slice_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        anatomy_vec: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        all_valid: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if all_valid is None:
            all_valid = bool(valid_mask.all().item())
        if not all_valid and lengths is None:
            lengths = valid_mask.sum(dim=1).clamp_min(1).cpu()
        black = x[:, :, 1]

        h = self.in_proj(torch.cat([x, s2_feat.to(x.dtype)], dim=-1))
        for i, blk in enumerate(self.lstms):
            h = blk(h, valid_mask, lengths=lengths, all_valid=all_valid)
            if i == 0:
                h = h + self.chord_attn(h, pos, black, slice_ids, valid_mask)
                h = h + self.ms_conv(h, valid_mask)
        h = h + self.motif_attn(h, pos, t_sec, dur_sec, slice_ids, valid_mask)
        h = self.final_norm(h)
        if self.anatomy_film is not None and anatomy_vec is not None:
            h = self.anatomy_film(h, anatomy_vec=anatomy_vec)

        res_lg = self.heads.forward_crf(h)
        if self.physics_pot is not None and self.physics_engine is not None:
            phi_u = self.physics_engine.compute_unary_physics(x, black, anatomy_vec=anatomy_vec)
            phi_t = self.physics_engine.compute_step_transition_physics(
                pos, midis, black, t_sec, dur_sec, slice_ids, valid_mask, anatomy_vec=anatomy_vec
            )
            phys_25 = self.physics_pot(h, phi_u, phi_t)
            if res_lg.shape[-1] == 125:
                B, T, _ = phys_25.shape
                res_lg = res_lg + phys_25.view(B, T, 1, 5, 5).expand(B, T, 5, 5, 5).reshape(B, T, 125)
            else:
                res_lg = res_lg + phys_25
        return h, res_lg
