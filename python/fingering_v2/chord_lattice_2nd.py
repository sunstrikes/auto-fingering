"""2nd-Order 10-State Monotonic Slice-Level Hand-Shape Lattice CRF (PyTorch GPU + FP64 NumPy).

Extends `chord_lattice.py` from 1st-order `(c_{s-1} -> c_s)` to exact 2nd-order
`(c_{s-2}, c_{s-1} -> c_s)` over the <=10 strictly monotonic finger tuples per onset slice:
  - Atomic parallel double-notes `(1,3) -> (2,4) -> (3,5)` and chord progressions (k=1..5)
  - 0% duplicate / non-monotonic chord violations natively by state-space construction
  - Exact 2nd-order slice-level 3D MuJoCo wrist minimum-jerk acceleration & outer/inner-voice
    trigram momentum potentials across chords of ANY size k in 1..5
  - Exact FP32 GPU forward log-partition (O(M) batched 10x10x10 contraction, <35 MB VRAM)
  - Exact FP64 NumPy forward-backward marginals, adjacent-slice Bethe MI, and 2nd-order Viterbi
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from chord_lattice import (
    MAX_CHORD_K,
    MAX_STATES,
    SLICE_N_STATES_NP,
    SLICE_TUPLES,
    SLICE_TUPLES_NP,
    build_slice_lattice_tensors,
)

# Precompute top-finger (pinky-side, last rank) and bottom-finger (thumb-side, rank 0) for every (k, c)
SLICE_TOP_FINGER_NP = np.zeros((MAX_CHORD_K + 1, MAX_STATES), dtype=np.int64)
SLICE_BOT_FINGER_NP = np.zeros((MAX_CHORD_K + 1, MAX_STATES), dtype=np.int64)
for _k, _tups in SLICE_TUPLES.items():
    for _c, _tup in enumerate(_tups):
        SLICE_BOT_FINGER_NP[_k, _c] = _tup[0]
        SLICE_TOP_FINGER_NP[_k, _c] = _tup[-1]

SLICE_TRIG_PHYS_DIM = 8


class SliceLattice2ndOrderHead(nn.Module):
    """Neural + 3D-MuJoCo-Physics 2nd-order potential generator for 10-state slice lattice CRF.

    Produces:
      - `top_trig (B, M, 125)`: outer/melody-voice finger trigram `(top(c_{s-2}), top(c_{s-1}), top(c_s))`
      - `bot_trig (B, M, 125)`: inner/bass-voice finger trigram `(bot(c_{s-2}), bot(c_{s-1}), bot(c_s))`
      - `phys_gate (B, M, 8)` + `phys_mlp/lin`: context-modulated 3D slice wrist min-jerk & oscillation
        potentials over `(c_{s-2}, c_{s-1}, c_s)` (zero-initialized so step 0 starts clean).
    """

    def __init__(self, repr_dim: int, dropout: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(repr_dim)
        self.drop = nn.Dropout(min(0.25, dropout * 0.7))
        self.top_trig_head = nn.Linear(repr_dim, 125)
        self.bot_trig_head = nn.Linear(repr_dim, 125)
        # Mild zero-init on neural trigram heads so 1st-order + physics stabilize early
        nn.init.zeros_(self.top_trig_head.weight)
        nn.init.zeros_(self.top_trig_head.bias)
        nn.init.zeros_(self.bot_trig_head.weight)
        nn.init.zeros_(self.bot_trig_head.bias)

        self.phys_gate = nn.Linear(repr_dim, SLICE_TRIG_PHYS_DIM)
        self.phys_mlp = nn.Sequential(
            nn.Linear(SLICE_TRIG_PHYS_DIM, 20),
            nn.SiLU(),
            nn.Linear(20, 1),
        )
        self.phys_lin = nn.Linear(SLICE_TRIG_PHYS_DIM, 1, bias=False)
        nn.init.zeros_(self.phys_gate.weight)
        nn.init.zeros_(self.phys_gate.bias)
        nn.init.zeros_(self.phys_mlp[-1].weight)
        nn.init.zeros_(self.phys_mlp[-1].bias)
        nn.init.zeros_(self.phys_lin.weight)

    def forward_slice_repr(self, h_sl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Given pooled slice repr `h_sl (B, M, D)`, return `(top_trig [B,M,125], bot_trig [B,M,125], g_phys [B,M,8])`."""
        hn = self.drop(self.norm(h_sl))
        top_t = self.top_trig_head(hn)
        bot_t = self.bot_trig_head(hn)
        g_p = 1.0 + 0.8 * torch.tanh(self.phys_gate(hn))
        return top_t, bot_t, g_p

    def score_slice_trigrams(
        self,
        h_sl: torch.Tensor,
        sl_k: torch.Tensor,
        sl_wx: torch.Tensor,
        sl_wy: torch.Tensor,
        sl_t: torch.Tensor,
        sl_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Compute full 2nd-order `(B, M, 10, 10, 10)` slice-trigram potentials (zero at s < 2).

        Args:
          h_sl:   (B, M, D) slice-pooled representations
          sl_k:   (B, M) note counts per slice
          sl_wx:  (B, M, 10) expected 3D wrist X (in white-key units) for each slice state c=0..9
          sl_wy:  (B, M, 10) expected 3D wrist Y (normalized) for each slice state c=0..9
          sl_t:   (B, M) slice onset times in seconds
          sl_valid: (B, M) bool
        """
        B, M, _ = h_sl.shape
        device = h_sl.device
        out = h_sl.new_zeros((B, M, MAX_STATES, MAX_STATES, MAX_STATES), dtype=torch.float32)
        if M < 3:
            return out

        top_t, bot_t, g_p = self.forward_slice_repr(h_sl)  # (B, M, 125), (B, M, 125), (B, M, 8)
        top_tbl = torch.from_numpy(SLICE_TOP_FINGER_NP).to(device)  # (6, 10)
        bot_tbl = torch.from_numpy(SLICE_BOT_FINGER_NP).to(device)  # (6, 10)
        k_safe = sl_k.clamp(0, MAX_CHORD_K)
        top_f = top_tbl[k_safe]  # (B, M, 10) in 0..4
        bot_f = bot_tbl[k_safe]  # (B, M, 10) in 0..4

        # Gather outer (top) and inner (bot) neural trigram logits for s = 2..M-1
        # Flat index in 0..124 = f_{s-2} * 25 + f_{s-1} * 5 + f_s
        t0, t1, t2 = top_f[:, :-2], top_f[:, 1:-1], top_f[:, 2:]  # (B, M-2, 10)
        b0, b1, b2 = bot_f[:, :-2], bot_f[:, 1:-1], bot_f[:, 2:]
        idx_top = (t0[:, :, :, None, None] * 25 + t1[:, :, None, :, None] * 5 + t2[:, :, None, None, :]).reshape(B, M - 2, 1000)
        idx_bot = (b0[:, :, :, None, None] * 25 + b1[:, :, None, :, None] * 5 + b2[:, :, None, None, :]).reshape(B, M - 2, 1000)

        s_top = top_t[:, 2:].float().gather(2, idx_top).view(B, M - 2, 10, 10, 10)
        s_bot = bot_t[:, 2:].float().gather(2, idx_bot).view(B, M - 2, 10, 10, 10)
        # Weight bot_trig half on single-note slices (where top == bot) and equal on chords
        is_ch = (sl_k[:, 2:] >= 2).float().view(B, M - 2, 1, 1, 1)
        neural_tri = s_top + (0.25 + 0.75 * is_ch) * s_bot

        # 3D MuJoCo Slice-Level Wrist Minimum-Jerk Acceleration + Voice Continuity Physics (8 dims)
        wx0, wx1, wx2 = sl_wx[:, :-2].float(), sl_wx[:, 1:-1].float(), sl_wx[:, 2:].float()
        wy0, wy1, wy2 = sl_wy[:, :-2].float(), sl_wy[:, 1:-1].float(), sl_wy[:, 2:].float()
        dt01 = (sl_t[:, 1:-1] - sl_t[:, :-2]).float().clamp_min(0.05).view(B, M - 2, 1, 1, 1) + 0.10
        dt12 = (sl_t[:, 2:] - sl_t[:, 1:-1]).float().clamp_min(0.05).view(B, M - 2, 1, 1, 1) + 0.10

        dx01 = wx1[:, :, None, :, None] - wx0[:, :, :, None, None]
        dx12 = wx2[:, :, None, None, :] - wx1[:, :, None, :, None]
        vx01 = dx01 / dt01
        vx12 = dx12 / dt12
        jerk_x = ((vx12 - vx01).abs() / 12.0).clamp(0.0, 4.0)
        rev_x = ((dx01 * dx12) < -0.25).float() * (dx01.abs() + dx12.abs()).clamp(0.0, 4.0) / 4.0

        dy01 = (wy1[:, :, None, :, None] - wy0[:, :, :, None, None]) / dt01
        dy12 = (wy2[:, :, None, None, :] - wy1[:, :, None, :, None]) / dt12
        jerk_y = ((dy12 - dy01).abs() / 6.0).clamp(0.0, 4.0)

        # Top-voice and bottom-voice finger monotonicity / oscillation / return features
        t0e, t1e, t2e = t0[:, :, :, None, None], t1[:, :, None, :, None], t2[:, :, None, None, :]
        b0e, b1e, b2e = b0[:, :, :, None, None], b1[:, :, None, :, None], b2[:, :, None, None, :]
        top_mono = (((t0e < t1e) & (t1e < t2e)) | ((t0e > t1e) & (t1e > t2e))).float()
        top_osc = ((t0e == t2e) & (t0e != t1e)).float()
        bot_mono = (((b0e < b1e) & (b1e < b2e)) | ((b0e > b1e) & (b1e > b2e))).float()
        bot_osc = ((b0e == b2e) & (b0e != b1e)).float()
        # Fast-passage indicator for jerk scaling
        fast_gate = ((dt01 + dt12) < 0.70).float().expand_as(jerk_x)

        phi_s = torch.stack(
            [jerk_x, jerk_y, rev_x, jerk_x * fast_gate, top_mono, top_osc, bot_mono, bot_osc],
            dim=-1,
        )  # (B, M-2, 10, 10, 10, 8)

        gp2 = g_p[:, 2:].float().view(B, M - 2, 1, 1, 1, SLICE_TRIG_PHYS_DIM)
        mod_p = (phi_s * gp2).to(h_sl.dtype)
        phys_tri = (self.phys_mlp(mod_p) + self.phys_lin(mod_p)).squeeze(-1).float()

        val2 = (sl_valid[:, :-2] & sl_valid[:, 1:-1] & sl_valid[:, 2:]).float().view(B, M - 2, 1, 1, 1)
        out[:, 2:] = (neural_tri + phys_tri) * val2
        return out


def compute_slice_state_wrist_centers(
    single_wrist_rel: torch.Tensor,
    pos: torch.Tensor,
    black: torch.Tensor,
    slice_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    M: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-slice state wrist centers `(sl_wx [B,M,10], sl_wy [B,M,10])`, `sl_idx`, `sl_k`, `sl_t`."""
    device = pos.device
    B, T = pos.shape
    tuples_t = torch.from_numpy(SLICE_TUPLES_NP).to(device)

    is_new = torch.zeros((B, T), dtype=torch.bool, device=device)
    is_new[:, 0] = valid_mask[:, 0]
    if T > 1:
        is_new[:, 1:] = valid_mask[:, 1:] & (slice_ids[:, 1:] != slice_ids[:, :-1])
    sl_idx = (is_new.long().cumsum(dim=1) - 1).clamp_min(0)
    sl_k = torch.zeros((B, M), dtype=torch.long, device=device)
    sl_k.scatter_add_(1, sl_idx, valid_mask.long())
    sl_end_cum = sl_k.cumsum(dim=1)
    sl_start = sl_end_cum - sl_k
    t_arange = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    rank_in_sl = (t_arange - sl_start.gather(1, sl_idx)).clamp(0, MAX_CHORD_K - 1)

    note_k = sl_k.gather(1, sl_idx).clamp(0, MAX_CHORD_K)
    note_ok = valid_mask & (sl_k.gather(1, sl_idx) <= MAX_CHORD_K)
    finger_map = tuples_t[note_k, :, rank_in_sl]  # (B, T, 10)
    f_clamped = finger_map.clamp_min(0)

    b_idx = (black > 0.5).long()  # (B, T)
    sw_x_tbl = (single_wrist_rel[:, :, 0].float() / (23.5 / 1000.0)).T.contiguous()  # (2, 5)
    sw_y_tbl = ((single_wrist_rel[:, :, 1].float() - 0.24) / 0.05).T.contiguous()   # (2, 5)
    note_wx_5 = pos.float().unsqueeze(-1) * 0.5 + sw_x_tbl[b_idx]  # (B, T, 5)
    note_wy_5 = sw_y_tbl[b_idx]                                    # (B, T, 5)

    m_ok = (note_ok.unsqueeze(-1) & (finger_map >= 0)).float()
    wx_c = note_wx_5.gather(2, f_clamped) * m_ok
    wy_c = note_wy_5.gather(2, f_clamped) * m_ok

    sl_wx = pos.new_zeros((B, M, MAX_STATES), dtype=torch.float32)
    sl_wy = pos.new_zeros((B, M, MAX_STATES), dtype=torch.float32)
    sl_wx.scatter_add_(1, sl_idx.unsqueeze(-1).expand(B, T, MAX_STATES), wx_c)
    sl_wy.scatter_add_(1, sl_idx.unsqueeze(-1).expand(B, T, MAX_STATES), wy_c)
    denom = sl_k.clamp_min(1).float().unsqueeze(-1)
    return sl_wx / denom, sl_wy / denom, sl_idx, sl_k, m_ok


def partial_slice_lattice_2nd_crf_loss(
    unary_logits: torch.Tensor,
    slice_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    y: torch.Tensor,
    trans2: torch.Tensor | None = None,
    noise: torch.Tensor | float = 0.005,
    sample_weights: torch.Tensor | None = None,
    intra_edge_scores: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    voice_edge_scores: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    held_edge_scores: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact 2nd-order 10-state slice-lattice partial-label CRF NLL in FP32.

    Uses scaled probability-space batched 10x10x10 contraction (`einsum("bij,bijk->bjk")`)
    across slices s=0..M-1 (numerically stabilized at every slice step, <35 MB VRAM),
    with automatic exact reduction to 1st-order when `trans2 is None` or `M < 3`.
    """
    lat = build_slice_lattice_tensors(
        unary_logits,
        slice_ids,
        valid_mask,
        y,
        intra_edge_scores=intra_edge_scores,
        voice_edge_scores=voice_edge_scores,
        held_edge_scores=held_edge_scores,
    )
    emit = lat["emit"]                    # (B, M, 10)
    trans1 = lat["trans"]                 # (B, max(1, M-1), 10, 10)
    state_valid = lat["state_valid"]      # (B, M, 10)
    sl_valid = lat["sl_valid"]            # (B, M)
    sl_obs_match = lat["sl_obs_match"]    # (B, M, 10)
    eff_obs = lat["effective_obs_slice"]  # (B, M)
    sl_has_label = lat["sl_has_label"]    # (B, M)
    M = lat["M"]
    B = emit.shape[0]
    device = emit.device

    if isinstance(noise, torch.Tensor):
        eps = noise.float().view(B, 1, 1)
    else:
        eps = float(noise)

    emit_masked = emit.masked_fill(~state_valid, -1e4)
    obs_prob = torch.where(
        eff_obs.unsqueeze(-1),
        eps + (1.0 - eps) * sl_obs_match.float(),
        torch.ones_like(emit),
    ) * state_valid.float()

    # Step 0: (2B, 10)
    e0 = emit_masked[:, 0]
    e0_max = e0.detach().amax(dim=-1, keepdim=True)
    v0 = (e0 - e0_max).exp() * state_valid[:, 0].float()
    v0_obs = v0 * obs_prob[:, 0]
    alpha0 = torch.cat([v0, v0_obs], dim=0)  # (2B, 10)
    log_z = e0_max.squeeze(-1).repeat(2)

    if M == 1:
        log_z_both = log_z + alpha0.sum(dim=-1).clamp_min(1e-30).log()
    else:
        # Step 1: (2B, 10, 10) over (c_0, c_1)
        sc1 = trans1[:, 0] + emit_masked[:, 1].unsqueeze(1)  # (B, 10, 10)
        vp1 = state_valid[:, 0].unsqueeze(2) & state_valid[:, 1].unsqueeze(1)
        sc1 = sc1.masked_fill(~vp1, -1e4)
        s1_max = sc1.detach().amax(dim=(-2, -1), keepdim=True)
        w1 = (sc1 - s1_max).exp() * vp1.float()
        w1_obs = w1 * obs_prob[:, 1].unsqueeze(1)
        W1 = torch.cat([w1, w1_obs], dim=0)  # (2B, 10, 10)
        # alpha[2B, c0, c1] = alpha0[2B, c0] * W1[2B, c0, c1]
        alpha_new = alpha0.unsqueeze(2) * W1
        sl1_v = sl_valid[:, 1].repeat(2)
        # For sequences of length 1 (sl_valid[:, 1] == False), keep alpha0 on diagonal so sum is preserved
        eye_pad = torch.diag_embed(alpha0)
        alpha = torch.where(sl1_v.view(2 * B, 1, 1), alpha_new, eye_pad)
        s1_shift = torch.where(sl1_v, s1_max.view(B).repeat(2), torch.zeros(2 * B, device=device))
        sc_a = alpha.amax(dim=(-2, -1)).detach().clamp_min(1e-30)
        alpha = alpha / sc_a.view(2 * B, 1, 1)
        log_z = log_z + s1_shift + sc_a.log()

        # Steps s = 2..M-1: exact 2nd-order contraction (2B, 10, 10) x (2B, 10, 10, 10) -> (2B, 10, 10)
        for s in range(2, M):
            base_s = trans1[:, s - 1].unsqueeze(1) + emit_masked[:, s].view(B, 1, 1, 10)  # (B, 1, 10, 10)
            if trans2 is not None:
                sc_s = base_s + trans2[:, s].float()  # (B, 10, 10, 10)
            else:
                sc_s = base_s.expand(B, 10, 10, 10)
            vp_s = state_valid[:, s - 2].view(B, 10, 1, 1) & state_valid[:, s - 1].view(B, 1, 10, 1) & state_valid[:, s].view(B, 1, 1, 10)
            sc_s = sc_s.masked_fill(~vp_s, -1e4)
            sm = sc_s.detach().amax(dim=(-3, -2, -1), keepdim=True)
            ws = (sc_s - sm).exp() * vp_s.float()
            ws_obs = ws * obs_prob[:, s].view(B, 1, 1, 10)
            Ws = torch.cat([ws, ws_obs], dim=0)  # (2B, 10, 10, 10)

            nxt = torch.einsum("bij,bijk->bjk", alpha, Ws)
            sl_vs = sl_valid[:, s].repeat(2)
            alpha = torch.where(sl_vs.view(2 * B, 1, 1), nxt, alpha)
            sm_shift = torch.where(sl_vs, sm.view(B).repeat(2), torch.zeros(2 * B, device=device))
            sc_n = alpha.amax(dim=(-2, -1)).detach().clamp_min(1e-30)
            alpha = alpha / sc_n.view(2 * B, 1, 1)
            log_z = log_z + sm_shift + sc_n.log()

        log_z_both = log_z + alpha.sum(dim=(-2, -1)).clamp_min(1e-30).log()

    total_z, obs_z = log_z_both.chunk(2)
    per_ex_loss = (total_z - obs_z).clamp_min(0.0)
    per_ex_cnt = (sl_has_label * eff_obs.long()).sum(dim=1).float()
    if sample_weights is not None:
        w = sample_weights.float().view(B) * (per_ex_cnt > 0).float()
        return (per_ex_loss * w).sum() / (per_ex_cnt * w).sum().clamp_min(1.0)
    denom = per_ex_cnt.sum().clamp_min(1.0)
    return per_ex_loss[per_ex_cnt > 0].sum() / denom


def decode_slice_lattice_2nd_np(
    unary_logits: np.ndarray,
    slice_starts: np.ndarray,
    slice_ends: np.ndarray,
    intra_u: np.ndarray,
    intra_v: np.ndarray,
    intra_scores: np.ndarray,
    voice_u: np.ndarray,
    voice_v: np.ndarray,
    voice_scores: np.ndarray,
    held_u: np.ndarray | None = None,
    held_v: np.ndarray | None = None,
    held_scores: np.ndarray | None = None,
    trans2: np.ndarray | None = None,
    anchors: np.ndarray | None = None,
    obs_noise: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Exact FP64 2nd-order 10-state slice-lattice forward-backward + Viterbi + Bethe pair MI.

    Returns:
      - `note_marg_log_probs`: (N, 5) float32
      - `vit_path`:            (N,) int64 in 1..5 (guaranteed 0% chord violations for k <= 5)
      - `bethe_edge_mi`:       dict[(u_ord, v_ord) -> (25,) float32] exact adjacent-slice note Bethe MI
    """
    n = len(unary_logits)
    m = len(slice_starts)
    if n == 0 or m == 0:
        return np.zeros((0, 5), dtype=np.float32), np.zeros(0, dtype=np.int64), {}

    u = unary_logits.astype(np.float64).copy()
    if anchors is not None:
        pen = float(np.log(max(1e-12, obs_noise)))
        for t, a in enumerate(anchors):
            if 1 <= a <= 5:
                mask = np.arange(5) != (int(a) - 1)
                u[t, mask] += pen

    note_sl = np.zeros(n, dtype=np.int64)
    note_rk = np.zeros(n, dtype=np.int64)
    for s in range(m):
        st, en = int(slice_starts[s]), int(slice_ends[s])
        note_sl[st:en] = s
        note_rk[st:en] = np.arange(en - st)

    intra_by_sl: list[list[tuple[int, int, np.ndarray]]] = [[] for _ in range(m)]
    for i in range(len(intra_u)):
        a, b = int(intra_u[i]), int(intra_v[i])
        s = int(note_sl[a])
        intra_by_sl[s].append((int(note_rk[a]), int(note_rk[b]), intra_scores[i].astype(np.float64).reshape(5, 5)))

    adj_by_sl: list[list[tuple[int, int, np.ndarray]]] = [[] for _ in range(max(0, m - 1))]
    for eu_arr, ev_arr, sc_arr in (
        (voice_u, voice_v, voice_scores),
        (held_u, held_v, held_scores),
    ):
        if eu_arr is None or len(eu_arr) == 0:
            continue
        for i in range(len(eu_arr)):
            a, b = int(eu_arr[i]), int(ev_arr[i])
            sa, sb = int(note_sl[a]), int(note_sl[b])
            if sb == sa + 1:
                adj_by_sl[sa].append((int(note_rk[a]), int(note_rk[b]), sc_arr[i].astype(np.float64).reshape(5, 5)))

    emit_list: list[np.ndarray] = []
    tups_list: list[list[tuple[int, ...]]] = []
    for s in range(m):
        st, en = int(slice_starts[s]), int(slice_ends[s])
        k = en - st
        if k <= MAX_CHORD_K:
            tups = SLICE_TUPLES[k]
            tups_list.append(tups)
            e = np.zeros(len(tups), dtype=np.float64)
            for c, tup in enumerate(tups):
                val = 0.0
                for rk, f in enumerate(tup):
                    val += u[st + rk, f]
                for ra, rb, mat in intra_by_sl[s]:
                    val += mat[tup[ra], tup[rb]]
                e[c] = val
            emit_list.append(e)
        else:
            tups_list.append([tuple(int(u[st + rk].argmax()) for rk in range(k))])
            emit_list.append(np.zeros(1, dtype=np.float64))

    trans1_list: list[np.ndarray] = []
    for s in range(m - 1):
        t0, t1 = tups_list[s], tups_list[s + 1]
        mat_tr = np.zeros((len(t0), len(t1)), dtype=np.float64)
        for ra, rb, mat in adj_by_sl[s]:
            for c0, tup0 in enumerate(t0):
                fa = tup0[ra]
                for c1, tup1 in enumerate(t1):
                    mat_tr[c0, c1] += mat[fa, tup1[rb]]
        trans1_list.append(mat_tr)

    def _lse(arr: np.ndarray, axis: int | tuple[int, ...]) -> np.ndarray:
        mx = np.max(arr, axis=axis, keepdims=True)
        res = mx + np.log(np.sum(np.exp(arr - mx), axis=axis, keepdims=True))
        if isinstance(axis, tuple):
            for ax in sorted(axis, reverse=True):
                res = np.squeeze(res, axis=ax)
        else:
            res = np.squeeze(res, axis=axis)
        return res

    if m == 1:
        lp = emit_list[0] - float(_lse(emit_list[0], 0))
        p_sl = np.exp(lp)
        note_probs = np.zeros((n, 5), dtype=np.float64)
        st, en = int(slice_starts[0]), int(slice_ends[0])
        if en - st <= MAX_CHORD_K:
            for c, tup in enumerate(tups_list[0]):
                for rk, f in enumerate(tup):
                    note_probs[st + rk, f] += p_sl[c]
            vit = np.array([f + 1 for f in tups_list[0][int(np.argmax(emit_list[0]))]], dtype=np.int64)
        else:
            for rk in range(en - st):
                lu = u[st + rk] - np.max(u[st + rk])
                pu = np.exp(lu)
                note_probs[st + rk] = pu / np.sum(pu)
            vit = note_probs.argmax(1) + 1
        note_probs = np.maximum(1e-12, note_probs)
        note_probs /= note_probs.sum(axis=1, keepdims=True)
        return np.log(note_probs).astype(np.float32), vit, {}

    # 2nd-order forward-backward over pair states (c_{s-1}, c_s) for s = 1..m-1
    alpha: list[np.ndarray] = [None] * m  # type: ignore[list-item]
    a1 = emit_list[0][:, None] + trans1_list[0] + emit_list[1][None, :]
    a1 -= float(np.max(a1))
    alpha[1] = a1

    tr_full: list[np.ndarray | None] = [None] * m
    for s in range(2, m):
        n0, n1, n2 = len(tups_list[s - 2]), len(tups_list[s - 1]), len(tups_list[s])
        sc = trans1_list[s - 1][None, :, :] + emit_list[s][None, None, :]
        if trans2 is not None:
            sc = sc + trans2[s, :n0, :n1, :n2].astype(np.float64)
        else:
            sc = np.broadcast_to(sc, (n0, n1, n2)).copy()
        tr_full[s] = sc
        cand = alpha[s - 1][:, :, None] + sc
        a_s = _lse(cand, axis=0)
        a_s -= float(np.max(a_s))
        alpha[s] = a_s

    beta: list[np.ndarray] = [None] * m  # type: ignore[list-item]
    beta[m - 1] = np.zeros_like(alpha[m - 1])
    for s in range(m - 2, 0, -1):
        sc_nxt = tr_full[s + 1]
        assert sc_nxt is not None
        cand = sc_nxt + beta[s + 1][None, :, :]
        b_s = _lse(cand, axis=2)
        b_s -= float(np.max(b_s))
        beta[s] = b_s

    # Slice unary & adjacent-slice pair marginals
    pair_post: list[np.ndarray] = []
    sl_post: list[np.ndarray] = [None] * m  # type: ignore[list-item]
    for s in range(1, m):
        lj = alpha[s] + beta[s]
        lj -= float(_lse(lj, axis=(0, 1)))
        pj = np.exp(lj)
        pj /= max(1e-30, float(pj.sum()))
        pair_post.append(pj)
        if s == 1:
            sl_post[0] = pj.sum(axis=1)
        sl_post[s] = pj.sum(axis=0)

    note_probs = np.zeros((n, 5), dtype=np.float64)
    for s in range(m):
        st, en = int(slice_starts[s]), int(slice_ends[s])
        p_sl = sl_post[s]
        tups = tups_list[s]
        if en - st <= MAX_CHORD_K:
            for c, tup in enumerate(tups):
                pc = float(p_sl[c])
                for rk, f in enumerate(tup):
                    note_probs[st + rk, f] += pc
        else:
            for rk in range(en - st):
                lu = u[st + rk] - np.max(u[st + rk])
                pu = np.exp(lu)
                note_probs[st + rk] = pu / np.sum(pu)
    note_probs = np.maximum(1e-12, note_probs)
    note_probs /= note_probs.sum(axis=1, keepdims=True)
    note_lp = np.log(note_probs)

    # Exact Bethe mutual information for adjacent-slice note pairs from slice pair posterior
    bethe_edge_mi: dict[tuple[int, int], np.ndarray] = {}
    for s in range(m - 1):
        st0, en0 = int(slice_starts[s]), int(slice_ends[s])
        st1, en1 = int(slice_starts[s + 1]), int(slice_ends[s + 1])
        if (en0 - st0) > MAX_CHORD_K or (en1 - st1) > MAX_CHORD_K:
            continue
        pj = pair_post[s]  # (n0, n1)
        t0, t1 = tups_list[s], tups_list[s + 1]
        for ra in range(en0 - st0):
            u_idx = st0 + ra
            for rb in range(en1 - st1):
                v_idx = st1 + rb
                q2 = np.zeros((5, 5), dtype=np.float64)
                for c0, tup0 in enumerate(t0):
                    fa = tup0[ra]
                    for c1, tup1 in enumerate(t1):
                        q2[fa, tup1[rb]] += pj[c0, c1]
                q2 = np.maximum(1e-12, q2)
                q2 /= q2.sum()
                mi = np.log(q2) - note_lp[u_idx, :, None] - note_lp[v_idx, None, :]
                negl = (note_lp[u_idx, :, None] < -20.0) | (note_lp[v_idx, None, :] < -20.0)
                mi = np.clip(np.where(negl, np.minimum(mi, 0.0), mi), -6.0, 6.0)
                bethe_edge_mi[(u_idx, v_idx)] = mi.reshape(25).astype(np.float32)

    # Exact 2nd-order Viterbi
    dp = emit_list[0][:, None] + trans1_list[0] + emit_list[1][None, :]
    bps: list[np.ndarray | None] = [None] * m
    for s in range(2, m):
        sc = tr_full[s]
        assert sc is not None
        cand = dp[:, :, None] + sc
        bp = cand.argmax(axis=0)
        bps[s] = bp
        n1, n2 = bp.shape
        dp = cand[bp, np.arange(n1)[:, None], np.arange(n2)[None, :]]

    c_prev, c_curr = np.unravel_index(int(dp.argmax()), dp.shape)
    chosen = [0] * m
    chosen[m - 1] = int(c_curr)
    chosen[m - 2] = int(c_prev)
    for s in range(m - 1, 1, -1):
        bp = bps[s]
        assert bp is not None
        c_p2 = int(bp[c_prev, c_curr])
        chosen[s - 2] = c_p2
        c_curr = int(c_prev)
        c_prev = c_p2

    vit_path = np.zeros(n, dtype=np.int64)
    for s in range(m):
        st, en = int(slice_starts[s]), int(slice_ends[s])
        tup = tups_list[s][chosen[s]]
        for rk, f in enumerate(tup):
            vit_path[st + rk] = f + 1

    return note_lp.astype(np.float32), vit_path, bethe_edge_mi
