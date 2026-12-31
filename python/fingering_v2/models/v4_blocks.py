"""Next-generation V4 Polyphonic Score-Graph, Motif-Attention, Style-FiLM & Physics-Pair building blocks."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .heads import DropPath, LockedDropout, REL_PAIR_DIM
from physics_prior import EDGE_PHYS_DIM


class StyleHandFiLM(nn.Module):
    """Zero-initialized residual FiLM conditioned on (style_id, hand_role_id).

    Allows heterogeneous training corpora (engraved pedagogical, engraved general,
    Chopin Urtext, ThumbSet, SKY-Piano, PIG concert, PianoVAM, Lumikey) to train
    one shared musical+biomechanical backbone while absorbing domain-specific
    annotator conventions cleanly without polluting the target score style.
    """

    def __init__(self, d_model: int, num_styles: int = 11, num_hand_roles: int = 4):
        super().__init__()
        self.style_emb = nn.Embedding(num_styles, 32)
        self.role_emb = nn.Embedding(num_hand_roles, 16)
        self.proj = nn.Sequential(
            nn.Linear(48, 64),
            nn.SiLU(),
            nn.Linear(64, d_model * 2),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(
        self,
        h: torch.Tensor,
        style_ids: torch.Tensor | None = None,
        hand_role_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if style_ids is None and hand_role_ids is None:
            return h
        B = h.shape[0]
        device = h.device
        sid = style_ids if style_ids is not None else torch.zeros(B, dtype=torch.long, device=device)
        rid = hand_role_ids if hand_role_ids is not None else torch.zeros(B, dtype=torch.long, device=device)
        cond = torch.cat([self.style_emb(sid), self.role_emb(rid)], dim=-1)  # (B, 48)
        if self.training:
            cond = F.dropout(cond, p=0.25, training=True)
        gb = self.proj(cond).to(h.dtype)
        gamma, beta = gb.chunk(2, dim=-1)
        return h * (1.0 + 0.35 * torch.tanh(gamma[:, None, :])) + 0.5 * torch.tanh(beta[:, None, :])


class HandAnatomyFiLM(nn.Module):
    """Zero-centered bias-free residual FiLM conditioned on continuous anatomy `[span_scale, flex34, flex45]`.

    Because the 6-dim polynomial delta vanishes identically at `[1.0, 1.0, 1.0]`, both Linear layers are
    bias-free, and `SiLU(0) == 0`, this module is a strict mathematical identity (`gamma == 0, beta == 0`)
    for standard adult M-hand profiles even after counterfactual training — guaranteeing Gate-1 zero drift.
    """

    def __init__(self, d_model: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden, bias=False),
            nn.SiLU(),
            nn.Linear(hidden, d_model * 2, bias=False),
        )
        nn.init.zeros_(self.net[-1].weight)

    @staticmethod
    def encode_anatomy(anatomy_vec: torch.Tensor) -> torch.Tensor:
        av = anatomy_vec.float()
        if av.ndim == 1:
            av = av.unsqueeze(0)
        d_scale = (av[:, 0] - 1.0).clamp(-0.35, 0.35)
        s34 = (1.0 - av[:, 1]).clamp(0.0, 1.0)
        s45 = (1.0 - av[:, 2]).clamp(0.0, 1.0)
        return torch.stack([d_scale, s34, s45, s34 * s45, s34 * s34, s45 * s45], dim=-1)

    def forward(
        self,
        h: torch.Tensor,
        anatomy_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if anatomy_vec is None:
            return h
        feat = self.encode_anatomy(anatomy_vec).to(h.dtype)  # (B, 6)
        gb = self.net(feat)
        gamma, beta = gb.chunk(2, dim=-1)
        return h * (1.0 + 0.50 * torch.tanh(gamma[:, None, :])) + 0.65 * torch.tanh(beta[:, None, :])


class IntraChordEdgeAttention(nn.Module):
    """Exact O(11*T*D) edge-conditioned multi-head attention over simultaneous chord notes.

    Because same-onset notes are contiguous in (onset, pitch) order and single-hand chords
    have at most 6 notes, every chord partner lies within offset delta in [-5..+5].
    Single-note slices are strictly masked to zero (exact identity on monophonic passages).
    """

    def __init__(self, d_model: int, n_heads: int = 4, radius: int = 5, dropout: float = 0.20):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.radius = int(radius)
        self.k_win = 2 * self.radius + 1

        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        # Edge features: [dp/14, |dp|/14, blk_u, blk_v, delta_rank/4, is_self] -> n_heads bias + head_dim value bias
        self.edge_bias = nn.Sequential(
            nn.Linear(6, n_heads * 2),
            nn.SiLU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        h: torch.Tensor,
        pos: torch.Tensor,
        black: torch.Tensor,
        slice_ids: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, T, D = h.shape
        r = self.radius
        hn = self.norm(h)
        qkv = self.qkv(hn).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # (B, T, H, Dh)

        # Unfold local window [-r..+r] -> (B, T, K, ...)
        k_pad = F.pad(k, (0, 0, 0, 0, r, r))
        v_pad = F.pad(v, (0, 0, 0, 0, r, r))
        sid_pad = F.pad(slice_ids, (r, r), value=-999999)
        val_pad = F.pad(valid_mask, (r, r), value=False)
        pos_pad = F.pad(pos, (r, r), value=0.0)
        blk_pad = F.pad(black, (r, r), value=0.0)

        # Gather window slices via unfold along time dim (dim=1)
        k_win = k_pad.unfold(1, self.k_win, 1).permute(0, 1, 4, 2, 3)  # (B, T, K, H, Dh)
        v_win = v_pad.unfold(1, self.k_win, 1).permute(0, 1, 4, 2, 3)  # (B, T, K, H, Dh)
        sid_win = sid_pad.unfold(1, self.k_win, 1)                     # (B, T, K)
        val_win = val_pad.unfold(1, self.k_win, 1)                     # (B, T, K)
        pos_win = pos_pad.unfold(1, self.k_win, 1)                     # (B, T, K)
        blk_win = blk_pad.unfold(1, self.k_win, 1)                     # (B, T, K)

        same_sl = (sid_win == slice_ids.unsqueeze(-1)) & val_win & valid_mask.unsqueeze(-1)  # (B, T, K)
        is_chord = (same_sl.sum(dim=-1, keepdim=True) > 1).to(h.dtype)  # (B, T, 1)

        dp = (pos_win - pos.unsqueeze(-1)) / 14.0
        deltas = torch.arange(-r, r + 1, device=h.device, dtype=h.dtype).view(1, 1, self.k_win)
        is_self = (deltas == 0.0).to(h.dtype).expand(B, T, self.k_win)
        ef = torch.stack(
            [
                dp.to(h.dtype),
                dp.abs().to(h.dtype),
                black.unsqueeze(-1).expand_as(blk_win).to(h.dtype),
                blk_win.to(h.dtype),
                (deltas / 4.0).expand(B, T, self.k_win),
                is_self,
            ],
            dim=-1,
        )  # (B, T, K, 6)
        bias = self.edge_bias(ef)  # (B, T, K, H)

        scores = (q.unsqueeze(2) * k_win).sum(dim=-1) / math.sqrt(self.head_dim) + bias  # (B, T, K, H)
        scores = scores.masked_fill(~same_sl.unsqueeze(-1), -1e4)
        attn = self.drop(F.softmax(scores.float(), dim=2).to(h.dtype))  # (B, T, K, H)
        out = (attn.unsqueeze(-1) * v_win).sum(dim=2).reshape(B, T, D)  # (B, T, D)
        return self.out(out) * is_chord


class SparseEdgeMPNN(nn.Module):
    """Bidirectional edge-conditioned gated message passing over sparse polyphonic edges (voice / held)."""

    def __init__(self, d_model: int, edge_dim: int = 8, dropout: float = 0.20):
        super().__init__()
        self.d_model = d_model
        mid = max(64, d_model // 2)
        self.norm = nn.LayerNorm(d_model)
        # Forward message (u -> v) and backward message (v -> u) share compressed hidden bottleneck
        self.src_proj = nn.Linear(d_model, mid, bias=False)
        self.dst_proj = nn.Linear(d_model, mid, bias=False)
        self.edge_proj = nn.Linear(edge_dim, mid)
        self.fwd_msg = nn.Sequential(nn.SiLU(), nn.Dropout(dropout), nn.Linear(mid, d_model))
        self.bwd_msg = nn.Sequential(nn.SiLU(), nn.Dropout(dropout), nn.Linear(mid, d_model))
        self.gate = nn.Linear(d_model * 2, d_model)
        nn.init.zeros_(self.fwd_msg[-1].weight)
        nn.init.zeros_(self.fwd_msg[-1].bias)
        nn.init.zeros_(self.bwd_msg[-1].weight)
        nn.init.zeros_(self.bwd_msg[-1].bias)

    def forward(
        self,
        h: torch.Tensor,
        eb: torch.Tensor | None,
        eu: torch.Tensor | None,
        ev: torch.Tensor | None,
        pos: torch.Tensor,
        black: torch.Tensor,
        t_sec: torch.Tensor,
        dur_sec: torch.Tensor,
    ) -> torch.Tensor:
        if eb is None or eu is None or ev is None or len(eb) == 0:
            return torch.zeros_like(h)
        B, T, D = h.shape
        hn = self.norm(h)
        pu, pv = pos[eb, eu], pos[eb, ev]
        dp = (pv - pu) / 14.0
        dt = (t_sec[eb, ev] - t_sec[eb, eu]).abs()
        ovl = (t_sec[eb, eu] + dur_sec[eb, eu] - t_sec[eb, ev]).clamp(-1.0, 2.0) / 2.0
        bu, bv = black[eb, eu], black[eb, ev]
        ef = torch.stack(
            [
                dp,
                dp.abs(),
                torch.sign(dp),
                torch.log1p(dt),
                ovl,
                bu,
                bv,
                (dp.abs() < 1e-4).float(),
            ],
            dim=-1,
        ).to(h.dtype)

        hu = hn[eb, eu]
        hv = hn[eb, ev]
        z_fwd = self.src_proj(hu) + self.dst_proj(hv) + self.edge_proj(ef)
        z_bwd = self.src_proj(hv) + self.dst_proj(hu) + self.edge_proj(ef)
        m_fwd = self.fwd_msg(z_fwd)  # added to v
        m_bwd = self.bwd_msg(z_bwd)  # added to u

        flat_sum = h.new_zeros((B * T, D), dtype=m_fwd.dtype)
        flat_cnt = h.new_zeros((B * T, 1), dtype=m_fwd.dtype)
        idx_v = eb * T + ev
        idx_u = eb * T + eu
        flat_sum.index_add_(0, idx_v, m_fwd)
        flat_sum.index_add_(0, idx_u, m_bwd.to(m_fwd.dtype))
        ones = m_fwd.new_ones((len(eb), 1))
        flat_cnt.index_add_(0, idx_v, ones)
        flat_cnt.index_add_(0, idx_u, ones)

        agg = (flat_sum / flat_cnt.clamp_min(1.0)).view(B, T, D).to(hn.dtype)
        has_e = (flat_cnt > 0.5).to(hn.dtype).view(B, T, 1)
        g = torch.sigmoid(self.gate(torch.cat([hn, agg], dim=-1)))
        return (g * agg * has_e).to(h.dtype)


class MultiScaleGatedConv(nn.Module):
    """Multi-scale GLU dilated depthwise conv (k=3, 7, 15) capturing scales/arpeggios/Alberti/repeats."""

    def __init__(self, d_model: int, dropout: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * 2)
        self.dw3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.dw7 = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model)
        self.dw15 = nn.Conv1d(d_model, d_model, kernel_size=7, padding=6, dilation=2, groups=d_model)
        self.gn = nn.GroupNorm(1, d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = LockedDropout(dropout)
        nn.init.zeros_(self.pw2.weight)
        nn.init.zeros_(self.pw2.bias)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        a, b = self.pw1(self.norm(x)).chunk(2, dim=-1)
        g = (a * torch.sigmoid(b)) * valid_mask.unsqueeze(-1).to(x.dtype)
        gt = g.transpose(1, 2)
        c = (self.dw3(gt) + self.dw7(gt) + self.dw15(gt)) / 3.0
        c = F.silu(self.gn(c)).transpose(1, 2)
        return self.drop(self.pw2(c))


class PolyphonicGraphBlock(nn.Module):
    """Unified 4-Relation Polyphonic Score-Graph block:
      1. Exact Intra-Chord Edge Attention (simultaneous chord notes)
      2. Bidirectional Voice-Leading MPNN (cross-slice soprano/alto/bass voice links)
      3. Bidirectional Held-Overlap MPNN (active sustained fingers <-> new attacks)
      4. Multi-Scale Gated Dilated Conv (local rhythmic/scale/Alberti geometry)
    """

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.25, drop_path: float = 0.08):
        super().__init__()
        self.chord_attn = IntraChordEdgeAttention(d_model, n_heads=n_heads, dropout=dropout * 0.8)
        self.voice_mpnn = SparseEdgeMPNN(d_model, dropout=dropout * 0.8)
        self.held_mpnn = SparseEdgeMPNN(d_model, dropout=dropout * 0.8)
        self.ms_conv = MultiScaleGatedConv(d_model, dropout=dropout)
        self.dp = DropPath(drop_path)

    def forward(
        self,
        h: torch.Tensor,
        pos: torch.Tensor,
        black: torch.Tensor,
        t_sec: torch.Tensor,
        dur_sec: torch.Tensor,
        slice_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        voice_edges: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] = (None, None, None),
        held_edges: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] = (None, None, None),
    ) -> torch.Tensor:
        h = h + self.dp(self.chord_attn(h, pos, black, slice_ids, valid_mask))
        vb, vu, vv = voice_edges
        if vb is not None and len(vb) > 0:
            h = h + self.dp(self.voice_mpnn(h, vb, vu, vv, pos, black, t_sec, dur_sec))
        hb, hu, hv = held_edges
        if hb is not None and len(hb) > 0:
            h = h + self.dp(self.held_mpnn(h, hb, hu, hv, pos, black, t_sec, dur_sec))
        h = h + self.dp(self.ms_conv(h, valid_mask))
        return h


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class MotifRoPEAttention(nn.Module):
    """Wide phrase & motif-recurrence multi-head RoPE attention with pitch/held/contour bias.

    Explicitly biases attention with:
      [dp/14, |dp|/14, sign(dt)*log1p(|dt|), same_slice, exact_same_pitch, is_held_overlap]
    so recurring motifs/transpositions (e.g. Hanon/Czerny/Bach sequences) and long held notes
    communicate directly across up to `local_window` notes.
    """

    def __init__(self, d_model: int, n_heads: int = 4, local_window: int = 64, dropout: float = 0.25):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.local_window = int(local_window)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.rel_bias = nn.Sequential(
            nn.Linear(6, n_heads * 2),
            nn.SiLU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        t_sec: torch.Tensor,
        dur_sec: torch.Tensor,
        slice_ids: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, T, D = x.shape
        hn = self.norm(x)
        qkv = self.qkv(hn).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        idx = torch.arange(T, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("t,d->td", idx, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(x.dtype)[None, None, :, :]
        sin = emb.sin().to(x.dtype)[None, None, :, :]
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin

        # Pairwise musical relations (B, T, T, 6)
        dp = (pos[:, None, :] - pos[:, :, None]) / 14.0
        dt = t_sec[:, None, :] - t_sec[:, :, None]
        dt_feat = torch.sign(dt) * torch.log1p(dt.abs())
        same_sl = (slice_ids[:, None, :] == slice_ids[:, :, None]).to(x.dtype)
        same_pitch = (dp.abs() < 1e-4).to(x.dtype)
        # Held overlap: key j is held while query i is attacked (or vice versa)
        end_t = t_sec + dur_sec
        j_holds_i = (t_sec[:, None, :] < t_sec[:, :, None] - 1e-4) & (end_t[:, None, :] > t_sec[:, :, None] + 0.015)
        i_holds_j = (t_sec[:, :, None] < t_sec[:, None, :] - 1e-4) & (end_t[:, :, None] > t_sec[:, None, :] + 0.015)
        held_ovl = (j_holds_i | i_holds_j).to(x.dtype)

        rel = torch.stack([dp.to(x.dtype), dp.abs().to(x.dtype), dt_feat.to(x.dtype), same_sl, same_pitch, held_ovl], dim=-1)
        bias = self.rel_bias(rel).permute(0, 3, 1, 2)  # (B, H, T, T)

        if self.local_window > 0:
            pos_i = torch.arange(T, device=x.device)
            local = (pos_i[None, :] - pos_i[:, None]).abs() <= self.local_window
            allow = (local.unsqueeze(0) | (same_sl > 0.5) | j_holds_i | i_holds_j) & valid_mask[:, None, :]
        else:
            allow = valid_mask[:, None, :].expand(B, T, T)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) + bias
        scores = scores.masked_fill(~allow.unsqueeze(1), -1e4)
        probs = self.drop(F.softmax(scores.float(), dim=-1).to(x.dtype))
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, T, D)
        return self.out(out)


class PhysicsPairHead(nn.Module):
    """Non-detached physics-informed 25-dim pairwise potential head (for voice, intra-chord, and held edges).

    Combines neural representations `(h_u, h_v, h_u * h_v, rel_18)` WITH exact per-pair
    3D MuJoCo + 2D Biomechanics `(25, 18)` features so every entry of the 5x5 matrix
    receives direct physical feasibility & effort signals.
    """

    def __init__(self, d_model: int, dropout: float = 0.25, detach_grad: bool = False):
        super().__init__()
        self.detach_grad = bool(detach_grad)
        pair_in = d_model * 3 + REL_PAIR_DIM
        self.neural_net = nn.Sequential(
            nn.LayerNorm(pair_in),
            nn.Dropout(min(0.25, dropout)),
            nn.Linear(pair_in, d_model // 2),
            nn.SiLU(),
            nn.Dropout(min(0.20, dropout * 0.7)),
            nn.Linear(d_model // 2, 25),
        )
        # Context-modulated physics potential over (E, 25, 18) -> (E, 25)
        self.phys_gate = nn.Linear(d_model * 2 + REL_PAIR_DIM, EDGE_PHYS_DIM)
        self.phys_mlp = nn.Sequential(
            nn.Linear(EDGE_PHYS_DIM, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        self.phys_lin = nn.Linear(EDGE_PHYS_DIM, 1, bias=False)
        nn.init.zeros_(self.phys_gate.weight)
        nn.init.zeros_(self.phys_gate.bias)
        nn.init.zeros_(self.phys_mlp[-1].weight)
        nn.init.zeros_(self.phys_mlp[-1].bias)
        nn.init.zeros_(self.phys_lin.weight)

    def forward(
        self,
        h_u: torch.Tensor,
        h_v: torch.Tensor,
        rel: torch.Tensor,
        phi_phys: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.detach_grad:
            h_u = h_u.detach()
            h_v = h_v.detach()
        rel_c = rel.to(h_u.dtype)
        feat = torch.cat([h_u, h_v, h_u * h_v, rel_c], dim=-1)
        logits = self.neural_net(feat)
        if phi_phys is not None:
            g = 1.0 + 0.8 * torch.tanh(self.phys_gate(torch.cat([h_u, h_v, rel_c], dim=-1)))
            mod = phi_phys.to(h_u.dtype) * g.unsqueeze(1)
            p_pot = (self.phys_mlp(mod) + self.phys_lin(mod)).squeeze(-1)
            logits = logits + p_pot
        return logits


def _parallel_sticky_scan(
    gate: torch.Tensor,
    cand: torch.Tensor,
) -> torch.Tensor:
    """Exact O(log M) parallel associative scan for sticky linear recurrence:
        z_0 = cand_0
        z_s = (1 - gate_s) * z_{s-1} + gate_s * cand_s   for s >= 1
    gate: (B, M, 1) or (B, M, D) in [0, 1]; cand: (B, M, D).
    100% vectorized (zero Python sequence-length loops), FP32 accurate.
    """
    B, M, D = cand.shape
    a = (1.0 - gate.float()).expand(B, M, D).clone()
    b = (gate.float() * cand.float()).clone()
    a[:, 0] = 0.0
    b[:, 0] = cand[:, 0].float()
    step = 1
    while step < M:
        a_prev = a[:, :-step]
        b_prev = b[:, :-step]
        a_curr = a[:, step:]
        b_curr = b[:, step:]
        new_a = a_curr * a_prev
        new_b = a_curr * b_prev + b_curr
        a = torch.cat([a[:, :step], new_a], dim=1)
        b = torch.cat([b[:, :step], new_b], dim=1)
        step <<= 1
    return b.to(cand.dtype)


class HandFrameShiftGate(nn.Module):
    """Bidirectional Sticky Latent Hand-Frame Shift-Gate (Wave 2 W2.2).

    Locks a latent 5-finger hand-frame vector z_s across consecutive same-position slices
    via sticky gating `z_s = (1 - g_s) * z_{s-1} + g_s * z_tilde_s`, releasing cleanly on
    genuine position shifts (`|Delta w_x| > 0.75 wk`, auxiliary supervised by 3D wrist jumps).
    Zero-initialized residual projection guarantees smooth startup from the base backbone.
    """

    def __init__(self, d_slice: int, dropout: float = 0.20):
        super().__init__()
        self.d_slice = int(d_slice)
        self.d_state = max(64, d_slice // 2)
        self.norm = nn.LayerNorm(d_slice)
        self.cand_proj = nn.Sequential(
            nn.Linear(d_slice, self.d_state),
            nn.SiLU(),
            nn.Dropout(min(0.20, dropout * 0.7)),
            nn.Linear(self.d_state, self.d_state),
        )
        # Transition features between adjacent slices: [S_prev, S_curr, dp/14, |dp|/14, log1p(dt), is_break]
        self.fwd_gate = nn.Sequential(
            nn.Linear(d_slice * 2 + 4, 64),
            nn.SiLU(),
            nn.Linear(64, self.d_state + 1),  # [channel gates (d_state), scalar shift logit (1)]
        )
        self.bwd_gate = nn.Sequential(
            nn.Linear(d_slice * 2 + 4, 64),
            nn.SiLU(),
            nn.Linear(64, self.d_state),
        )
        # Initialize gate bias slightly negative (-1.2 -> g ~ 0.23, matching ~75% in-position prior)
        nn.init.constant_(self.fwd_gate[-1].bias, -1.2)
        nn.init.constant_(self.bwd_gate[-1].bias, -1.2)

        self.out_proj = nn.Sequential(
            nn.LayerNorm(self.d_state * 2),
            nn.Dropout(min(0.20, dropout * 0.7)),
            nn.Linear(self.d_state * 2, d_slice),
        )
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)

    def forward(
        self,
        S: torch.Tensor,
        sl_pos: torch.Tensor,
        sl_t: torch.Tensor,
        sl_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(delta_S [B, M, D], shift_logits [B, max(0, M-1)])`."""
        B, M, D = S.shape
        if M <= 1:
            return torch.zeros_like(S), S.new_zeros((B, 0), dtype=torch.float32)

        Sn = self.norm(S)
        z_tilde = self.cand_proj(Sn)  # (B, M, Dz)

        dp = (sl_pos[:, 1:] - sl_pos[:, :-1]).float() / 14.0
        dt = (sl_t[:, 1:] - sl_t[:, :-1]).float().clamp_min(0.0)
        geo = torch.stack(
            [dp, dp.abs(), torch.log1p(dt), (dt >= 0.5).float()],
            dim=-1,
        ).to(S.dtype)  # (B, M-1, 4)

        pair_f = torch.cat([Sn[:, :-1], Sn[:, 1:], geo], dim=-1)
        fg_all = self.fwd_gate(pair_f)  # (B, M-1, Dz + 1)
        shift_logits = fg_all[..., -1].float()  # (B, M-1)
        # Couple scalar shift probability with per-channel sticky gate
        g_f_step = torch.sigmoid(fg_all[..., :-1] + 0.5 * fg_all[..., -1:])  # (B, M-1, Dz)
        g_f = torch.cat([S.new_ones((B, 1, self.d_state)), g_f_step], dim=1)

        pair_b = torch.cat([Sn[:, 1:], Sn[:, :-1], geo], dim=-1)
        g_b_step = torch.sigmoid(self.bwd_gate(pair_b))  # (B, M-1, Dz)

        z_fwd = _parallel_sticky_scan(g_f, z_tilde)

        # Reverse along valid sequence length cleanly via flip + valid masking
        z_rev = z_tilde.flip(dims=[1])
        gb_rev = torch.cat([S.new_ones((B, 1, self.d_state)), g_b_step.flip(dims=[1])], dim=1)
        # Force reset on padded steps when flipped so padding never leaks into real tail
        val_rev = sl_valid.flip(dims=[1]).unsqueeze(-1)
        gb_rev = torch.where(val_rev, gb_rev, torch.ones_like(gb_rev))
        z_rev_masked = torch.where(val_rev, z_rev, torch.zeros_like(z_rev))
        z_bwd = _parallel_sticky_scan(gb_rev, z_rev_masked).flip(dims=[1])

        fused = self.out_proj(torch.cat([z_fwd, z_bwd], dim=-1)) * sl_valid.unsqueeze(-1).to(S.dtype)
        return fused, shift_logits


class MultiModalTrajectoryHead(nn.Module):
    """K-Mode Multi-Hypothesis CRF Trajectory Head + Global Phrase Router (Wave 2 W2.3).

    Produces K parallel complete 125-dim CRF residual trajectories plus global mode weights `pi (B, K)`.
    Trained with annealed Winner-Takes-All loss + batch mode-balance entropy regularization;
    at inference selects the single globally optimal coherent mode `k* = argmax_k pi_k`.
    """

    def __init__(self, repr_dim: int, num_modes: int = 3, crf_dim: int = 125, dropout: float = 0.25):
        super().__init__()
        self.num_modes = int(num_modes)
        self.crf_dim = int(crf_dim)
        self.norm = nn.LayerNorm(repr_dim)
        self.drop = nn.Dropout(min(0.25, dropout * 0.7))
        # Mode-specific bottleneck residual heads -> (B, T, K * crf_dim)
        mid = max(64, repr_dim // 2)
        self.mode_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(repr_dim, mid),
                    nn.SiLU(),
                    nn.Dropout(min(0.20, dropout * 0.5)),
                    nn.Linear(mid, crf_dim),
                )
                for _ in range(self.num_modes)
            ]
        )
        # Small distinct random init on output projections so modes break symmetry cleanly without hurting epoch 1
        for k_i, mlp in enumerate(self.mode_mlps):
            nn.init.normal_(mlp[-1].weight, mean=0.0, std=0.015)
            nn.init.zeros_(mlp[-1].bias)
        self.attn_pool = nn.Linear(repr_dim, 1)
        self.router = nn.Sequential(
            nn.LayerNorm(repr_dim),
            nn.Linear(repr_dim, 64),
            nn.SiLU(),
            nn.Linear(64, self.num_modes),
        )

    def forward(
        self,
        h: torch.Tensor,
        base_crf_logits: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(mode_crf_logits [B, K, T, crf_dim], router_logits [B, K])`."""
        hn = self.drop(self.norm(h))
        deltas = torch.stack([mlp(hn) for mlp in self.mode_mlps], dim=1)  # (B, K, T, C)
        mode_logits = base_crf_logits.unsqueeze(1) + deltas

        # Masked attention pooling over sequence for global mode routing
        sc = self.attn_pool(hn).squeeze(-1).masked_fill(~valid_mask, -1e4)
        w = F.softmax(sc.float(), dim=-1).to(h.dtype)
        h_pool = (hn * w.unsqueeze(-1)).sum(dim=1)  # (B, D)
        router_logits = self.router(h_pool).float()  # (B, K)
        return mode_logits, router_logits
