"""V4 Next-Generation Piano Fingering Architectures with 3D MuJoCo/2D Physics Injection.

Architectures:
  1. `PhysicsSliceBiLSTM` (`phys_slice_bilstm`):
       Controlled ablation bridge adding PhysicsPotentialLayer + WristTrajectoryHead +
       StyleHandFiLM onto SliceContextBiLSTM.
  2. `PolyGraphBiLSTM` (`polygraph_bilstm`):
       Heterogeneous Polyphonic Score-Graph (Intra-Chord Edge Attention + Voice-Leading MPNN +
       Held-Overlap MPNN + Multi-Scale Gated Conv) interleaved with deep Residual BiLSTM +
       Motif-RoPE Phrase Attention + Physics-Injected 2nd-order CRF + Exact 10-State Chord-Lattice Head.
  3. `HierarchicalSliceNoteNet` (`hier_slice_note`):
       Two-Level Dual-Stream Slice <-> Note Hierarchical Architecture:
       Bottom-Up Note->Slice Attention Pooling -> Slice-Level Hand-Trajectory BiLSTM + RoPE Attention ->
       Top-Down Slice->Note FiLM Fusion interleaved with Note-Level BiLSTM + Polyphonic Graph (2 cycles).
  4. `HybridConformerGraph` (`hybrid_conformer`):
       Alternating BiLSTM + Motif-RoPE Conformer + Polyphonic Graph blocks combining sharp
       recurrent phase tracking with global/local pitch-relative attention & polyphonic graph coupling.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .bilstm_chord_crf import BiLSTMBlock, SliceContextGate
from .conformer_crf import ConformerBlock, compute_rel_attn_input
from .heads import DropPath, LockedDropout, UnifiedCRFHeads
from .slice_argi import OtherHandSliceEncoder, SliceARGIBlock
from .v4_blocks import (
    HandAnatomyFiLM,
    HandFrameShiftGate,
    MotifRoPEAttention,
    MultiModalTrajectoryHead,
    PhysicsPairHead,
    PolyphonicGraphBlock,
    StyleHandFiLM,
    _rotate_half,
)
from chord_lattice_2nd import SliceLattice2ndOrderHead, compute_slice_state_wrist_centers
from physics_prior import (
    BiomechanicalPhysicsEngine,
    CHORD_TRIGRAM_PHYS_DIM,
    CHORD_ULNAR_TRIGRAM_PHYS_DIM,
    PhysicsPotentialLayer,
    TRIGRAM_PHYS_DIM,
    TrigramPhysicsPotentialLayer,
    ULNAR_TRIGRAM_PHYS_DIM,
    WristTrajectoryHead,
)


def _compute_slice_geometry(
    pos: torch.Tensor,
    t_sec: torch.Tensor,
    slice_ids: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(sl_idx [B,T], sl_pos [B,M], sl_t [B,M], sl_valid [B,M], sl_cnt [B,M])` cleanly in fp32."""
    B, T = pos.shape
    device = pos.device
    is_new = torch.zeros((B, T), dtype=torch.bool, device=device)
    is_new[:, 0] = valid_mask[:, 0]
    if T > 1:
        is_new[:, 1:] = valid_mask[:, 1:] & (slice_ids[:, 1:] != slice_ids[:, :-1])
    sl_idx = (is_new.long().cumsum(dim=1) - 1).clamp_min(0)
    sl_counts = is_new.long().sum(dim=1).clamp_min(1)
    M = int(sl_counts.max().item())
    sl_valid = torch.arange(M, device=device).unsqueeze(0) < sl_counts.unsqueeze(1)
    sl_cnt = pos.new_zeros((B, M), dtype=torch.float32)
    sl_cnt.scatter_add_(1, sl_idx, valid_mask.float())
    sl_pos = pos.new_zeros((B, M), dtype=torch.float32)
    sl_pos.scatter_add_(1, sl_idx, pos.float() * valid_mask.float())
    sl_pos = sl_pos / sl_cnt.clamp_min(1.0)
    sl_t = pos.new_zeros((B, M), dtype=torch.float32)
    sl_t.scatter_add_(1, sl_idx, t_sec.float() * valid_mask.float())
    sl_t = sl_t / sl_cnt.clamp_min(1.0)
    return sl_idx, sl_pos, sl_t, sl_valid, sl_cnt


def _build_wrist_kinematic_context(
    w_pred: torch.Tensor,
    sl_pos: torch.Tensor,
    sl_t: torch.Tensor,
    sl_valid: torch.Tensor,
    sl_idx: torch.Tensor,
    pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Given slice wrist pred `(B, M, 2) = [delta_wx_wk, wy_n]`, return `(ctx_6d [B,T,6], wx_abs_note [B,T], wy_note [B,T])`."""
    B, M, _ = w_pred.shape
    w_f = w_pred.float()
    wx_abs = sl_pos.float() * 0.5 + w_f[..., 0]  # (B, M)
    wy = w_f[..., 1]                             # (B, M)

    dw_prev = wx_abs.new_zeros((B, M))
    dw_next = wx_abs.new_zeros((B, M))
    vel_prev = wx_abs.new_zeros((B, M))
    vel_next = wx_abs.new_zeros((B, M))
    if M > 1:
        pair_v = (sl_valid[:, 1:] & sl_valid[:, :-1]).float()
        dx = (wx_abs[:, 1:] - wx_abs[:, :-1]) * pair_v
        dt = (sl_t[:, 1:] - sl_t[:, :-1]).float().clamp_min(0.05)
        vel = dx / (dt + 0.10)
        dw_prev[:, 1:] = dx
        dw_next[:, :-1] = dx
        vel_prev[:, 1:] = vel
        vel_next[:, :-1] = vel

    wx_abs_note = wx_abs.gather(1, sl_idx)
    wy_note = wy.gather(1, sl_idx)
    note_rel_x = (wx_abs_note - pos.float() * 0.5).clamp(-6.0, 6.0) / 3.0
    ctx = torch.stack(
        [
            note_rel_x,
            wy_note.clamp(-3.0, 3.0),
            dw_prev.gather(1, sl_idx).clamp(-10.0, 10.0) / 5.0,
            dw_next.gather(1, sl_idx).clamp(-10.0, 10.0) / 5.0,
            vel_prev.gather(1, sl_idx).clamp(-45.0, 45.0) / 15.0,
            vel_next.gather(1, sl_idx).clamp(-45.0, 45.0) / 15.0,
        ],
        dim=-1,
    )
    return ctx, wx_abs_note, wy_note


def _run_packed_bilstm(
    lstm: nn.LSTM,
    x: torch.Tensor,
    valid_mask: torch.Tensor,
    lengths: torch.Tensor | None = None,
    all_valid: bool = False,
) -> torch.Tensor:
    h_in = x.float()
    lstm.flatten_parameters()
    if all_valid:
        out, _ = lstm(h_in)
    else:
        if lengths is None:
            lengths = valid_mask.sum(dim=1).clamp_min(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            h_in, lengths, batch_first=True, enforce_sorted=False
        )
        p_out, _ = lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(p_out, batch_first=True, total_length=x.shape[1])
    return out.to(x.dtype)


class V4FingeringBase(nn.Module):
    """Unified V4 output head combining:
      - Primary 125-dim 2nd-order (or 25-dim) CRF head
      - Optional Context-Modulated 3D MuJoCo + 2D Biomechanics PhysicsPotentialLayer
      - Optional StyleHandFiLM (multi-domain & hand-role disentanglement)
      - Dedicated non-detached PhysicsPairHeads for voice-leading, intra-chord, and held-overlap edges
      - Dedicated slice-lattice unary head (for exact 10-state chord-lattice CRF training & decoding)
      - Optional Auxiliary Continuous 3D Wrist Trajectory Head
    """

    def __init__(
        self,
        repr_dim: int,
        dropout: float = 0.35,
        crf_order: int = 2,
        use_physics: bool = True,
        use_style_film: bool = True,
        use_hand_role: bool = True,
        use_wrist_aux: bool = True,
        use_slice_lattice: bool = True,
        detach_pair_grad: bool = False,
        num_styles: int = 11,
        same_slice_barrier: float = 0.0,
        use_trigram_physics: bool = False,
        use_chord_trigram: bool = False,
        use_wrist_feedback: bool = False,
        use_slice_argi: bool = False,
        use_anatomy_film: bool = False,
        use_ulnar_trigram: bool = False,
        atlas_version: str = "v1",
        use_slice_lattice_2nd: bool = False,
        use_hand_frame_gate: bool = False,
        num_modes: int = 1,
    ):
        super().__init__()
        self.repr_dim = int(repr_dim)
        self.crf_order = int(crf_order)
        self.use_physics = bool(use_physics)
        self.use_style_film = bool(use_style_film)
        self.use_hand_role = bool(use_hand_role)
        self.use_wrist_aux = bool(use_wrist_aux)
        self.use_slice_lattice_2nd = bool(use_slice_lattice_2nd)
        self.use_slice_lattice = bool(use_slice_lattice) or self.use_slice_lattice_2nd
        self.same_slice_barrier = float(same_slice_barrier)
        self.use_trigram_physics = bool(use_trigram_physics) and (self.crf_order == 2) and self.use_physics
        self.use_chord_trigram = bool(use_chord_trigram) and self.use_trigram_physics
        self.use_wrist_feedback = bool(use_wrist_feedback) and self.use_physics
        self.use_slice_argi = bool(use_slice_argi)
        self.use_anatomy_film = bool(use_anatomy_film)
        self.use_ulnar_trigram = bool(use_ulnar_trigram) and self.use_trigram_physics
        self.atlas_version = str(atlas_version)
        self.use_hand_frame_gate = bool(use_hand_frame_gate)
        self.num_modes = max(1, int(num_modes))

        self.style_film = (
            StyleHandFiLM(self.repr_dim, num_styles=(num_styles if self.use_style_film else 1))
            if (self.use_style_film or self.use_hand_role)
            else None
        )
        self.anatomy_film = HandAnatomyFiLM(self.repr_dim) if self.use_anatomy_film else None
        self.heads = UnifiedCRFHeads(
            self.repr_dim,
            dropout=dropout,
            detach_pair_grad=detach_pair_grad,
            crf_order=self.crf_order,
            use_locked_dropout=False,
            use_head_norm=True,
        )
        # Dedicated physics-informed pairwise heads (non-detached so chord/held/voice losses sharpen backbone!)
        self.voice_pair_head = PhysicsPairHead(self.repr_dim, dropout=dropout, detach_grad=detach_pair_grad)
        self.intra_pair_head = PhysicsPairHead(self.repr_dim, dropout=dropout, detach_grad=detach_pair_grad)
        self.held_pair_head = PhysicsPairHead(self.repr_dim, dropout=dropout, detach_grad=detach_pair_grad)

        # Slice-lattice unary head (projects backbone + unary physics into 5-class unary for 10-state chord lattice)
        self.slice_unary_head = (
            nn.Sequential(
                nn.LayerNorm(self.repr_dim),
                nn.Dropout(dropout * 0.7),
                nn.Linear(self.repr_dim, 5),
            )
            if self.use_slice_lattice
            else None
        )

        self.physics_engine = (
            BiomechanicalPhysicsEngine(atlas_version=self.atlas_version)
            if (self.use_physics or self.use_wrist_aux)
            else None
        )
        self.physics_pot = PhysicsPotentialLayer(self.repr_dim, hidden=32, dropout=min(0.20, dropout * 0.5)) if self.use_physics else None
        if self.use_chord_trigram:
            trig_dim = CHORD_ULNAR_TRIGRAM_PHYS_DIM if self.use_ulnar_trigram else CHORD_TRIGRAM_PHYS_DIM
        else:
            trig_dim = ULNAR_TRIGRAM_PHYS_DIM if self.use_ulnar_trigram else TRIGRAM_PHYS_DIM
        self.trigram_phys_pot = TrigramPhysicsPotentialLayer(self.repr_dim, hidden=24, in_dim=trig_dim) if self.use_trigram_physics else None
        self.wrist_head = WristTrajectoryHead(self.repr_dim, dropout=min(0.25, dropout * 0.7)) if self.use_wrist_aux else None
        if self.use_wrist_feedback:
            # Generic slice-level wrist predictor (used directly by non-hierarchical backbones;
            # HierarchicalSliceNoteNet also runs an intermediate Cycle-1 slice wrist head!)
            self.final_slice_wrist_head = nn.Sequential(
                nn.LayerNorm(self.repr_dim),
                nn.Dropout(min(0.20, dropout * 0.6)),
                nn.Linear(self.repr_dim, 64),
                nn.SiLU(),
                nn.Linear(64, 2),  # [delta_wx_wk, wy_norm]
            )
            # Zero-initialized context gate converting wrist misalignment -> 5-finger CRF unary potential
            self.wrist_crf_gate = nn.Sequential(
                nn.LayerNorm(self.repr_dim),
                nn.Linear(self.repr_dim, 2),
            )
            nn.init.zeros_(self.wrist_crf_gate[-1].weight)
            nn.init.zeros_(self.wrist_crf_gate[-1].bias)
        else:
            self.final_slice_wrist_head = None
            self.wrist_crf_gate = None

        self.slice_lattice_2nd_head = (
            SliceLattice2ndOrderHead(self.repr_dim, dropout=dropout)
            if self.use_slice_lattice_2nd
            else None
        )
        self.multi_mode_head = (
            MultiModalTrajectoryHead(
                self.repr_dim,
                num_modes=self.num_modes,
                crf_dim=(125 if self.crf_order == 2 else 25),
                dropout=dropout,
            )
            if self.num_modes > 1
            else None
        )

    def encode_backbone(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        black: torch.Tensor,
        t_sec: torch.Tensor,
        dur_sec: torch.Tensor,
        slice_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        voice_edges: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] = (None, None, None),
        held_edges: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] = (None, None, None),
        lengths: torch.Tensor | None = None,
        all_valid: bool = False,
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward_v4(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        midis: torch.Tensor,
        t_sec: torch.Tensor,
        dur_sec: torch.Tensor,
        slice_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        voice_edges: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] = (None, None, None),
        held_edges: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] = (None, None, None),
        style_ids: torch.Tensor | None = None,
        hand_role_ids: torch.Tensor | None = None,
        other_slices: tuple | None = None,
        anatomy_vec: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        all_valid: bool | None = None,
    ) -> dict[str, torch.Tensor | None]:
        if all_valid is None:
            all_valid = bool(valid_mask.all().item())
        if not all_valid and lengths is None:
            lengths = valid_mask.sum(dim=1).clamp_min(1).cpu()
        black = x[:, :, 1]

        bb_kwargs = {}
        if self.use_slice_argi:
            bb_kwargs["other_slices"] = other_slices
        h_out = self.encode_backbone(
            x,
            pos,
            black,
            t_sec,
            dur_sec,
            slice_ids,
            valid_mask,
            voice_edges=voice_edges,
            held_edges=held_edges,
            lengths=lengths,
            all_valid=all_valid,
            **bb_kwargs,
        )
        aux_slice_wrist: list[torch.Tensor] = []
        sl_geom: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        shift_logits_list: list[torch.Tensor] = []
        if isinstance(h_out, tuple):
            if len(h_out) == 4:
                h, aux_slice_wrist, sl_geom, shift_logits_list = h_out
            else:
                h, aux_slice_wrist, sl_geom = h_out
        else:
            h = h_out
        if self.style_film is not None:
            eff_sid = style_ids if self.use_style_film else None
            eff_rid = hand_role_ids if self.use_hand_role else None
            h = self.style_film(h, style_ids=eff_sid, hand_role_ids=eff_rid)
        if self.anatomy_film is not None and anatomy_vec is not None:
            h = self.anatomy_film(h, anatomy_vec=anatomy_vec)

        crf_logits = self.heads.forward_crf(h)
        phi_unary = None
        wrist_unary_pot = None
        slice_wrist_preds: list[torch.Tensor] = list(aux_slice_wrist)
        h_sl_pooled: torch.Tensor | None = None
        need_h_sl = (
            (self.use_wrist_feedback and self.physics_engine is not None and self.final_slice_wrist_head is not None and self.wrist_crf_gate is not None)
            or (self.slice_lattice_2nd_head is not None and self.physics_engine is not None)
        )
        if need_h_sl:
            if sl_geom is None:
                sl_geom = _compute_slice_geometry(pos, t_sec, slice_ids, valid_mask)
            sl_idx, sl_pos, sl_t, sl_valid, sl_cnt = sl_geom
            B, T, D = h.shape
            M = sl_pos.shape[1]
            h_sl_f = h.new_zeros((B, M, D), dtype=torch.float32)
            h_sl_f.scatter_add_(1, sl_idx.unsqueeze(-1).expand(B, T, D), h.float() * valid_mask.float().unsqueeze(-1))
            h_sl_pooled = (h_sl_f / sl_cnt.clamp_min(1.0).unsqueeze(-1)).to(h.dtype)

        if self.use_wrist_feedback and self.physics_engine is not None and self.final_slice_wrist_head is not None and self.wrist_crf_gate is not None:
            assert sl_geom is not None and h_sl_pooled is not None
            sl_idx, sl_pos, sl_t, sl_valid, sl_cnt = sl_geom
            w_fin = self.final_slice_wrist_head(h_sl_pooled)  # (B, M, 2)
            slice_wrist_preds.append(w_fin)
            _, wx_abs_n, wy_n = _build_wrist_kinematic_context(w_fin, sl_pos, sl_t, sl_valid, sl_idx, pos)
            err_x, err_y = self.physics_engine.compute_wrist_finger_errors(wx_abs_n, wy_n, pos, black)
            gw = self.wrist_crf_gate(h)  # (B, T, 2), zero-init -> starts at 0!
            wrist_unary_pot = -(gw[..., 0:1] * err_x.to(h.dtype) + gw[..., 1:2] * err_y.to(h.dtype))  # (B, T, 5)

        if self.physics_pot is not None and self.physics_engine is not None:
            phi_unary = self.physics_engine.compute_unary_physics(x, black, anatomy_vec=anatomy_vec)
            phi_trans = self.physics_engine.compute_step_transition_physics(
                pos, midis, black, t_sec, dur_sec, slice_ids, valid_mask, anatomy_vec=anatomy_vec
            )
            phys_25 = self.physics_pot(h, phi_unary, phi_trans)
            if wrist_unary_pot is not None:
                B, T, _ = phys_25.shape
                phys_25 = (phys_25.view(B, T, 5, 5) + wrist_unary_pot.to(phys_25.dtype).view(B, T, 1, 5)).reshape(B, T, 25)
            if self.same_slice_barrier > 0.0:
                # Native hard physical monotonicity barrier inside CRF partition function for chords k <= 5
                k_est = (x[:, :, 4] * 4.0).round() + (x[:, :, 5] * 4.0).round() + 1.0
                safe_k = (k_est <= 5.5).to(phys_25.dtype).unsqueeze(-1)
                phys_25 = phys_25 - self.same_slice_barrier * phi_trans[..., 13].to(phys_25.dtype) * safe_k
            if crf_logits.shape[-1] == 125:
                B, T, _ = phys_25.shape
                phys_lifted = phys_25.view(B, T, 1, 5, 5).expand(B, T, 5, 5, 5).reshape(B, T, 125)
                crf_logits = crf_logits + phys_lifted
                if self.trigram_phys_pot is not None:
                    phi_trig = self.physics_engine.compute_trigram_physics(
                        pos, midis, black, t_sec, slice_ids, valid_mask,
                        include_chord=self.use_chord_trigram,
                        anatomy_vec=anatomy_vec,
                        include_ulnar_osc=self.use_ulnar_trigram,
                    )
                    crf_logits = crf_logits + self.trigram_phys_pot(h, phi_trig)
            else:
                crf_logits = crf_logits + phys_25

        slice_unary = None
        if self.slice_unary_head is not None:
            slice_unary = self.slice_unary_head(h)
            if phi_unary is not None and self.physics_pot is not None:
                # Reuse learned unary physics affordance (e.g. chord-rank feasibility, black-key thumb)
                hn = self.physics_pot.h_norm(h)
                g_u = 1.0 + 0.8 * torch.tanh(self.physics_pot.unary_gate(hn))
                mod_u = phi_unary.to(h.dtype) * g_u.unsqueeze(2)
                slice_unary = slice_unary + (self.physics_pot.unary_mlp(mod_u) + self.physics_pot.unary_linear(mod_u)).squeeze(-1)
            if wrist_unary_pot is not None:
                slice_unary = slice_unary + wrist_unary_pot.to(slice_unary.dtype)

        slice_trans2 = None
        if self.slice_lattice_2nd_head is not None and self.physics_engine is not None:
            assert sl_geom is not None and h_sl_pooled is not None
            _, sl_pos, sl_t, sl_valid, _ = sl_geom
            M_sl = sl_pos.shape[1]
            sl_wx, sl_wy, _, sl_k, _ = compute_slice_state_wrist_centers(
                self.physics_engine.single_wrist_rel, pos, black, slice_ids, valid_mask, M_sl
            )
            slice_trans2 = self.slice_lattice_2nd_head.score_slice_trigrams(
                h_sl_pooled, sl_k, sl_wx, sl_wy, sl_t, sl_valid
            )

        mode_crf_logits = None
        mode_router_logits = None
        if self.multi_mode_head is not None:
            mode_crf_logits, mode_router_logits = self.multi_mode_head(h, crf_logits, valid_mask)
            best_k = mode_router_logits.argmax(dim=-1)
            crf_logits = mode_crf_logits[torch.arange(h.shape[0], device=h.device), best_k]

        wrist_pred = self.wrist_head(h) if self.wrist_head is not None else None
        return {
            "h": h,
            "crf_logits": crf_logits,
            "slice_unary": slice_unary,
            "slice_trans2": slice_trans2,
            "wrist_pred": wrist_pred,
            "slice_wrist_preds": slice_wrist_preds if slice_wrist_preds else None,
            "sl_geom": sl_geom,
            "shift_logits": shift_logits_list if shift_logits_list else None,
            "mode_crf_logits": mode_crf_logits,
            "mode_router_logits": mode_router_logits,
        }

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
        """Backward-compatible forward signature returning `(h, crf_logits)`."""
        dur = dur_sec if dur_sec is not None else torch.full_like(t_sec, 0.25)
        out = self.forward_v4(
            x, pos, midis, t_sec, dur, slice_ids, valid_mask, lengths=lengths, all_valid=all_valid
        )
        return out["h"], out["crf_logits"]


# =============================================================================
# Architecture 0 (Controlled Ablation Bridge): PhysicsSliceBiLSTM
# =============================================================================
class PhysicsSliceBiLSTM(V4FingeringBase):
    """Clean SliceContextBiLSTM augmented with optional PhysicsPotentialLayer, StyleFiLM, and WristAux."""

    def __init__(
        self,
        in_dim: int = 240,
        d_model: int = 224,
        n_layers: int = 2,
        dropout: float = 0.35,
        crf_order: int = 2,
        use_physics: bool = True,
        use_style_film: bool = False,
        use_hand_role: bool = False,
        use_wrist_aux: bool = True,
        use_slice_lattice: bool = False,
        same_slice_barrier: float = 0.0,
        **kwargs,
    ):
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        super().__init__(
            repr_dim=d_model * 2,
            dropout=dropout,
            crf_order=crf_order,
            use_physics=use_physics,
            use_style_film=use_style_film,
            use_hand_role=use_hand_role,
            use_wrist_aux=use_wrist_aux,
            use_slice_lattice=use_slice_lattice,
            detach_pair_grad=(not use_slice_lattice),
            same_slice_barrier=same_slice_barrier,
            use_trigram_physics=bool(kwargs.get("use_trigram_physics", False)),
            use_chord_trigram=bool(kwargs.get("use_chord_trigram", False)),
            use_wrist_feedback=bool(kwargs.get("use_wrist_feedback", False)),
            use_slice_argi=bool(kwargs.get("use_slice_argi", False)),
            use_anatomy_film=bool(kwargs.get("use_anatomy_film", False)),
            use_ulnar_trigram=bool(kwargs.get("use_ulnar_trigram", False)),
            atlas_version=str(kwargs.get("atlas_version", "v1")),
            use_slice_lattice_2nd=bool(kwargs.get("use_slice_lattice_2nd", False)),
            use_hand_frame_gate=bool(kwargs.get("use_hand_frame_gate", False)),
            num_modes=int(kwargs.get("num_modes", 1)),
        )
        self.lstm = nn.LSTM(
            in_dim,
            d_model,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=(dropout if n_layers > 1 else 0.0),
        )
        self.slice_context = SliceContextGate(self.repr_dim, dropout=dropout)

    def encode_backbone(
        self,
        x, pos, black, t_sec, dur_sec, slice_ids, valid_mask,
        voice_edges=(None, None, None), held_edges=(None, None, None),
        lengths=None, all_valid=False,
    ) -> torch.Tensor:
        h = _run_packed_bilstm(self.lstm, x, valid_mask, lengths=lengths, all_valid=all_valid)
        return h + self.slice_context(h, slice_ids, valid_mask)


# =============================================================================
# Architecture 1: PolyGraphBiLSTM (Flagship Polyphonic Score-Graph + BiLSTM + Motif Attention)
# =============================================================================
class PolyGraphBiLSTM(V4FingeringBase):
    """Interleaved Residual BiLSTM + 4-Relation Polyphonic Score-Graph + Motif-RoPE Phrase Attention.

    Topology:
      Input Stem (240 -> D)
        -> Residual BiLSTM Block 1
        -> PolyphonicGraphBlock 1 (Intra-Chord Edge Attn + Voice MPNN + Held MPNN + MultiScale Conv)
        -> Residual BiLSTM Block 2
        -> MotifRoPEAttention (wide 64-note phrase/motif/held self-attention)
        -> [Optional Layer 3+: Residual BiLSTM + PolyphonicGraphBlock]
        -> StyleHandFiLM -> Physics-Injected 125-dim CRF + Exact 10-State Chord-Lattice CRF + 3D Wrist Head
    """

    def __init__(
        self,
        in_dim: int = 240,
        d_model: int = 384,
        n_layers: int = 3,
        n_heads: int = 6,
        dropout: float = 0.35,
        drop_path: float = 0.08,
        local_window: int = 64,
        crf_order: int = 2,
        use_physics: bool = True,
        use_style_film: bool = True,
        use_hand_role: bool = True,
        use_wrist_aux: bool = True,
        use_slice_lattice: bool = True,
        same_slice_barrier: float = 0.0,
        **kwargs,
    ):
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        super().__init__(
            repr_dim=d_model,
            dropout=dropout,
            crf_order=crf_order,
            use_physics=use_physics,
            use_style_film=use_style_film,
            use_hand_role=use_hand_role,
            use_wrist_aux=use_wrist_aux,
            use_slice_lattice=use_slice_lattice,
            detach_pair_grad=False,
            same_slice_barrier=same_slice_barrier,
            use_trigram_physics=bool(kwargs.get("use_trigram_physics", False)),
            use_chord_trigram=bool(kwargs.get("use_chord_trigram", False)),
            use_wrist_feedback=bool(kwargs.get("use_wrist_feedback", False)),
            use_slice_argi=bool(kwargs.get("use_slice_argi", False)),
            use_anatomy_film=bool(kwargs.get("use_anatomy_film", False)),
            use_ulnar_trigram=bool(kwargs.get("use_ulnar_trigram", False)),
            atlas_version=str(kwargs.get("atlas_version", "v1")),
            use_slice_lattice_2nd=bool(kwargs.get("use_slice_lattice_2nd", False)),
            use_hand_frame_gate=bool(kwargs.get("use_hand_frame_gate", False)),
            num_modes=int(kwargs.get("num_modes", 1)),
        )
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            LockedDropout(min(0.20, dropout * 0.55)),
        )
        dp_rates = [drop_path * i / max(1, n_layers - 1) for i in range(n_layers)]
        self.lstm_blocks = nn.ModuleList(
            [BiLSTMBlock(d_model, dropout=dropout, drop_path=dp_rates[i]) for i in range(n_layers)]
        )
        self.graph_blocks = nn.ModuleList(
            [
                PolyphonicGraphBlock(d_model, n_heads=n_heads, dropout=dropout * 0.85, drop_path=dp_rates[i])
                for i in range(n_layers)
            ]
        )
        # Wide phrase & motif-recurrence self-attention placed after layer 2 (and final layer if n_layers >= 3)
        self.motif_attn = MotifRoPEAttention(
            d_model, n_heads=n_heads, local_window=local_window, dropout=dropout * 0.75
        )
        self.motif_dp = DropPath(drop_path)
        self.final_norm = nn.LayerNorm(d_model)

    def encode_backbone(
        self,
        x, pos, black, t_sec, dur_sec, slice_ids, valid_mask,
        voice_edges=(None, None, None), held_edges=(None, None, None),
        lengths=None, all_valid=False,
    ) -> torch.Tensor:
        h = self.in_proj(x)
        n_l = len(self.lstm_blocks)
        for i in range(n_l):
            h = self.lstm_blocks[i](h, valid_mask, lengths=lengths, all_valid=all_valid)
            h = self.graph_blocks[i](
                h, pos, black, t_sec, dur_sec, slice_ids, valid_mask,
                voice_edges=voice_edges, held_edges=held_edges,
            )
            if i == min(1, n_l - 1):
                h = h + self.motif_dp(self.motif_attn(h, pos, t_sec, dur_sec, slice_ids, valid_mask))
        return self.final_norm(h)


# =============================================================================
# Architecture 2: HierarchicalSliceNoteNet (Two-Level Dual-Stream Slice <-> Note)
# =============================================================================
class SliceAttentionPool(nn.Module):
    """Attention-pool variable-size onset-slice notes into one Slice Hand-Posture token."""

    def __init__(self, d_note: int, d_slice: int):
        super().__init__()
        self.score = nn.Sequential(nn.LayerNorm(d_note), nn.Linear(d_note, 1))
        self.proj = nn.Linear(d_note * 2 + 4, d_slice)
        self.norm = nn.LayerNorm(d_slice)

    def forward(
        self,
        h: torch.Tensor,
        pos: torch.Tensor,
        t_sec: torch.Tensor,
        slice_ids: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(S [B,M,Ds], sl_pos [B,M], sl_t [B,M], sl_valid [B,M], sl_idx [B,T], sl_lengths [B])`."""
        B, T, D = h.shape
        device = h.device
        is_new = torch.zeros((B, T), dtype=torch.bool, device=device)
        is_new[:, 0] = valid_mask[:, 0]
        if T > 1:
            is_new[:, 1:] = valid_mask[:, 1:] & (slice_ids[:, 1:] != slice_ids[:, :-1])
        sl_idx = (is_new.long().cumsum(dim=1) - 1).clamp_min(0)  # (B, T)
        sl_counts = is_new.long().sum(dim=1).clamp_min(1)        # (B,)
        M = int(sl_counts.max().item())
        sl_valid = torch.arange(M, device=device).unsqueeze(0) < sl_counts.unsqueeze(1)

        # Masked softmax attention within each slice using exp(score - max) scatter
        raw_sc = self.score(h).squeeze(-1).float().clamp(-10.0, 10.0)  # (B, T)
        w_exp = torch.where(valid_mask, raw_sc.exp(), torch.zeros_like(raw_sc))
        w_sum = h.new_zeros((B, M), dtype=torch.float32)
        w_sum.scatter_add_(1, sl_idx, w_exp)
        w_norm = (w_exp / w_sum.gather(1, sl_idx).clamp_min(1e-6)).to(h.dtype)

        # Weighted mean & max-like mean per slice (accumulate in fp32 for bf16 stability)
        sl_attn_h = h.new_zeros((B, M, D), dtype=torch.float32)
        sl_attn_h.scatter_add_(1, sl_idx.unsqueeze(-1).expand(B, T, D), h.float() * w_norm.float().unsqueeze(-1))

        sl_cnt = h.new_zeros((B, M), dtype=torch.float32)
        sl_cnt.scatter_add_(1, sl_idx, valid_mask.float())
        sl_mean_h = h.new_zeros((B, M, D), dtype=torch.float32)
        sl_mean_h.scatter_add_(1, sl_idx.unsqueeze(-1).expand(B, T, D), h.float() * valid_mask.float().unsqueeze(-1))
        sl_mean_h = sl_mean_h / sl_cnt.clamp_min(1.0).unsqueeze(-1)
        sl_attn_h = sl_attn_h.to(h.dtype)
        sl_mean_h = sl_mean_h.to(h.dtype)

        # Slice geometric summary: [mean_pos/14, span_pos/14, k/5, is_chord]
        sl_pos = h.new_zeros((B, M), dtype=torch.float32)
        sl_pos.scatter_add_(1, sl_idx, pos.float() * valid_mask.float())
        sl_pos = sl_pos / sl_cnt.clamp_min(1.0)

        sl_t = h.new_zeros((B, M), dtype=torch.float32)
        sl_t.scatter_add_(1, sl_idx, t_sec.float() * valid_mask.float())
        sl_t = sl_t / sl_cnt.clamp_min(1.0)

        # Approximate chord span using weighted variance of pos inside slice
        pos_dev = (pos.float() - sl_pos.gather(1, sl_idx)).abs() * valid_mask.float()
        sl_span = h.new_zeros((B, M), dtype=torch.float32)
        sl_span.scatter_add_(1, sl_idx, pos_dev)
        sl_span = (2.0 * sl_span / sl_cnt.clamp_min(1.0)) / 14.0

        geo = torch.stack(
            [
                (sl_pos / 42.0).clamp(-2.0, 2.0),
                sl_span.clamp(0.0, 2.0),
                (sl_cnt / 5.0).clamp(0.0, 1.5),
                (sl_cnt > 1.5).float(),
            ],
            dim=-1,
        ).to(h.dtype)

        S = self.norm(self.proj(torch.cat([sl_attn_h, sl_mean_h, geo], dim=-1)))
        return S, sl_pos, sl_t, sl_valid, sl_idx, sl_counts.cpu()


class SliceRoPEAttention(nn.Module):
    """Self-attention over Slice Hand-Posture tokens (covers 2x-4x longer rhythmic phrase horizon)."""

    def __init__(self, d_slice: int, n_heads: int = 4, local_window: int = 96, dropout: float = 0.25):
        super().__init__()
        assert d_slice % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_slice // n_heads
        self.local_window = int(local_window)
        self.norm = nn.LayerNorm(d_slice)
        self.qkv = nn.Linear(d_slice, d_slice * 3, bias=False)
        self.out = nn.Linear(d_slice, d_slice)
        self.drop = nn.Dropout(dropout)
        self.rel_bias = nn.Sequential(
            nn.Linear(4, n_heads * 2),
            nn.SiLU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        S: torch.Tensor,
        sl_pos: torch.Tensor,
        sl_t: torch.Tensor,
        sl_valid: torch.Tensor,
    ) -> torch.Tensor:
        B, M, D = S.shape
        hn = self.norm(S)
        qkv = self.qkv(hn).view(B, M, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        idx = torch.arange(M, device=S.device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("m,d->md", idx, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(S.dtype)[None, None, :, :]
        sin = emb.sin().to(S.dtype)[None, None, :, :]
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin

        dp = (sl_pos[:, None, :] - sl_pos[:, :, None]) / 14.0
        dt = sl_t[:, None, :] - sl_t[:, :, None]
        dt_f = torch.sign(dt) * torch.log1p(dt.abs())
        same_p = (dp.abs() < 0.02).to(S.dtype)
        rel = torch.stack([dp.to(S.dtype), dp.abs().to(S.dtype), dt_f.to(S.dtype), same_p], dim=-1)
        bias = self.rel_bias(rel).permute(0, 3, 1, 2)

        pos_i = torch.arange(M, device=S.device)
        allow = ((pos_i[None, :] - pos_i[:, None]).abs() <= self.local_window).unsqueeze(0) & sl_valid[:, None, :]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) + bias
        scores = scores.masked_fill(~allow.unsqueeze(1), -1e4)
        probs = self.drop(F.softmax(scores.float(), dim=-1).to(S.dtype))
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, M, D)
        return self.out(out)


class HierarchicalSliceNoteNet(V4FingeringBase):
    """Two-Level Dual-Stream Hierarchical Slice <-> Note Architecture.

    Stream 1 (Slice Level): Reasons about hand-position trajectory & chord progressions across
                            onset slices (seeing 2x-4x wider rhythmic phrase context).
    Stream 2 (Note Level):  Receives top-down Slice Hand-Posture FiLM modulation + executes
                            fine finger coordination via BiLSTM + PolyphonicGraphBlock.
    Runs 2 full Bottom-Up -> Slice-Reason -> Top-Down -> Note-Refine cycles.
    """

    def __init__(
        self,
        in_dim: int = 240,
        d_model: int = 320,
        d_slice: int = 256,
        n_cycles: int = 2,
        n_heads: int = 4,
        dropout: float = 0.35,
        drop_path: float = 0.08,
        local_window: int = 96,
        crf_order: int = 2,
        use_physics: bool = True,
        use_style_film: bool = True,
        use_hand_role: bool = True,
        use_wrist_aux: bool = True,
        use_slice_lattice: bool = True,
        same_slice_barrier: float = 0.0,
        **kwargs,
    ):
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.d_slice = int(d_slice)
        super().__init__(
            repr_dim=d_model,
            dropout=dropout,
            crf_order=crf_order,
            use_physics=use_physics,
            use_style_film=use_style_film,
            use_hand_role=use_hand_role,
            use_wrist_aux=use_wrist_aux,
            use_slice_lattice=use_slice_lattice,
            detach_pair_grad=False,
            same_slice_barrier=same_slice_barrier,
            use_trigram_physics=bool(kwargs.get("use_trigram_physics", False)),
            use_chord_trigram=bool(kwargs.get("use_chord_trigram", False)),
            use_wrist_feedback=bool(kwargs.get("use_wrist_feedback", False)),
            use_slice_argi=bool(kwargs.get("use_slice_argi", False)),
            use_anatomy_film=bool(kwargs.get("use_anatomy_film", False)),
            use_ulnar_trigram=bool(kwargs.get("use_ulnar_trigram", False)),
            atlas_version=str(kwargs.get("atlas_version", "v1")),
            use_slice_lattice_2nd=bool(kwargs.get("use_slice_lattice_2nd", False)),
            use_hand_frame_gate=bool(kwargs.get("use_hand_frame_gate", False)),
            num_modes=int(kwargs.get("num_modes", 1)),
        )
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            LockedDropout(min(0.20, dropout * 0.55)),
        )
        self.note_stem = BiLSTMBlock(d_model, dropout=dropout, drop_path=0.0)

        self.pools = nn.ModuleList()
        self.slice_lstms = nn.ModuleList()
        self.slice_attns = nn.ModuleList()
        self.top_down_films = nn.ModuleList()
        self.note_lstms = nn.ModuleList()
        self.note_graphs = nn.ModuleList()
        for c in range(n_cycles):
            dp = drop_path * (c + 1) / max(1, n_cycles)
            self.pools.append(SliceAttentionPool(d_model, d_slice))
            self.slice_lstms.append(BiLSTMBlock(d_slice, dropout=dropout, drop_path=dp))
            self.slice_attns.append(SliceRoPEAttention(d_slice, n_heads=n_heads, local_window=local_window, dropout=dropout * 0.75))
            td = nn.Sequential(nn.LayerNorm(d_slice), nn.Linear(d_slice, d_model * 2))
            nn.init.zeros_(td[-1].weight)
            nn.init.zeros_(td[-1].bias)
            self.top_down_films.append(td)
            self.note_lstms.append(BiLSTMBlock(d_model, dropout=dropout, drop_path=dp))
            self.note_graphs.append(PolyphonicGraphBlock(d_model, n_heads=n_heads, dropout=dropout * 0.85, drop_path=dp))

        self.slice_res_proj = nn.Linear(d_slice, d_slice)
        if self.use_hand_frame_gate:
            self.hand_frame_gates = nn.ModuleList(
                [HandFrameShiftGate(d_slice, dropout=dropout) for _ in range(n_cycles)]
            )
        else:
            self.hand_frame_gates = None
        if self.use_slice_argi:
            self.other_enc = OtherHandSliceEncoder(
                d_slice, d_other=min(128, max(64, d_slice // 2)), dropout=min(0.25, dropout * 0.7)
            )
            self.slice_argis = nn.ModuleList(
                [
                    SliceARGIBlock(d_slice, n_heads=n_heads, time_window_sec=1.5, dropout=min(0.25, dropout * 0.7))
                    for _ in range(n_cycles)
                ]
            )
        else:
            self.other_enc = None
            self.slice_argis = None
        if self.use_wrist_feedback:
            self.cycle_wrist_heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(d_slice),
                        nn.Dropout(min(0.20, dropout * 0.5)),
                        nn.Linear(d_slice, 64),
                        nn.SiLU(),
                        nn.Linear(64, 2),
                    )
                    for _ in range(n_cycles)
                ]
            )
            self.wrist_fb_films = nn.ModuleList()
            for _ in range(n_cycles):
                wf = nn.Sequential(nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, d_model * 2))
                nn.init.zeros_(wf[-1].weight)
                nn.init.zeros_(wf[-1].bias)
                self.wrist_fb_films.append(wf)
        else:
            self.cycle_wrist_heads = None
            self.wrist_fb_films = None
        self.final_norm = nn.LayerNorm(d_model)

    def encode_backbone(
        self,
        x, pos, black, t_sec, dur_sec, slice_ids, valid_mask,
        voice_edges=(None, None, None), held_edges=(None, None, None),
        lengths=None, all_valid=False, other_slices=None,
    ):
        h = self.note_stem(self.in_proj(x), valid_mask, lengths=lengths, all_valid=all_valid)
        S_prev = None
        cycle_w_preds: list[torch.Tensor] = []
        cycle_shift_logits: list[torch.Tensor] = []
        last_sl_geom = None
        S_other = None
        o_pos = o_min = o_max = o_t = o_end = o_val = None
        is_lh = (x[:, 0, 3] < 0).long()
        if self.other_enc is not None and other_slices is not None:
            o_x, o_pos, o_min, o_max, o_t, o_end, o_val = other_slices
            if o_x is not None and o_x.shape[1] > 0:
                S_other = self.other_enc(o_x.to(h.dtype), o_val)

        for c_idx, (pool, s_lstm, s_attn, td_film, n_lstm, n_graph) in enumerate(
            zip(self.pools, self.slice_lstms, self.slice_attns, self.top_down_films, self.note_lstms, self.note_graphs)
        ):
            S, sl_pos, sl_t, sl_valid, sl_idx, sl_lengths = pool(h, pos, t_sec, slice_ids, valid_mask)
            if S_prev is not None:
                S = S + 0.5 * self.slice_res_proj(S_prev)
            sl_all_val = bool(sl_valid.all().item())
            S = s_lstm(S, sl_valid, lengths=sl_lengths, all_valid=sl_all_val)
            S = S + s_attn(S, sl_pos, sl_t, sl_valid)
            if self.slice_argis is not None and S_other is not None:
                S = S + self.slice_argis[c_idx](
                    S, sl_pos, sl_t, sl_valid, is_lh,
                    S_other, o_pos, o_min, o_max, o_t, o_end, o_val,
                )
            if self.hand_frame_gates is not None:
                dS_hf, sh_lg = self.hand_frame_gates[c_idx](S, sl_pos, sl_t, sl_valid)
                S = S + dS_hf
                cycle_shift_logits.append(sh_lg)
            S_prev = S

            # Top-down broadcast Slice Hand-Trajectory state back into every note of that slice
            gb = td_film(S)  # (B, M, 2*D)
            gb_note = gb.gather(1, sl_idx.unsqueeze(-1).expand(-1, -1, gb.shape[-1]))
            gamma, beta = gb_note.chunk(2, dim=-1)
            h = h * (1.0 + 0.5 * torch.tanh(gamma)) + beta

            if self.cycle_wrist_heads is not None and self.wrist_fb_films is not None:
                w_c = self.cycle_wrist_heads[c_idx](S)  # (B, M, 2)
                cycle_w_preds.append(w_c)
                w_ctx, _, _ = _build_wrist_kinematic_context(w_c, sl_pos, sl_t, sl_valid, sl_idx, pos)
                wgb = self.wrist_fb_films[c_idx](w_ctx.to(h.dtype))
                wg, wb = wgb.chunk(2, dim=-1)
                h = h * (1.0 + 0.5 * torch.tanh(wg)) + wb

            if self.use_wrist_feedback or self.use_hand_frame_gate or self.use_slice_lattice_2nd:
                sl_cnt = pos.new_zeros((pos.shape[0], sl_pos.shape[1]), dtype=torch.float32)
                sl_cnt.scatter_add_(1, sl_idx, valid_mask.float())
                last_sl_geom = (sl_idx, sl_pos, sl_t, sl_valid, sl_cnt)

            h = n_lstm(h, valid_mask, lengths=lengths, all_valid=all_valid)
            h = n_graph(
                h, pos, black, t_sec, dur_sec, slice_ids, valid_mask,
                voice_edges=voice_edges, held_edges=held_edges,
            )
        h_fin = self.final_norm(h)
        if self.use_wrist_feedback or self.use_hand_frame_gate or self.use_slice_lattice_2nd:
            return h_fin, cycle_w_preds, last_sl_geom, cycle_shift_logits
        return h_fin


# =============================================================================
# Architecture 3: HybridConformerGraph (Alternating BiLSTM + Conformer + Polyphonic Graph)
# =============================================================================
class HybridConformerGraph(V4FingeringBase):
    """Alternating Residual BiLSTM + RoPE Conformer + Polyphonic Score-Graph architecture.

    Fixes pure Conformer's phase-blurring weakness on long uniform scales by interleaving
    recurrent BiLSTM state propagation while keeping Conformer's strong global/local
    pitch-relative attention and depthwise conv diversity for ensembling.
    """

    def __init__(
        self,
        in_dim: int = 240,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        dropout: float = 0.30,
        drop_path: float = 0.10,
        local_window: int = 64,
        crf_order: int = 2,
        use_physics: bool = True,
        use_style_film: bool = True,
        use_hand_role: bool = True,
        use_wrist_aux: bool = True,
        use_slice_lattice: bool = True,
        same_slice_barrier: float = 0.0,
        **kwargs,
    ):
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        super().__init__(
            repr_dim=d_model,
            dropout=dropout,
            crf_order=crf_order,
            use_physics=use_physics,
            use_style_film=use_style_film,
            use_hand_role=use_hand_role,
            use_wrist_aux=use_wrist_aux,
            use_slice_lattice=use_slice_lattice,
            detach_pair_grad=False,
            same_slice_barrier=same_slice_barrier,
            use_trigram_physics=bool(kwargs.get("use_trigram_physics", False)),
            use_chord_trigram=bool(kwargs.get("use_chord_trigram", False)),
            use_wrist_feedback=bool(kwargs.get("use_wrist_feedback", False)),
            use_slice_argi=bool(kwargs.get("use_slice_argi", False)),
            use_anatomy_film=bool(kwargs.get("use_anatomy_film", False)),
            use_ulnar_trigram=bool(kwargs.get("use_ulnar_trigram", False)),
            atlas_version=str(kwargs.get("atlas_version", "v1")),
            use_slice_lattice_2nd=bool(kwargs.get("use_slice_lattice_2nd", False)),
            use_hand_frame_gate=bool(kwargs.get("use_hand_frame_gate", False)),
            num_modes=int(kwargs.get("num_modes", 1)),
        )
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            LockedDropout(min(0.20, dropout * 0.6)),
        )
        dp_rates = [drop_path * i / max(1, n_layers - 1) for i in range(n_layers)]
        self.conf_blocks = nn.ModuleList(
            [
                ConformerBlock(
                    d_model,
                    n_heads=n_heads,
                    kernel_size=9,
                    dropout=dropout,
                    ffn_mult=2,
                    drop_path=dp_rates[i],
                    local_window=local_window,
                    use_locked_dropout=True,
                )
                for i in range(n_layers)
            ]
        )
        # Interleave 2 BiLSTM phase-tracking blocks (after layer 0 and layer n_layers-2) + 2 Polyphonic Graph blocks
        self.lstm_early = BiLSTMBlock(d_model, dropout=dropout, drop_path=drop_path * 0.5)
        self.lstm_late = BiLSTMBlock(d_model, dropout=dropout, drop_path=drop_path)
        self.graph_mid = PolyphonicGraphBlock(d_model, n_heads=n_heads, dropout=dropout * 0.85, drop_path=drop_path * 0.6)
        self.graph_top = PolyphonicGraphBlock(d_model, n_heads=n_heads, dropout=dropout * 0.85, drop_path=drop_path)
        self.final_norm = nn.LayerNorm(d_model)

    def encode_backbone(
        self,
        x, pos, black, t_sec, dur_sec, slice_ids, valid_mask,
        voice_edges=(None, None, None), held_edges=(None, None, None),
        lengths=None, all_valid=False,
    ) -> torch.Tensor:
        h = self.in_proj(x)
        rel_in = compute_rel_attn_input(pos, t_sec, slice_ids, h.dtype)
        n_l = len(self.conf_blocks)
        mid_idx = max(0, n_l // 2 - 1)
        for i, blk in enumerate(self.conf_blocks):
            h = blk(h, pos, t_sec, slice_ids, valid_mask, rel_in=rel_in)
            if i == 0:
                h = self.lstm_early(h, valid_mask, lengths=lengths, all_valid=all_valid)
            if i == mid_idx:
                h = self.graph_mid(
                    h, pos, black, t_sec, dur_sec, slice_ids, valid_mask,
                    voice_edges=voice_edges, held_edges=held_edges,
                )
            if i == n_l - 1:
                h = self.lstm_late(h, valid_mask, lengths=lengths, all_valid=all_valid)
                h = self.graph_top(
                    h, pos, black, t_sec, dur_sec, slice_ids, valid_mask,
                    voice_edges=voice_edges, held_edges=held_edges,
                )
        return self.final_norm(h)


def build_v4_model(
    arch: str,
    in_dim: int = 240,
    d_model: int = 384,
    n_layers: int = 3,
    n_heads: int = 6,
    dropout: float = 0.35,
    drop_path: float = 0.08,
    local_window: int = 64,
    crf_order: int = 2,
    use_physics: bool = True,
    use_style_film: bool = True,
    use_hand_role: bool = True,
    use_wrist_aux: bool = True,
    use_slice_lattice: bool = True,
    d_slice: int = 256,
    same_slice_barrier: float = 0.0,
    use_trigram_physics: bool = False,
    use_chord_trigram: bool = False,
    use_wrist_feedback: bool = False,
    use_slice_argi: bool = False,
    use_anatomy_film: bool = False,
    use_ulnar_trigram: bool = False,
    atlas_version: str = "v1",
    use_slice_lattice_2nd: bool = False,
    use_hand_frame_gate: bool = False,
    num_modes: int = 1,
) -> V4FingeringBase:
    if arch == "phys_slice_bilstm":
        return PhysicsSliceBiLSTM(
            in_dim=in_dim,
            d_model=d_model,
            n_layers=n_layers,
            dropout=dropout,
            crf_order=crf_order,
            use_physics=use_physics,
            use_style_film=use_style_film,
            use_hand_role=use_hand_role,
            use_wrist_aux=use_wrist_aux,
            use_slice_lattice=use_slice_lattice,
            same_slice_barrier=same_slice_barrier,
            use_trigram_physics=use_trigram_physics,
            use_chord_trigram=use_chord_trigram,
            use_wrist_feedback=use_wrist_feedback,
            use_slice_argi=use_slice_argi,
            use_anatomy_film=use_anatomy_film,
            use_ulnar_trigram=use_ulnar_trigram,
            atlas_version=atlas_version,
            use_slice_lattice_2nd=use_slice_lattice_2nd,
            use_hand_frame_gate=use_hand_frame_gate,
            num_modes=num_modes,
        )
    if arch == "polygraph_bilstm":
        return PolyGraphBiLSTM(
            in_dim=in_dim,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
            drop_path=drop_path,
            local_window=local_window,
            crf_order=crf_order,
            use_physics=use_physics,
            use_style_film=use_style_film,
            use_hand_role=use_hand_role,
            use_wrist_aux=use_wrist_aux,
            use_slice_lattice=use_slice_lattice,
            same_slice_barrier=same_slice_barrier,
            use_trigram_physics=use_trigram_physics,
            use_chord_trigram=use_chord_trigram,
            use_wrist_feedback=use_wrist_feedback,
            use_slice_argi=use_slice_argi,
            use_anatomy_film=use_anatomy_film,
            use_ulnar_trigram=use_ulnar_trigram,
            atlas_version=atlas_version,
            use_slice_lattice_2nd=use_slice_lattice_2nd,
            use_hand_frame_gate=use_hand_frame_gate,
            num_modes=num_modes,
        )
    if arch == "hier_slice_note":
        return HierarchicalSliceNoteNet(
            in_dim=in_dim,
            d_model=d_model,
            d_slice=d_slice,
            n_cycles=max(2, n_layers),
            n_heads=n_heads,
            dropout=dropout,
            drop_path=drop_path,
            local_window=local_window,
            crf_order=crf_order,
            use_physics=use_physics,
            use_style_film=use_style_film,
            use_hand_role=use_hand_role,
            use_wrist_aux=use_wrist_aux,
            use_slice_lattice=use_slice_lattice,
            same_slice_barrier=same_slice_barrier,
            use_trigram_physics=use_trigram_physics,
            use_chord_trigram=use_chord_trigram,
            use_wrist_feedback=use_wrist_feedback,
            use_slice_argi=use_slice_argi,
            use_anatomy_film=use_anatomy_film,
            use_ulnar_trigram=use_ulnar_trigram,
            atlas_version=atlas_version,
            use_slice_lattice_2nd=use_slice_lattice_2nd,
            use_hand_frame_gate=use_hand_frame_gate,
            num_modes=num_modes,
        )
    if arch == "hybrid_conformer":
        return HybridConformerGraph(
            in_dim=in_dim,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
            drop_path=drop_path,
            local_window=local_window,
            crf_order=crf_order,
            use_physics=use_physics,
            use_style_film=use_style_film,
            use_hand_role=use_hand_role,
            use_wrist_aux=use_wrist_aux,
            use_slice_lattice=use_slice_lattice,
            same_slice_barrier=same_slice_barrier,
            use_trigram_physics=use_trigram_physics,
            use_chord_trigram=use_chord_trigram,
            use_wrist_feedback=use_wrist_feedback,
            use_slice_argi=use_slice_argi,
            use_anatomy_film=use_anatomy_film,
            use_ulnar_trigram=use_ulnar_trigram,
            atlas_version=atlas_version,
            use_slice_lattice_2nd=use_slice_lattice_2nd,
            use_hand_frame_gate=use_hand_frame_gate,
            num_modes=num_modes,
        )
    raise ValueError(f"Unknown V4 arch: {arch}")
