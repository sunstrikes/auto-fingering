"""Differentiable 3D MuJoCo + 2D Biomechanical Hand Physics Layer (zero runtime MuJoCo dependency).

Combines:
  1. Exact 28-DoF MuJoCo M-Hand 3D kinematic atlas (`mujoco_physics_atlas.npz`)
     precomputed offline via OSQP IK (joint-space work, 3D wrist displacement,
     3D wrist rotation strain, 3D tip reach error, 3D inter-finger capsule clearance).
  2. Exact continuous 2D hand biomechanics matching `src/solver/keyboard.ts` and
     `src/solver/handKinematics.ts` (true 23.5 mm white-key coordinates, asymmetric
     anatomical finger-pair comfort/max spans 1-2..4-5, ulnar 3-4-5 tendon coupling,
     black-key tip depth, thumb-under/cross-over 3D bridge clearance, wrist velocity,
     and hard structural barriers for same-slice monotonicity & held-finger steals).
  3. Context-Modulated Neural Physics Potential Layer (`PhysicsPotentialLayer`) that
     injects learned context-gated physical energies directly into the CRF & pairwise
     potentials before exact partition-function normalization, plus a Continuous 3D
     Wrist Trajectory Auxiliary Head (`WristTrajectoryHead`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ATLAS_PATH = Path(__file__).resolve().parent / "mujoco_physics_atlas.npz"
ULNAR_ATLAS_PATH = Path(__file__).resolve().parent / "mujoco_physics_atlas_ulnar.npz"
ATLAS_V2_PATH = Path(__file__).resolve().parent / "mujoco_physics_atlas_v2.npz"
ULNAR_ATLAS_V2_PATH = Path(__file__).resolve().parent / "mujoco_physics_atlas_ulnar_v2.npz"


def resolve_atlas_paths(atlas_version: str = "v1") -> tuple[Path, Path]:
    if str(atlas_version).lower() in ("v2", "manifold_v2", "manifold"):
        return ATLAS_V2_PATH, ULNAR_ATLAS_V2_PATH
    return ATLAS_PATH, ULNAR_ATLAS_PATH

# Exact white-key units per semitone (matches `src/solver/keyboard.ts`)
_SEMITONE_KEY_POS = np.array(
    [0.5, 0.928, 1.5, 2.072, 2.5, 3.5, 3.916, 4.5, 5.0, 5.5, 6.084, 6.5],
    dtype=np.float32,
)
_REAL_WHITE_KEY_MM = 23.5

# Exact anatomical comfort/max white-key spans for M-hand (matches `src/solver/keyboard.ts`)
_BASE_MAX_SPAN = np.array(
    [
        [0.0, 5.5, 6.5, 7.2, 8.3],
        [5.5, 0.0, 2.7, 4.6, 6.0],
        [6.5, 2.7, 0.0, 2.4, 4.3],
        [7.2, 4.6, 2.4, 0.0, 2.6],
        [8.3, 6.0, 4.3, 2.6, 0.0],
    ],
    dtype=np.float32,
)
_MAX_SPAN_CEIL = np.array(
    [
        [0.0, 6.5, 6.8, 7.0, 7.0],
        [6.5, 0.0, 3.5, 5.5, 6.5],
        [6.8, 3.5, 0.0, 3.0, 5.2],
        [7.0, 5.5, 3.0, 0.0, 3.2],
        [7.0, 6.5, 5.2, 3.2, 0.0],
    ],
    dtype=np.float32,
)
# Natural resting finger offsets (white-key units, RH frame)
_REST_OFFSET_WK = np.array([-2.2, -0.7, 0.0, 0.85, 1.85], dtype=np.float32)
# Finger tip Y depths (mm from knuckle line, matches `handKinematics.ts`)
_WHITE_TIP_Y_MM = np.array([-24.5, -46.0, -55.8, -48.0, -31.3], dtype=np.float32)
_BLACK_TIP_Y_MM = np.array([-63.6, -75.4, -81.3, -76.4, -66.6], dtype=np.float32)
# Finger weakness / black-key awkwardness priors
_FINGER_WEAKNESS = np.array([0.0, 0.0, 0.0, 0.35, 0.45], dtype=np.float32)
_THUMB_PINKY_BLK = np.array([1.0, 0.0, 0.0, 0.0, 0.55], dtype=np.float32)

UNARY_PHYS_DIM = 8
TRANS_PHYS_DIM = 18
EDGE_PHYS_DIM = 18
TRIGRAM_PHYS_DIM = 7
CHORD_TRIGRAM_PHYS_DIM = 10
ULNAR_TRIGRAM_PHYS_DIM = 8
CHORD_ULNAR_TRIGRAM_PHYS_DIM = 11


def _normalize_pair_static(ps: np.ndarray, *, manifold_v2: bool = False) -> np.ndarray:
    """Normalize raw `(..., 6)` MuJoCo static pair metrics into O(1) channels."""
    ps_norm = ps.astype(np.float32, copy=True)
    ps_norm[..., 0] = np.clip(ps[..., 0] / 10.0, 0.0, 4.0)             # tip_err (10mm scale)
    eff_div = 1.0 if manifold_v2 else 3.0
    ps_norm[..., 1] = np.clip(ps[..., 1] / eff_div, 0.0, 3.0)          # joint_effort
    ps_norm[..., 2] = np.clip(ps[..., 2] / 0.8, 0.0, 3.0)              # wrist_rot_strain
    if manifold_v2:
        # True 3D capsule/ellipsoid mj_geomDistance in mm (<=0mm penetration, >=8mm safe)
        ps_norm[..., 3] = np.clip((8.0 - ps[..., 3]) / 6.0, 0.0, 3.0)
    else:
        ps_norm[..., 3] = np.clip((20.0 - ps[..., 3]) / 12.0, 0.0, 2.0)  # site-distance collision deficit (<20mm)
    ps_norm[..., 4] = np.clip(ps[..., 4] / 0.10, -2.0, 2.0)            # wrist_rel_x (10cm)
    ps_norm[..., 5] = np.clip((ps[..., 5] - 0.24) / 0.05, -2.0, 2.0)   # wrist_y centered around 240mm
    return ps_norm


def _normalize_pair_trans(pt: np.ndarray, *, manifold_v2: bool = False) -> np.ndarray:
    """Normalize raw `(..., 6)` MuJoCo transition pair metrics into O(1) channels."""
    pt_norm = pt.astype(np.float32, copy=True)
    pt_norm[..., 0] = np.clip(pt[..., 0] / 2.5, 0.0, 4.0)              # dq_work
    pt_norm[..., 1] = np.clip(np.abs(pt[..., 1]) / 0.12, 0.0, 3.0)     # |wrist_dx| (12cm)
    pt_norm[..., 2] = np.clip(np.abs(pt[..., 2]) / 0.05, 0.0, 3.0)     # |wrist_dy| (5cm)
    pt_norm[..., 3] = np.clip(pt[..., 3] / 0.6, 0.0, 3.0)              # wrist_drot
    eff_div = 1.0 if manifold_v2 else 3.0
    pt_norm[..., 4] = np.clip(pt[..., 4] / eff_div, 0.0, 3.0)          # curr_effort
    pt_norm[..., 5] = np.clip(pt[..., 5] / 12.0, 0.0, 4.0)             # continuity_tip_err (12mm)
    return pt_norm


def load_mujoco_atlas(path: Path = ATLAS_PATH) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(
            f"MuJoCo 3D physics atlas not found at {path}. "
            f"Run `.venv-physics/bin/python python/fingering_v2/build_physics_atlas.py` first."
        )
    data = np.load(path)
    return {k: data[k] for k in data.files}


def load_mujoco_ulnar_atlas(path: Path = ULNAR_ATLAS_PATH) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    data = np.load(path)
    return {k: data[k] for k in data.files}


class BiomechanicalPhysicsEngine(nn.Module):
    """Pure-PyTorch vectorized 3D MuJoCo + 2D Biomechanics feature & target generator.

    All tables are registered as non-trainable buffers so `.to(device)` moves them once
    and ONNX export sees pure tensor gather/arithmetic ops.
    Supports continuous anatomy conditioning `anatomy_vec = [span_scale, flex34, flex45]`
    with exact 2D bilinear interpolation over the 3x3 ulnar MuJoCo atlas and strict bitwise
    equivalence when `anatomy_vec` is `None` or `[1.0, 1.0, 1.0]`.
    """

    def __init__(
        self,
        atlas_path: Path | None = None,
        ulnar_atlas_path: Path | None = None,
        atlas_version: str = "v1",
    ):
        super().__init__()
        default_base, default_ulnar = resolve_atlas_paths(atlas_version)
        atlas_path = atlas_path if atlas_path is not None else default_base
        ulnar_atlas_path = ulnar_atlas_path if ulnar_atlas_path is not None else default_ulnar
        self.atlas_version = str(atlas_version)
        atlas = load_mujoco_atlas(atlas_path)
        atlas_fmt = str(atlas["atlas_format"].item()) if "atlas_format" in atlas else "fixed_v1"
        self.is_manifold_v2 = atlas_fmt == "manifold_v2" or self.atlas_version.lower() in ("v2", "manifold_v2", "manifold")
        self._single_effort_div = 1.0 if self.is_manifold_v2 else 3.0
        self.ds_min = int(atlas["ds_min"])
        self.ds_max = int(atlas["ds_max"])
        self.n_ds = self.ds_max - self.ds_min + 1

        # Flatten (5, 5, 2, 2, 37, 6) -> (4 * 37, 25, 6) for fast coalesced row gather
        ps_raw = atlas["pair_static"].astype(np.float32)
        pt_raw = atlas["pair_trans"].astype(np.float32)
        ps = ps_raw.reshape(25, 4 * self.n_ds, 6).transpose(1, 0, 2)
        pt = pt_raw.reshape(25, 4 * self.n_ds, 6).transpose(1, 0, 2)
        ps_norm = _normalize_pair_static(ps, manifold_v2=self.is_manifold_v2)
        pt_norm = _normalize_pair_trans(pt, manifold_v2=self.is_manifold_v2)

        self.register_buffer("pair_static_tbl", torch.from_numpy(np.ascontiguousarray(ps_norm)))  # (148, 25, 6)
        self.register_buffer("pair_trans_tbl", torch.from_numpy(np.ascontiguousarray(pt_norm)))   # (148, 25, 6)
        self.register_buffer("single_wrist_rel", torch.from_numpy(atlas["single_wrist_rel"].astype(np.float32)))  # (5, 2, 4)
        self.register_buffer("single_effort", torch.from_numpy(atlas["single_effort"].astype(np.float32)))        # (5, 2, 3)

        # Optional 3x3 (flex34, flex45) MuJoCo ulnar delta tables for exact 2D bilinear interpolation.
        # Stored with persistent=False so legacy V4 checkpoints load cleanly without state_dict mismatch.
        u_atlas = load_mujoco_ulnar_atlas(ulnar_atlas_path)
        self.has_ulnar_atlas = u_atlas is not None
        if u_atlas is not None:
            ps_u = np.zeros((4 * self.n_ds, 9, 25, 6), dtype=np.float32)
            pt_u = np.zeros((4 * self.n_ds, 9, 25, 6), dtype=np.float32)
            se_u = np.zeros((9, 5, 2, 3), dtype=np.float32)
            sw_u = np.zeros((9, 5, 2, 4), dtype=np.float32)
            for i in range(3):
                for j in range(3):
                    idx9 = i * 3 + j
                    if i == 2 and j == 2:
                        # Standard (1.0, 1.0) anchor is strictly zero delta for bitwise invariance
                        continue
                    ps_ij = (ps_raw + u_atlas["pair_static_delta"][i, j].astype(np.float32)).reshape(25, 4 * self.n_ds, 6).transpose(1, 0, 2)
                    pt_ij = (pt_raw + u_atlas["pair_trans_delta"][i, j].astype(np.float32)).reshape(25, 4 * self.n_ds, 6).transpose(1, 0, 2)
                    ps_u[:, idx9] = _normalize_pair_static(ps_ij, manifold_v2=self.is_manifold_v2) - ps_norm
                    pt_u[:, idx9] = _normalize_pair_trans(pt_ij, manifold_v2=self.is_manifold_v2) - pt_norm
                    se_u[idx9] = u_atlas["single_effort_delta"][i, j].astype(np.float32)
                    sw_u[idx9] = u_atlas["single_wrist_rel_delta"][i, j].astype(np.float32)
        else:
            ps_u = np.zeros((4 * self.n_ds, 9, 25, 6), dtype=np.float32)
            pt_u = np.zeros((4 * self.n_ds, 9, 25, 6), dtype=np.float32)
            se_u = np.zeros((9, 5, 2, 3), dtype=np.float32)
            sw_u = np.zeros((9, 5, 2, 4), dtype=np.float32)
        self.register_buffer("pair_static_ulnar_delta", torch.from_numpy(np.ascontiguousarray(ps_u)), persistent=False)
        self.register_buffer("pair_trans_ulnar_delta", torch.from_numpy(np.ascontiguousarray(pt_u)), persistent=False)
        self.register_buffer("single_effort_ulnar_delta", torch.from_numpy(np.ascontiguousarray(se_u)), persistent=False)
        self.register_buffer("single_wrist_rel_ulnar_delta", torch.from_numpy(np.ascontiguousarray(sw_u)), persistent=False)

        # Pairwise anatomical matrices flattened to (25,)
        fa = np.repeat(np.arange(5), 5)
        fb = np.tile(np.arange(5), 5)
        max_span = np.maximum(0.5, _BASE_MAX_SPAN[fa, fb]).astype(np.float32)
        ceil_span = np.maximum(0.5, _MAX_SPAN_CEIL[fa, fb]).astype(np.float32)
        rest_diff = (_REST_OFFSET_WK[fb] - _REST_OFFSET_WK[fa]).astype(np.float32)
        same_f = (fa == fb).astype(np.float32)
        strict_inc = (fa < fb).astype(np.float32)
        strict_dec = (fa > fb).astype(np.float32)
        is_thumb_under_pair = ((fa >= 1) & (fa <= 3) & (fb == 0)).astype(np.float32)
        is_cross_over_pair = ((fa == 0) & (fb >= 1) & (fb <= 3)).astype(np.float32)
        is_non_thumb_inv = ((fa != 0) & (fb != 0) & (fa != fb)).astype(np.float32)
        is_ulnar_pair = ((fa >= 2) & (fb >= 2) & (fa != fb)).astype(np.float32)
        is_34_pair = (((fa == 2) & (fb == 3)) | ((fa == 3) & (fb == 2))).astype(np.float32)
        is_45_pair = (((fa == 3) & (fb == 4)) | ((fa == 4) & (fb == 3))).astype(np.float32)
        is_35_pair = (((fa == 2) & (fb == 4)) | ((fa == 4) & (fb == 2))).astype(np.float32)
        dir_sign = np.where(fa < fb, 1.0, np.where(fa > fb, -1.0, 0.0)).astype(np.float32)
        tau_awk = (0.55 * is_34_pair + 0.75 * is_45_pair + 0.45 * is_35_pair).astype(np.float32)
        held_w_ulnar = (5.5 * is_34_pair + 4.2 * is_45_pair).astype(np.float32)
        adj_ulnar = (is_34_pair + is_45_pair).astype(np.float32)
        f_gap = np.abs(fb - fa).astype(np.float32)

        self.register_buffer("max_span_25", torch.from_numpy(max_span))
        self.register_buffer("ceil_span_25", torch.from_numpy(ceil_span))
        self.register_buffer("rest_diff_25", torch.from_numpy(rest_diff))
        self.register_buffer("same_f_25", torch.from_numpy(same_f))
        self.register_buffer("strict_inc_25", torch.from_numpy(strict_inc))
        self.register_buffer("strict_dec_25", torch.from_numpy(strict_dec))
        self.register_buffer("thumb_under_pair_25", torch.from_numpy(is_thumb_under_pair))
        self.register_buffer("cross_over_pair_25", torch.from_numpy(is_cross_over_pair))
        self.register_buffer("non_thumb_pair_25", torch.from_numpy(is_non_thumb_inv))
        self.register_buffer("ulnar_pair_25", torch.from_numpy(is_ulnar_pair))
        self.register_buffer("pair_34_25", torch.from_numpy(is_34_pair))
        self.register_buffer("pair_45_25", torch.from_numpy(is_45_pair), persistent=False)
        self.register_buffer("pair_35_25", torch.from_numpy(is_35_pair), persistent=False)
        self.register_buffer("dir_sign_25", torch.from_numpy(dir_sign), persistent=False)
        self.register_buffer("tau_awk_25", torch.from_numpy(tau_awk), persistent=False)
        self.register_buffer("held_w_ulnar_25", torch.from_numpy(held_w_ulnar), persistent=False)
        self.register_buffer("adj_ulnar_25", torch.from_numpy(adj_ulnar), persistent=False)
        self.register_buffer("f_gap_25", torch.from_numpy(f_gap))
        self.register_buffer("rest_offset_5", torch.from_numpy(_REST_OFFSET_WK))
        self.register_buffer("finger_weak_5", torch.from_numpy(_FINGER_WEAKNESS))
        self.register_buffer("thumb_pinky_blk_5", torch.from_numpy(_THUMB_PINKY_BLK))
        self.register_buffer("white_tip_y_5", torch.from_numpy(_WHITE_TIP_Y_MM / 80.0))
        self.register_buffer("black_tip_y_5", torch.from_numpy(_BLACK_TIP_Y_MM / 80.0))

        # Precompute 125-state trigram (a, b, c) anatomical index buffers for 2nd-order minimum-jerk physics
        fa3 = np.repeat(np.arange(5), 25)
        fb3 = np.tile(np.repeat(np.arange(5), 5), 5)
        fc3 = np.tile(np.arange(5), 25)
        self.register_buffer("fa3_125", torch.from_numpy(fa3.astype(np.int64)), persistent=False)
        self.register_buffer("fb3_125", torch.from_numpy(fb3.astype(np.int64)), persistent=False)
        self.register_buffer("fc3_125", torch.from_numpy(fc3.astype(np.int64)), persistent=False)
        self.register_buffer("trig_mono_up_125", torch.from_numpy(((fa3 < fb3) & (fb3 < fc3)).astype(np.float32)), persistent=False)
        self.register_buffer("trig_mono_dn_125", torch.from_numpy(((fa3 > fb3) & (fb3 > fc3)).astype(np.float32)), persistent=False)
        self.register_buffer("trig_ac_eq_125", torch.from_numpy((fa3 == fc3).astype(np.float32)), persistent=False)
        self.register_buffer("trig_zigzag_125", torch.from_numpy((((fa3 < fb3) & (fb3 > fc3)) | ((fa3 > fb3) & (fb3 < fc3))).astype(np.float32)), persistent=False)
        self.register_buffer("trig_rep_rot_125", torch.from_numpy((((fa3 > fb3) & (fb3 > fc3)) | ((fa3 < fb3) & (fb3 < fc3))).astype(np.float32)), persistent=False)
        self.register_buffer("trig_ab_inc_125", torch.from_numpy((fa3 < fb3).astype(np.float32)), persistent=False)
        self.register_buffer("trig_bc_inc_125", torch.from_numpy((fb3 < fc3).astype(np.float32)), persistent=False)
        trig_osc34 = (((fa3 == 2) & (fb3 == 3) & (fc3 == 2)) | ((fa3 == 3) & (fb3 == 2) & (fc3 == 3))).astype(np.float32)
        trig_osc45 = (((fa3 == 3) & (fb3 == 4) & (fc3 == 3)) | ((fa3 == 4) & (fb3 == 3) & (fc3 == 4))).astype(np.float32)
        trig_roll345 = (((fa3 == 2) & (fb3 == 3) & (fc3 == 4)) | ((fa3 == 4) & (fb3 == 3) & (fc3 == 2))).astype(np.float32)
        self.register_buffer("trig_osc34_125", torch.from_numpy(trig_osc34), persistent=False)
        self.register_buffer("trig_osc45_125", torch.from_numpy(trig_osc45), persistent=False)
        self.register_buffer("trig_roll345_125", torch.from_numpy(trig_roll345), persistent=False)

    @staticmethod
    def _bilinear_weights_3x3(flex34: torch.Tensor, flex45: torch.Tensor) -> torch.Tensor:
        """Exact ONNX-safe 2D bilinear hat weights `(..., 9)` on uniform grid `{0.0, 0.5, 1.0}^2`."""
        u = flex34.clamp(0.0, 1.0)
        v = flex45.clamp(0.0, 1.0)
        bu = torch.stack(
            [(1.0 - 2.0 * u).clamp(0.0, 1.0), (1.0 - (2.0 * u - 1.0).abs()).clamp(0.0, 1.0), (2.0 * u - 1.0).clamp(0.0, 1.0)],
            dim=-1,
        )  # (..., 3)
        bv = torch.stack(
            [(1.0 - 2.0 * v).clamp(0.0, 1.0), (1.0 - (2.0 * v - 1.0).abs()).clamp(0.0, 1.0), (2.0 * v - 1.0).clamp(0.0, 1.0)],
            dim=-1,
        )  # (..., 3)
        return (bu.unsqueeze(-1) * bv.unsqueeze(-2)).reshape(*u.shape, 9)

    def _expand_anatomy(
        self,
        anatomy_vec: torch.Tensor | None,
        target_shape: tuple[int, ...],
        batch_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Broadcast `(B, 3)` anatomy `[span_scale, flex34, flex45]` to `target_shape` + 9-pt bilinear weights."""
        if anatomy_vec is None:
            return None
        av = anatomy_vec.float()
        if av.ndim == 1:
            av = av.unsqueeze(0)
        if batch_idx is not None:
            av_exp = av[batch_idx]  # (E, 3)
        elif len(target_shape) == 2:
            # (B, T)
            av_exp = av.unsqueeze(1).expand(target_shape[0], target_shape[1], 3)
        elif len(target_shape) == 1:
            # (E,) with single-item anatomy (1, 3) or exact (E, 3)
            if av.shape[0] == 1:
                av_exp = av.expand(target_shape[0], 3)
            else:
                av_exp = av
        else:
            view_shape = (av.shape[0],) + (1,) * (len(target_shape) - 1) + (3,)
            av_exp = av.view(view_shape).expand(*target_shape, 3)
        span_scale = av_exp[..., 0].clamp(0.70, 1.30)
        flex34 = av_exp[..., 1].clamp(0.0, 1.0)
        flex45 = av_exp[..., 2].clamp(0.0, 1.0)
        w9 = self._bilinear_weights_3x3(flex34, flex45)  # (*target_shape, 9)
        return span_scale, flex34, flex45, w9

    def _lookup_tables(
        self,
        blk_u: torch.Tensor,
        blk_v: torch.Tensor,
        ds_hf: torch.Tensor,
        w9: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Lookup MuJoCo static & transition tables for shape `(...)` -> `(..., 25, 6)`.

        When `w9` (`(..., 9)`) is supplied, adds exact 2D bilinearly interpolated 3x3 ulnar deltas.
        """
        bu = (blk_u > 0.5).long()
        bv = (blk_v > 0.5).long()
        ds_idx = ds_hf.round().long().clamp(self.ds_min, self.ds_max) - self.ds_min
        flat_key = ((bu * 2 + bv) * self.n_ds + ds_idx).reshape(-1)  # (M,)
        # Coalesced row gather: tbl is (148, 25, 6) -> select dim=0 -> (M, 25, 6)
        st = self.pair_static_tbl[flat_key].reshape(*blk_u.shape, 25, 6)
        tr = self.pair_trans_tbl[flat_key].reshape(*blk_u.shape, 25, 6)
        if w9 is not None and self.has_ulnar_atlas:
            w9_exp = w9.to(st.dtype).unsqueeze(-1).unsqueeze(-1)  # (..., 9, 1, 1)
            st_d = self.pair_static_ulnar_delta[flat_key].reshape(*blk_u.shape, 9, 25, 6)
            tr_d = self.pair_trans_ulnar_delta[flat_key].reshape(*blk_u.shape, 9, 25, 6)
            st = st + (st_d * w9_exp).sum(dim=-3)
            tr = tr + (tr_d * w9_exp).sum(dim=-3)
        return st, tr

    def compute_unary_physics(
        self,
        x_feat: torch.Tensor,
        black: torch.Tensor,
        anatomy_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute per-note 5-finger unary physics affordances `(B, T, 5, 8)`."""
        B, T = black.shape
        blk_idx = (black > 0.5).long()  # (B, T)
        if anatomy_vec is not None and self.has_ulnar_atlas:
            av = anatomy_vec.float()
            if av.ndim == 1:
                av = av.unsqueeze(0)
            w9_b = self._bilinear_weights_3x3(av[:, 1], av[:, 2])  # (B, 9)
            # (B, 5, 2, 3) & (B, 5, 2, 4)
            se_tbl = self.single_effort.unsqueeze(0) + (
                w9_b[:, :, None, None, None] * self.single_effort_ulnar_delta.unsqueeze(0)
            ).sum(dim=1)
            sw_tbl = self.single_wrist_rel.unsqueeze(0) + (
                w9_b[:, :, None, None, None] * self.single_wrist_rel_ulnar_delta.unsqueeze(0)
            ).sum(dim=1)
            # Gather by blk_idx (B, T) -> (B, T, 5, C)
            b_idx_g = blk_idx.unsqueeze(1).unsqueeze(-1)  # (B, 1, T, 1)
            se = torch.gather(
                se_tbl.unsqueeze(2).expand(B, 5, T, 2, 3),
                3,
                b_idx_g.unsqueeze(-1).expand(B, 5, T, 1, 3),
            ).squeeze(3).permute(0, 2, 1, 3)
            sw = torch.gather(
                sw_tbl.unsqueeze(2).expand(B, 5, T, 2, 4),
                3,
                b_idx_g.unsqueeze(-1).expand(B, 5, T, 1, 4),
            ).squeeze(3).permute(0, 2, 1, 3)
        else:
            # single_effort: (5, 2, 3) -> gather by blk_idx -> (B, T, 5, 3)
            se = self.single_effort[:, blk_idx, :].permute(1, 2, 0, 3)
            sw = self.single_wrist_rel[:, blk_idx, :].permute(1, 2, 0, 3)
        # Note chord position features from x_feat[:, :, 4] = rank/4, x_feat[:, :, 5] = rem_after/4
        rank_i = (x_feat[:, :, 4] * 4.0).round()       # 0..k-1
        rem_i = (x_feat[:, :, 5] * 4.0).round()        # k-1..0
        k_est = rank_i + rem_i + 1.0
        is_chord = (k_est >= 1.5).float()
        f_idx = torch.arange(5, device=black.device, dtype=black.dtype).view(1, 1, 5)
        # Strictly infeasible monotonic chord rank (e.g. rank 2 cannot use finger 1 or 2; rem 2 cannot use 4 or 5)
        rank_infeasible = is_chord.unsqueeze(-1) * (
            (f_idx < rank_i.unsqueeze(-1)).float() + (f_idx > (4.0 - rem_i.unsqueeze(-1))).float()
        ).clamp_max(1.0)
        # Expected rank alignment inside chord
        rank_frac = torch.where(k_est > 1.5, rank_i / (k_est - 1.0).clamp_min(1.0), torch.full_like(rank_i, 0.5))
        f_frac = f_idx / 4.0
        rank_dist = is_chord.unsqueeze(-1) * (f_frac - rank_frac.unsqueeze(-1)).abs()

        blk_u = black.unsqueeze(-1)
        blk_awk = blk_u * self.thumb_pinky_blk_5.view(1, 1, 5)
        weak = self.finger_weak_5.view(1, 1, 5).expand(B, T, 5)
        tip_y = torch.where(blk_u > 0.5, self.black_tip_y_5.view(1, 1, 5), self.white_tip_y_5.view(1, 1, 5))

        return torch.stack(
            [
                (se[..., 1] / self._single_effort_div).clamp(0.0, 3.0),  # 0: MuJoCo 3D single-finger joint effort
                (se[..., 2] / 0.8).clamp(0.0, 3.0),                      # 1: MuJoCo 3D wrist rotation strain
                ((sw[..., 1] - 0.24) / 0.05).clamp(-2, 2),  # 2: MuJoCo 3D wrist inward depth Y
                blk_awk,                                    # 3: thumb/pinky black-key anatomical penalty
                weak,                                       # 4: finger 4/5 weakness prior
                tip_y,                                      # 5: 2D white/black finger tip depth
                rank_infeasible,                            # 6: exact monotonic chord-rank infeasibility
                rank_dist,                                  # 7: chord-rank alignment distance
            ],
            dim=-1,
        )

    def _compute_ulnar_pair_guardrail_raw(
        self,
        d_wk_25: torch.Tensor,
        bu_25: torch.Tensor,
        bv_25: torch.Tensor,
        dt_25: torch.Tensor,
        is_sim_25: torch.Tensor,
        is_held_25: torch.Tensor,
        is_seq_25: torch.Tensor,
        span_scale: torch.Tensor,
        flex34: torch.Tensor,
        flex45: torch.Tensor,
        bcast: tuple[int, ...],
    ) -> torch.Tensor:
        """Exact Plan §3.3 2D analytical ulnar guardrail energy `(..., 25)` aligned with TS `costModel.ts`."""
        s34 = (1.0 - flex34).clamp(0.0, 1.0).unsqueeze(-1)
        s45 = (1.0 - flex45).clamp(0.0, 1.0).unsqueeze(-1)
        s35 = 0.6 * s34 + 0.4 * s45
        sc = span_scale.unsqueeze(-1)

        p34 = self.pair_34_25.view(bcast)
        p45 = self.pair_45_25.view(bcast)
        p35 = self.pair_35_25.view(bcast)
        ulnar_p = self.ulnar_pair_25.view(bcast)
        dir_sign = self.dir_sign_25.view(bcast)
        tau_awk = self.tau_awk_25.view(bcast)
        held_w = self.held_w_ulnar_25.view(bcast)
        adj_ulnar = self.adj_ulnar_25.view(bcast)
        hard_max = torch.minimum(self.max_span_25.view(bcast) * sc, self.ceil_span_25.view(bcast))

        pair_stiff = p34 * s34 + p45 * s45 + p35 * s35
        guard_raw = sc * (
            p34 * (2.40 - 0.95 * s34)
            + p45 * (2.60 - 0.95 * s45)
            + p35 * (4.30 - 0.75 * s35).clamp_min(3.20)
            + (1.0 - ulnar_p) * self.max_span_25.view(bcast)
        )
        guard_sp = torch.minimum(hard_max, guard_raw).clamp_min(0.8)
        ucomf_sp = sc * (
            p34 * (1.65 - 0.55 * s34).clamp_min(1.10)
            + p45 * (1.80 - 0.60 * s45).clamp_min(1.15)
            + p35 * (3.20 - 0.65 * s35).clamp_min(2.15)
            + (1.0 - ulnar_p) * self.max_span_25.view(bcast)
        )

        # Order pair anatomically (f_low < f_high) via dir_sign so RH & LH share identical shear semantics
        directed_dx = d_wk_25 * dir_sign
        delta_b = (bv_25 - bu_25) * dir_sign
        tau_shear = (delta_b > 0.5).float() * tau_awk + (delta_b < -0.5).float() * 0.15
        d_eff = F.relu(directed_dx) + pair_stiff * tau_shear

        e_span = pair_stiff * (
            2.2 * F.relu(d_eff - ucomf_sp).pow(2)
            + 14.0 * F.relu(d_eff - guard_sp).pow(2)
        )
        e_cross = (directed_dx < 0.0).float() * pair_stiff * 12.0 * (F.relu(-directed_dx) + 0.35).pow(2)
        # Span/cross applies to simultaneous chords, held pairs, and fast-to-moderate legato transitions
        seq_span_gate = is_sim_25 + is_seq_25 * (1.0 - is_held_25) * (dt_25 < 0.65).float() * 0.65
        e_geom = (e_span + e_cross) * seq_span_gate.clamp_max(1.0)

        e_held = (
            is_held_25
            * held_w
            * pair_stiff
            * (1.0 + 0.5 * d_eff / guard_sp)
            * (1.0 + 0.12 / (dt_25 + 0.08))
        )
        e_alt1 = (
            is_seq_25
            * (1.0 - is_held_25)
            * adj_ulnar
            * pair_stiff
            * 0.85
            * F.relu(1.0 / (dt_25 + 0.08) - 1.0 / (0.35 + 0.08))
        )
        return (e_geom + e_held + e_alt1) * ulnar_p

    def compute_pair_physics(
        self,
        pos_u: torch.Tensor,
        pos_v: torch.Tensor,
        midi_u: torch.Tensor,
        midi_v: torch.Tensor,
        blk_u: torch.Tensor,
        blk_v: torch.Tensor,
        t_u: torch.Tensor,
        t_v: torch.Tensor,
        dur_u: torch.Tensor | None = None,
        same_slice_mask: torch.Tensor | None = None,
        held_overlap_mask: torch.Tensor | None = None,
        anatomy_vec: torch.Tensor | None = None,
        batch_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute exact 18-dim 3D MuJoCo + 2D Biomechanics physics tensor for ANY pair `(..., 25, 18)`.

        Works seamlessly on both `(B, T)` adjacent step tensors AND `(E,)` sparse graph edge tensors.
        """
        # Hand-frame white-key delta (`pos` is in half-white-key units -> divide by 2.0)
        d_wk = (pos_v - pos_u) * 0.5
        abs_d_wk = d_wk.abs()
        dm_abs = (midi_v - midi_u).float().abs()
        # Signed D4-symmetric semitone delta in hand frame
        sgn_dp = torch.where(d_wk > 1e-4, torch.ones_like(d_wk), torch.where(d_wk < -1e-4, -torch.ones_like(d_wk), torch.zeros_like(d_wk)))
        ds_hf = sgn_dp * dm_abs
        dt = (t_v - t_u).abs()

        if same_slice_mask is None:
            same_sl = (dt < 1e-4).float()
        else:
            same_sl = same_slice_mask.float()

        if held_overlap_mask is None:
            if dur_u is not None:
                is_held = ((dt >= 1e-4) & ((t_u + dur_u) > (t_v + 0.015))).float()
            else:
                is_held = torch.zeros_like(same_sl)
        else:
            is_held = held_overlap_mask.float()

        is_simult = (same_sl + is_held).clamp_max(1.0)
        is_seq = 1.0 - same_sl

        anat = self._expand_anatomy(anatomy_vec, tuple(d_wk.shape), batch_idx=batch_idx)
        w9 = anat[3] if anat is not None else None

        # 1. Exact 3D MuJoCo Atlas lookup (..., 25, 6) with 2D bilinear ulnar interpolation
        st_mj, tr_mj = self._lookup_tables(blk_u, blk_v, ds_hf, w9=w9)

        # Broadcast geometry to (..., 25)
        d_wk_25 = d_wk.unsqueeze(-1)
        abs_d_25 = abs_d_wk.unsqueeze(-1)
        dt_25 = dt.unsqueeze(-1)
        same_sl_25 = same_sl.unsqueeze(-1)
        is_held_25 = is_held.unsqueeze(-1)
        is_sim_25 = is_simult.unsqueeze(-1)
        is_seq_25 = is_seq.unsqueeze(-1)
        same_pitch_25 = (dm_abs < 0.5).float().unsqueeze(-1)

        # Reshape buffers for broadcasting
        bcast = (1,) * d_wk.ndim + (25,)
        ceil_sp = self.ceil_span_25.view(bcast)
        if anat is not None:
            max_sp = self.max_span_25.view(bcast) * anat[0].unsqueeze(-1)
        else:
            max_sp = self.max_span_25.view(bcast)
        rest_d = self.rest_diff_25.view(bcast)
        same_f = self.same_f_25.view(bcast)
        inc_f = self.strict_inc_25.view(bcast)
        dec_f = self.strict_dec_25.view(bcast)
        tu_pair = self.thumb_under_pair_25.view(bcast)
        co_pair = self.cross_over_pair_25.view(bcast)
        nt_pair = self.non_thumb_pair_25.view(bcast)
        ulnar_p = self.ulnar_pair_25.view(bcast)
        p34 = self.pair_34_25.view(bcast)
        fgap = self.f_gap_25.view(bcast)

        # 2. Exact 2D Biomechanical Strain & Crossing Kinematics
        # Same-direction anatomical span ratio & over-stretch excess
        same_dir = ((d_wk_25 > 0.1) & (inc_f > 0.5)) | ((d_wk_25 < -0.1) & (dec_f > 0.5))
        span_ratio = (abs_d_25 / max_sp).clamp(0.0, 2.5) * (1.0 - same_f)
        over_max = F.relu(abs_d_25 - max_sp).clamp(0.0, 4.0) * (1.0 - same_f)
        over_ceil = F.relu(abs_d_25 - ceil_sp).clamp(0.0, 4.0) * (1.0 - same_f)
        # Resting stretch deviation (how far from relaxed hand spacing)
        stretch_dev = ((d_wk_25 - rest_d).abs() / 4.0).clamp(0.0, 3.0) * same_dir.float()

        # Implied wrist lateral shift & velocity (white-key units/sec)
        wrist_shift_wk = (d_wk_25 - rest_d).abs()
        wrist_vel = (wrist_shift_wk / (dt_25 + 0.08) / 15.0).clamp(0.0, 4.0) * is_seq_25

        # Thumb-under / cross-over kinematics & 3D black-key vertical bridge clearance
        within_pivot = (abs_d_25 <= 3.0).float() * is_seq_25
        is_tu = within_pivot * (d_wk_25 > 0.1).float() * tu_pair
        is_co = within_pivot * (d_wk_25 < -0.1).float() * co_pair
        is_thumb_cross = is_tu + is_co
        # Clearance: raised black pivot (+1) vs black thumb (-1)
        bu_25 = blk_u.unsqueeze(-1)
        bv_25 = blk_v.unsqueeze(-1)
        cross_clearance = is_tu * (bu_25 - bv_25) + is_co * (bv_25 - bu_25)

        # Illegal / awkward crossings: non-thumb finger inversions (especially 3<->4!)
        is_inv = ((d_wk_25 > 0.1) & (dec_f > 0.5)) | ((d_wk_25 < -0.1) & (inc_f > 0.5))
        awkward_cross = within_pivot * is_inv.float() * nt_pair * (1.0 + 0.8 * p34)

        # Structural / Physical Hard Violation Barriers
        # (a) Same-slice non-monotonic or duplicate finger (notes are sorted thumb->pinky!)
        same_slice_viol = same_sl_25 * (1.0 - inc_f)
        # (b) Held-finger steal (reusing an active held finger on a different pitch!) or held inversion
        held_steal = is_held_25 * same_f * (1.0 - same_pitch_25)
        held_inv = is_held_25 * is_inv.float() * (1.0 - tu_pair * (abs_d_25 <= 2.5).float())
        # (c) Same-finger rapid non-repeat travel vs fast/slow same-key repetition
        same_f_travel = is_seq_25 * same_f * (1.0 - same_pitch_25) * ((abs_d_25 + 0.5) / (dt_25 + 0.10) / 10.0).clamp(0.0, 4.0)
        fast_rep_same_f = is_seq_25 * same_f * same_pitch_25 * (dt_25 < 0.35).float()
        slow_rep_diff_f = is_seq_25 * (1.0 - same_f) * same_pitch_25 * (dt_25 >= 0.45).float()
        # (d) Ulnar 3-4-5 tendon-coupled splay strain (+ anatomy-conditioned guardrail features; 0 delta at flex=1.0)
        ulnar_strain = ulnar_p * F.relu((abs_d_25 / fgap.clamp_min(1.0)) - 1.15).clamp(0.0, 3.0) * is_sim_25
        if anat is not None:
            ulnar_raw = self._compute_ulnar_pair_guardrail_raw(
                d_wk_25, bu_25, bv_25, dt_25, is_sim_25, is_held_25, is_seq_25,
                anat[0], anat[1], anat[2], bcast,
            )
            ulnar_strain = ulnar_strain + torch.log1p(ulnar_raw).clamp(0.0, 4.0)

        # Combine 6 MuJoCo 3D channels + 12 analytical 2D/3D biomechanics channels = 18 dims
        # Blend MuJoCo static metrics (for simultaneous/held) with transition metrics (for sequential)
        mj_reach_or_work = is_sim_25 * st_mj[..., 0] + is_seq_25 * tr_mj[..., 0]    # static 3D tip err / seq 3D dq work
        mj_effort = is_sim_25 * st_mj[..., 1] + is_seq_25 * tr_mj[..., 4]           # 3D joint posture effort
        mj_wrot = is_sim_25 * st_mj[..., 2] + is_seq_25 * tr_mj[..., 3]             # 3D wrist rot / delta rot
        mj_clr_or_cont = is_sim_25 * st_mj[..., 3] + is_seq_25 * tr_mj[..., 5]      # 3D collision deficit / continuity err
        mj_wdx = tr_mj[..., 1] * is_seq_25                                          # 3D MuJoCo |wrist_dx|
        mj_wdy = tr_mj[..., 2] * is_seq_25                                          # 3D MuJoCo |wrist_dy|

        return torch.stack(
            [
                mj_reach_or_work,           # 0: MuJoCo 3D tip_err (sim) / dq_work (seq)
                mj_effort,                  # 1: MuJoCo 3D joint effort
                mj_wrot,                    # 2: MuJoCo 3D wrist rotation / delta-rot
                mj_clr_or_cont,             # 3: MuJoCo 3D capsule collision (sim) / continuity err (seq)
                mj_wdx,                     # 4: MuJoCo 3D |wrist_dx|
                mj_wdy,                     # 5: MuJoCo 3D |wrist_dy| (black/white depth shift!)
                span_ratio,                 # 6: 2D anatomical span / max_span
                over_max + 2.0 * over_ceil, # 7: 2D over-span violation excess
                stretch_dev,                # 8: 2D resting stretch deviation
                wrist_vel,                  # 9: wrist lateral velocity (wk/s)
                is_thumb_cross,             # 10: thumb-under / cross-over flag
                cross_clearance,            # 11: 3D black-key crossing bridge clearance
                awkward_cross,              # 12: non-thumb awkward crossing (extra 3<->4)
                same_slice_viol,            # 13: same-slice duplicate/non-monotonic violation
                held_steal + held_inv,      # 14: held-finger steal / illegal held inversion
                same_f_travel,              # 15: same-finger different-key velocity penalty
                fast_rep_same_f - 0.5 * slow_rep_diff_f,  # 16: repeat-note speed-dependent physics
                ulnar_strain,               # 17: ulnar 3-4-5 tendon-coupling splay
            ],
            dim=-1,
        )

    def compute_step_transition_physics(
        self,
        pos: torch.Tensor,
        midis: torch.Tensor,
        black: torch.Tensor,
        t_sec: torch.Tensor,
        dur_sec: torch.Tensor,
        slice_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        anatomy_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute adjacent step `(t-1 -> t)` 25-pair physics tensor `(B, T, 25, 18)`."""
        B, T = pos.shape
        out = pos.new_zeros((B, T, 25, TRANS_PHYS_DIM))
        if T <= 1:
            return out
        same_sl = slice_ids[:, 1:] == slice_ids[:, :-1]
        step_phys = self.compute_pair_physics(
            pos[:, :-1],
            pos[:, 1:],
            midis[:, :-1],
            midis[:, 1:],
            black[:, :-1],
            black[:, 1:],
            t_sec[:, :-1],
            t_sec[:, 1:],
            dur_u=dur_sec[:, :-1],
            same_slice_mask=same_sl,
            anatomy_vec=anatomy_vec,
        )
        pair_valid = (valid_mask[:, 1:] & valid_mask[:, :-1]).to(step_phys.dtype)
        out[:, 1:] = step_phys * pair_valid[:, :, None, None]
        return out

    def compute_ulnar_guardrail_energies(
        self,
        pos: torch.Tensor,
        midis: torch.Tensor,
        black: torch.Tensor,
        t_sec: torch.Tensor,
        dur_sec: torch.Tensor,
        slice_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        anatomy_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact unclipped Plan §3.3 guardrail energies `(guard_25 [B,T,25], osc_125 [B,T,125])`."""
        B, T = pos.shape
        guard_25 = pos.new_zeros((B, T, 25), dtype=torch.float32)
        osc_125 = pos.new_zeros((B, T, 125), dtype=torch.float32)
        av = anatomy_vec.float()
        if av.ndim == 1:
            av = av.unsqueeze(0).expand(B, 3)

        if T > 1:
            d_wk = (pos[:, 1:] - pos[:, :-1]) * 0.5
            dt = (t_sec[:, 1:] - t_sec[:, :-1]).abs()
            same_sl = (slice_ids[:, 1:] == slice_ids[:, :-1]).float()
            is_held = ((same_sl < 0.5) & ((t_sec[:, :-1] + dur_sec[:, :-1]) > (t_sec[:, 1:] + 0.015))).float()
            is_sim = (same_sl + is_held).clamp_max(1.0)
            is_seq = 1.0 - same_sl
            anat = self._expand_anatomy(av, (B, T - 1))
            assert anat is not None
            raw = self._compute_ulnar_pair_guardrail_raw(
                d_wk.unsqueeze(-1),
                black[:, :-1].unsqueeze(-1),
                black[:, 1:].unsqueeze(-1),
                dt.unsqueeze(-1),
                is_sim.unsqueeze(-1),
                is_held.unsqueeze(-1),
                is_seq.unsqueeze(-1),
                anat[0],
                anat[1],
                anat[2],
                (1, 1, 25),
            )
            pv = (valid_mask[:, 1:] & valid_mask[:, :-1]).float().unsqueeze(-1)
            guard_25[:, 1:] = raw * pv

        if T > 2:
            v3 = valid_mask[:, 2:] & valid_mask[:, 1:-1] & valid_mask[:, :-2]
            seq3 = (
                v3
                & (slice_ids[:, 2:] > slice_ids[:, 1:-1])
                & (slice_ids[:, 1:-1] > slice_ids[:, :-2])
            ).float()
            dt_win = (t_sec[:, 2:] - t_sec[:, :-2]).clamp_min(0.05).unsqueeze(-1)
            s34 = (1.0 - av[:, 1].clamp(0.0, 1.0)).view(B, 1, 1)
            s45 = (1.0 - av[:, 2].clamp(0.0, 1.0)).view(B, 1, 1)
            s35 = 0.6 * s34 + 0.4 * s45
            osc_decay = F.relu((0.70 - dt_win) / 0.70) / (dt_win + 0.12)
            roll_decay = F.relu((0.32 - dt_win) / 0.32)
            e_osc = (
                2.6 * s34 * self.trig_osc34_125.view(1, 1, 125)
                + 2.0 * s45 * self.trig_osc45_125.view(1, 1, 125)
            ) * osc_decay
            e_roll = 0.75 * s35 * self.trig_roll345_125.view(1, 1, 125) * roll_decay
            osc_125[:, 2:] = (e_osc + e_roll) * seq3.unsqueeze(-1)

        return guard_25, osc_125

    def compute_trigram_physics(
        self,
        pos: torch.Tensor,
        midis: torch.Tensor,
        black: torch.Tensor,
        t_sec: torch.Tensor,
        slice_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        include_chord: bool = False,
        anatomy_vec: torch.Tensor | None = None,
        include_ulnar_osc: bool = False,
    ) -> torch.Tensor:
        """Compute exact 2nd-order 3-note Minimum-Jerk 3D MuJoCo wrist acceleration & scale kinematics.

        Returns `(B, T, 125, D)` where `D` is:
          - 7 (`include_chord=False, include_ulnar_osc=False`)
          - 8 (`include_chord=False, include_ulnar_osc=True`)
          - 10 (`include_chord=True, include_ulnar_osc=False`)
          - 11 (`include_chord=True, include_ulnar_osc=True`, appending `ulnar_osc_strain`)
        """
        B, T = pos.shape
        base_dim = CHORD_TRIGRAM_PHYS_DIM if include_chord else TRIGRAM_PHYS_DIM
        out_dim = base_dim + (1 if include_ulnar_osc else 0)
        out = pos.new_zeros((B, T, 125, out_dim))
        if T <= 2:
            return out

        v3 = valid_mask[:, 2:] & valid_mask[:, 1:-1] & valid_mask[:, :-2]
        # Only active on 3 sequential notes across distinct onset slices
        seq3 = (
            v3
            & (slice_ids[:, 2:] > slice_ids[:, 1:-1])
            & (slice_ids[:, 1:-1] > slice_ids[:, :-2])
        ).float()  # (B, T-2)

        # Look up exact 3D MuJoCo wrist offsets (white-key X & normalized depth Y) for all 5 fingers at t-2, t-1, t
        b_idx = (black > 0.5).long()  # (B, T)
        # single_wrist_rel: (5, 2, 4) -> transpose to (2, 5, 4) for fast lookup -> (B, T, 5)
        sw_x_tbl = (self.single_wrist_rel[:, :, 0] / (_REAL_WHITE_KEY_MM / 1000.0)).T.contiguous()  # (2, 5)
        sw_y_tbl = ((self.single_wrist_rel[:, :, 1] - 0.24) / 0.05).T.contiguous()                 # (2, 5)

        wx_abs = (pos * 0.5).unsqueeze(-1) + sw_x_tbl[b_idx]  # (B, T, 5) absolute wrist X per finger
        wy_n = sw_y_tbl[b_idx]                                 # (B, T, 5) wrist depth Y per finger

        wx0 = wx_abs[:, :-2][:, :, self.fa3_125]  # (B, T-2, 125)
        wx1 = wx_abs[:, 1:-1][:, :, self.fb3_125]
        wx2 = wx_abs[:, 2:][:, :, self.fc3_125]
        wy0 = wy_n[:, :-2][:, :, self.fa3_125]
        wy1 = wy_n[:, 1:-1][:, :, self.fb3_125]
        wy2 = wy_n[:, 2:][:, :, self.fc3_125]

        dt1 = (t_sec[:, 1:-1] - t_sec[:, :-2]).clamp_min(0.05).unsqueeze(-1)
        dt2 = (t_sec[:, 2:] - t_sec[:, 1:-1]).clamp_min(0.05).unsqueeze(-1)
        dt_avg = 0.5 * (dt1 + dt2)

        # 0: Spatial 3D wrist lateral acceleration |w2 - 2*w1 + w0|
        acc_x = (wx2 - 2.0 * wx1 + wx0).abs().clamp(0.0, 10.0) / 4.0
        # 1: Spatial 3D wrist depth acceleration (white/black bobbing)
        acc_y = (wy2 - 2.0 * wy1 + wy0).abs().clamp(0.0, 4.0) / 2.0
        # 2: Dynamic velocity-change wrist acceleration |v2 - v1| / (dt_avg + 0.1)
        v1 = (wx1 - wx0) / (dt1 + 0.08)
        v2 = (wx2 - wx1) / (dt2 + 0.08)
        dyn_acc = ((v2 - v1).abs() / (dt_avg + 0.12) / 30.0).clamp(0.0, 4.0)

        # Pitch contour relations across (t-2, t-1, t)
        dp1 = (pos[:, 1:-1] - pos[:, :-2]).unsqueeze(-1)
        dp2 = (pos[:, 2:] - pos[:, 1:-1]).unsqueeze(-1)
        m0, m1, m2 = midis[:, :-2].unsqueeze(-1), midis[:, 1:-1].unsqueeze(-1), midis[:, 2:].unsqueeze(-1)

        p_up = (dp1 > 0.1) & (dp2 > 0.1) & (dp1 <= 5.0) & (dp2 <= 5.0)
        p_dn = (dp1 < -0.1) & (dp2 < -0.1) & (dp1 >= -5.0) & (dp2 >= -5.0)
        p_mono = (p_up | p_dn).float()

        # 3: Smooth monotonic scale momentum (pitch & fingers strictly monotonic in same direction)
        smooth_scale = (
            p_up.float() * self.trig_mono_up_125.view(1, 1, 125)
            + p_dn.float() * self.trig_mono_dn_125.view(1, 1, 125)
        )
        # 4: Unphysical finger zigzag / bounce on a monotonic pitch run (e.g. 1-2-1 or 2-3-2)
        zigzag_pen = p_mono * (
            self.trig_zigzag_125.view(1, 1, 125) + 0.5 * self.trig_ac_eq_125.view(1, 1, 125)
        )
        # 5: Alberti / broken-chord return consistency (m2 == m0 != m1 -> returning to same key prefers same finger f2 == f0)
        is_alberti = ((m2 == m0) & (m1 != m0) & ((dt1 + dt2) < 1.2)).float()
        alberti_consist = is_alberti * self.trig_ac_eq_125.view(1, 1, 125)
        # 6: Fast 3-note repeated-note rotation (m0 == m1 == m2 fast -> prefers clean 3-2-1 / 4-3-2 finger rotation)
        is_rep3 = ((m0 == m1) & (m1 == m2) & (dt1 < 0.35) & (dt2 < 0.35)).float()
        rep3_rot = is_rep3 * self.trig_rep_rot_125.view(1, 1, 125)

        feat = torch.stack(
            [acc_x, acc_y, dyn_acc, smooth_scale, zigzag_pen, alberti_consist, rep3_rot],
            dim=-1,
        )
        out[:, 2:, :, :7] = feat * seq3[:, :, None, None]

        if include_chord:
            # Cross-chord & intra-chord 2nd-order wrist physics (unmasks k>=2 dyads & chord progressions!)
            c_in = (v3 & (slice_ids[:, 1:-1] == slice_ids[:, :-2]) & (slice_ids[:, 2:] > slice_ids[:, 1:-1])).float()
            c_out = (v3 & (slice_ids[:, 1:-1] > slice_ids[:, :-2]) & (slice_ids[:, 2:] == slice_ids[:, 1:-1])).float()
            ab_inc = self.trig_ab_inc_125.view(1, 1, 125)
            bc_inc = self.trig_bc_inc_125.view(1, 1, 125)

            # 7: Intra-chord wrist X coherence |wx_u - wx_v| for monotonic pairs in the chord half of the trigram
            coh_in = c_in.unsqueeze(-1) * ab_inc * ((wx1 - wx0).abs() / 4.0).clamp(0.0, 4.0)
            coh_out = c_out.unsqueeze(-1) * bc_inc * ((wx2 - wx1).abs() / 4.0).clamp(0.0, 4.0)
            chord_coh = coh_in + coh_out

            # 8: Cross-chord wrist center velocity |w_chord_center - w_neighbor| / (dt + 0.08)
            w_prev_mid = 0.5 * (wx0 + wx1)
            w_curr_mid = 0.5 * (wx1 + wx2)
            shift_in = c_in.unsqueeze(-1) * ab_inc * ((wx2 - w_prev_mid).abs() / (dt2 + 0.08) / 15.0).clamp(0.0, 4.0)
            shift_out = c_out.unsqueeze(-1) * bc_inc * ((w_curr_mid - wx0).abs() / (dt1 + 0.08) / 15.0).clamp(0.0, 4.0)
            chord_shift = shift_in + shift_out

            # 9: Stepwise chord-to-chord voice-line wrist smoothness (parallel 3rds/6ths/8ves: (t-2)->t)
            dp02 = (pos[:, 2:] - pos[:, :-2]).abs().unsqueeze(-1)
            is_step_voice = (dp02 <= 6.0).float()
            voice_smooth = (c_in.unsqueeze(-1) * ab_inc + c_out.unsqueeze(-1) * bc_inc) * is_step_voice * (
                (wx2 - wx0).abs() / 4.0
            ).clamp(0.0, 4.0)

            out[:, 2:, :, 7] = chord_coh
            out[:, 2:, :, 8] = chord_shift
            out[:, 2:, :, 9] = voice_smooth

        if include_ulnar_osc and anatomy_vec is not None:
            av = anatomy_vec.float()
            if av.ndim == 1:
                av = av.unsqueeze(0).expand(B, 3)
            s34 = (1.0 - av[:, 1].clamp(0.0, 1.0)).view(B, 1, 1)
            s45 = (1.0 - av[:, 2].clamp(0.0, 1.0)).view(B, 1, 1)
            s35 = 0.6 * s34 + 0.4 * s45
            dt_win = (t_sec[:, 2:] - t_sec[:, :-2]).clamp_min(0.05).unsqueeze(-1)
            osc_decay = F.relu((0.70 - dt_win) / 0.70) / (dt_win + 0.12)
            roll_decay = F.relu((0.32 - dt_win) / 0.32)
            ulnar_osc = (
                (
                    0.65 * s34 * self.trig_osc34_125.view(1, 1, 125)
                    + 0.50 * s45 * self.trig_osc45_125.view(1, 1, 125)
                )
                * osc_decay
                + 0.25 * s35 * self.trig_roll345_125.view(1, 1, 125) * roll_decay
            ).clamp(0.0, 6.0)
            out[:, 2:, :, base_dim] = ulnar_osc * seq3.unsqueeze(-1)

        return out

    def compute_slice_target_wrist_pose(
        self,
        pos: torch.Tensor,
        black: torch.Tensor,
        y: torch.Tensor,
        sl_idx: torch.Tensor,
        sl_pos: torch.Tensor,
        M: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute slice-shared D4-equivariant wrist target `(B, M, 2) = [delta_wx_wk, wy_norm]` and `sl_lbl_mask (B, M)`.

        Removes the dead `yaw=0` channel and aggregates absolute wrist X (`0.5*pos + sw_x`) across all
        labeled notes in each onset slice before subtracting slice center `0.5*sl_pos`.
        """
        B = pos.shape[0]
        lbl_f = (y > 0).float()
        f_idx = (y - 1).clamp(0, 4)
        b_idx = (black > 0.5).long()
        sw = self.single_wrist_rel[f_idx, b_idx]  # (B, T, 4)
        wx_abs = pos.float() * 0.5 + sw[..., 0].float() / (_REAL_WHITE_KEY_MM / 1000.0)
        wy_n = (sw[..., 1].float() - 0.24) / 0.05

        sl_cnt = pos.new_zeros((B, M), dtype=torch.float32)
        sl_wx = pos.new_zeros((B, M), dtype=torch.float32)
        sl_wy = pos.new_zeros((B, M), dtype=torch.float32)
        sl_cnt.scatter_add_(1, sl_idx, lbl_f)
        sl_wx.scatter_add_(1, sl_idx, wx_abs * lbl_f)
        sl_wy.scatter_add_(1, sl_idx, wy_n * lbl_f)

        has_lbl = sl_cnt > 0.5
        denom = sl_cnt.clamp_min(1.0)
        wx_mean = sl_wx / denom
        wy_mean = sl_wy / denom
        delta_wx = (wx_mean - sl_pos.float() * 0.5).clamp(-4.0, 4.0)
        wy_mean = wy_mean.clamp(-3.0, 3.0)
        return torch.stack([delta_wx, wy_mean], dim=-1), has_lbl

    def compute_wrist_finger_errors(
        self,
        w_x_abs_note: torch.Tensor,
        w_y_note: torch.Tensor,
        pos: torch.Tensor,
        black: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-note 5-finger kinematic misalignment `(err_x [B,T,5], err_y [B,T,5])` against planned wrist."""
        b_idx = (black > 0.5).long()
        sw_x_tbl = (self.single_wrist_rel[:, :, 0] / (_REAL_WHITE_KEY_MM / 1000.0)).T.contiguous()  # (2, 5)
        sw_y_tbl = ((self.single_wrist_rel[:, :, 1] - 0.24) / 0.05).T.contiguous()                 # (2, 5)
        expected_wx_rel = sw_x_tbl[b_idx]  # (B, T, 5): wrist_x - key_x for each finger
        expected_wy = sw_y_tbl[b_idx]      # (B, T, 5)
        actual_wx_rel = (w_x_abs_note.float() - pos.float() * 0.5).unsqueeze(-1)
        err_x = (actual_wx_rel - expected_wx_rel).abs().clamp(0.0, 6.0) / 2.0
        err_y = (w_y_note.float().unsqueeze(-1) - expected_wy).abs().clamp(0.0, 4.0) / 2.0
        return err_x, err_y

    def compute_target_wrist_pose(
        self,
        pos: torch.Tensor,
        black: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact MuJoCo 3D target wrist state `[wrist_x_offset_wk, wrist_y_norm, wrist_yaw]` for `y > 0`."""
        f_idx = (y - 1).clamp(0, 4)  # (B, T)
        b_idx = (black > 0.5).long()  # (B, T)
        # single_wrist_rel: (5, 2, 4) -> [wrist_x_rel_m, wrist_y_m, wrist_z_m, wrist_yaw_rad]
        sw = self.single_wrist_rel[f_idx, b_idx]  # (B, T, 4)
        # Wrist offset from current key in white-key units (~ -3..+3), centered Y (~240mm), and yaw
        wx_wk = sw[..., 0] / (_REAL_WHITE_KEY_MM / 1000.0)
        wy_n = (sw[..., 1] - 0.24) / 0.05
        wyaw = sw[..., 3] / 0.5
        return torch.stack([wx_wk, wy_n, wyaw], dim=-1)


class PhysicsPotentialLayer(nn.Module):
    """Context-Modulated Neural Physics Potential Injection for 25-dim / 125-dim CRF.

    At step 0, output weights are zero-initialized so the layer starts as an exact
    identity residual and smoothly learns context-dependent biomechanical weighting.
    """

    def __init__(self, d_model: int, hidden: int = 32, dropout: float = 0.15):
        super().__init__()
        self.h_norm = nn.LayerNorm(d_model)
        # Context-dependent FiLM modulation over the 18 transition & 8 unary physics channels
        self.trans_gate = nn.Linear(d_model, TRANS_PHYS_DIM)
        self.trans_mlp = nn.Sequential(
            nn.Linear(TRANS_PHYS_DIM, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        # Direct linear skip so strong monotone barriers (same_slice_viol, over_ceil) learn immediately
        self.trans_linear = nn.Linear(TRANS_PHYS_DIM, 1, bias=False)

        self.unary_gate = nn.Linear(d_model, UNARY_PHYS_DIM)
        self.unary_mlp = nn.Sequential(
            nn.Linear(UNARY_PHYS_DIM, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.unary_linear = nn.Linear(UNARY_PHYS_DIM, 1, bias=False)

        # Mild initialization so physics starts gentle and stabilizes early training
        nn.init.zeros_(self.trans_gate.weight)
        nn.init.zeros_(self.trans_gate.bias)
        nn.init.zeros_(self.trans_mlp[-1].weight)
        nn.init.zeros_(self.trans_mlp[-1].bias)
        nn.init.zeros_(self.trans_linear.weight)

        nn.init.zeros_(self.unary_gate.weight)
        nn.init.zeros_(self.unary_gate.bias)
        nn.init.zeros_(self.unary_mlp[-1].weight)
        nn.init.zeros_(self.unary_mlp[-1].bias)
        nn.init.zeros_(self.unary_linear.weight)

    def forward(
        self,
        h: torch.Tensor,
        phi_unary: torch.Tensor,
        phi_trans: torch.Tensor,
    ) -> torch.Tensor:
        """Return context-modulated 25-dim physics potential `(B, T, 25)`."""
        hn = self.h_norm(h)
        # Smooth positive context scale around 1.0: 0.5..2.0 via softplus/sigmoid
        g_t = 1.0 + 0.8 * torch.tanh(self.trans_gate(hn))  # (B, T, 18)
        mod_t = phi_trans.to(h.dtype) * g_t.unsqueeze(2)    # (B, T, 25, 18)
        pot_t = (self.trans_mlp(mod_t) + self.trans_linear(mod_t)).squeeze(-1)  # (B, T, 25)

        g_u = 1.0 + 0.8 * torch.tanh(self.unary_gate(hn))   # (B, T, 8)
        mod_u = phi_unary.to(h.dtype) * g_u.unsqueeze(2)    # (B, T, 5, 8)
        pot_u = (self.unary_mlp(mod_u) + self.unary_linear(mod_u)).squeeze(-1)  # (B, T, 5)

        # Add unary potential to destination finger dimension of the 5x5 matrix
        B, T, _ = pot_t.shape
        return (pot_t.view(B, T, 5, 5) + pot_u.view(B, T, 1, 5)).reshape(B, T, 25)


class TrigramPhysicsPotentialLayer(nn.Module):
    """Context-Modulated 2nd-Order Minimum-Jerk 3D Wrist Acceleration & Scale-Momentum Potential `(B, T, 125)`."""

    def __init__(self, d_model: int, hidden: int = 24, in_dim: int = TRIGRAM_PHYS_DIM):
        super().__init__()
        self.in_dim = int(in_dim)
        self.h_norm = nn.LayerNorm(d_model)
        self.gate = nn.Linear(d_model, self.in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.lin = nn.Linear(self.in_dim, 1, bias=False)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        nn.init.zeros_(self.lin.weight)

    def forward(self, h: torch.Tensor, phi_trig: torch.Tensor) -> torch.Tensor:
        hn = self.h_norm(h)
        g = 1.0 + 0.8 * torch.tanh(self.gate(hn))  # (B, T, 7)
        mod = phi_trig.to(h.dtype) * g.unsqueeze(2)  # (B, T, 125, 7)
        return (self.mlp(mod) + self.lin(mod)).squeeze(-1)  # (B, T, 125)


class WristTrajectoryHead(nn.Module):
    """Auxiliary continuous 3D MuJoCo wrist-pose head supervising smooth hand trajectories."""

    def __init__(self, d_model: int, dropout: float = 0.20):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 64),
            nn.SiLU(),
            nn.Linear(64, 3),  # [wrist_x_offset_wk, wrist_y_norm, wrist_yaw]
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)
