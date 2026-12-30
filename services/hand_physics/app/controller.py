"""Unified L2/L3 continuous key-manifold SQP inverse kinematics and MuJoCo impedance controller.

Architecture:
- L2 Continuous Contact Manifold: Every key (white L/T and black frustum) is modeled as a single
  continuous surface S_k over full longitudinal depth with a smooth C1 lateral envelope
  x_L(y) <= c_x <= x_R(y), initialized via Natural-Arch FK projection and guarded by native 3D
  `mujoco.mj_geomDistance` linear control-barrier inequalities.
- L3 Biomechanical Synergy & Force Balance: A unified 28x28 non-diagonal tendon-Laplacian precision
  matrix K_bio(u) = K_intra + K_inter + K_ulnar(u) couples intra-finger DIP-PIP ORL tendons,
  MCP-PIP arch covariance, and inter-finger harmonic abduction/flexion rays alongside anisotropic
  wrist sagittal admittance, coupled joint anti-torque norm, and Jacobian-transpose feedforward.
- Coupled 56-DoF Dual-Hand Manifold SQP: Simultaneously solves [dq_LH, dq_RH, dc_LH, dc_RH] with
  bilateral `mj_geomDistance(LH, RH) >= d_min` barriers so both hands maintain full key-bottom
  reachability without hardcoded Z-layer presets.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
import math
from typing import Mapping, Sequence

import mujoco
import numpy as np
from osqp import ext_builtin as _osqp_ext

from .protocol import (
    HAND_SIM_KEY_COUNT,
    HAND_SIM_MAX_MIDI,
    HAND_SIM_MIN_MIDI,
    M_HAND_JOINT_NAMES,
    M_HAND_PAD_RADIUS_MM,
    Hand,
    is_black_key,
    key_x_mm,
)

# Canonical anatomical X offsets of fingertips from wrist_tx at neutral rest (LH +, RH mirrored).
_FINGER_REST_X_OFFSET_M: dict[int, float] = {1: 0.068, 2: 0.022, 3: 0.001, 4: -0.019, 5: -0.038}

# Anatomical neutral abduction fan (rad, positive = ulnarward for f2..f5).
_ARCH_ABD_REST: dict[int, float] = {2: -0.06, 3: 0.00, 4: 0.07, 5: 0.16}

# Lateral aspect ratio of anisotropic f2..f5 phalanx colliders (matches L1 build_m_hand_blend.py).
_PHALANX_LATERAL_ASPECT: float = 0.84

# Fallback hinged key torque constants (used only when a caller invokes key_static_hold_force_n without KeyGeometry).
_FALLBACK_WHITE_BOTTOM_TORQUE_NM: float = 1.40 * (math.asin(0.010 / 0.175) + 0.015)
_FALLBACK_BLACK_BOTTOM_TORQUE_NM: float = 1.15 * (math.asin(0.008 / 0.135) + 0.015)

# Effective fingertip vertical compliance stiffness (N/m) for analytical overdrive computation.
_KEY_OVERDRIVE_KEFF_NM: float = 225.0

# Default PD gains matching public/assets/hands/hand-manifest.json
_BASE_KP_28 = np.array(
    [
        260.0, 260.0, 280.0, 28.0, 24.0, 24.0, 10.0, 10.0,
        11.0, 11.0, 8.0, 6.0,
        8.5, 9.0, 7.0, 5.0,
        8.5, 9.0, 7.0, 5.0,
        8.5, 9.0, 7.0, 5.0,
        8.5, 9.0, 7.0, 5.0,
    ],
    dtype=float,
)
_BASE_KD_28 = np.array(
    [
        32.0, 32.0, 34.0, 2.4, 2.0, 2.0, 0.8, 0.8,
        0.9, 0.9, 0.6, 0.45,
        0.65, 0.7, 0.5, 0.35,
        0.65, 0.7, 0.5, 0.35,
        0.65, 0.7, 0.5, 0.35,
        0.65, 0.7, 0.5, 0.35,
    ],
    dtype=float,
)

# Shared ulnar juncturae tendinum pair specifications (used by both energy & QP coupling).
# Tuple: (fa, fb, abd_a, abd_b, mcp_a, mcp_b, comf_base, comf_slope, max_base, max_slope,
#         w_soft, w_hard, w_a_down_b_up, w_b_down_a_up)
_ULNAR_PAIR_SPECS = (
    (3, 4, 16, 20, 17, 21, 0.24, 0.10, 0.44, 0.20, 2.2, 13.0, 4.5, 3.0),
    (4, 5, 20, 24, 21, 25, 0.28, 0.12, 0.50, 0.22, 1.6, 8.5, 2.2, 3.6),
)


@dataclass(slots=True)
class _RawCSC:
    """Zero-SciPy canonical CSC container accepted directly by osqp.ext_builtin.CSC."""

    shape: tuple[int, int]
    data: np.ndarray
    indices: np.ndarray
    indptr: np.ndarray
    nnz: int


_TRIU_CSC_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
_ZERO_3 = np.zeros(3, dtype=float)


def _block_diag_triu_to_csc(
    H_base: np.ndarray,
    slack_quads: Sequence[float] | np.ndarray,
    reg_eps: float = 1e-4,
) -> _RawCSC:
    """Zero-SciPy sparse upper-triangle CSC for block-diagonal [H_base + eps*I, diag(slack_quads + eps)].

    Eliminates O(n_base * n_slacks + n_slacks^2/2) explicit zeros from OSQP's P matrix (4-6x faster QDLDL!).
    """
    nb = H_base.shape[0]
    ns = len(slack_quads)
    n = nb + ns
    if nb <= 38:
        # Dense upper triangle on small base block (<= 38 vars) + purely diagonal slack columns.
        cached = _TRIU_CSC_CACHE.get(nb)
        if cached is None:
            rows_list = [np.arange(j + 1, dtype=np.int32) for j in range(nb)]
            cols_list = [np.full(j + 1, j, dtype=np.int32) for j in range(nb)]
            indptr_b = np.empty(nb + 1, dtype=np.int32)
            indptr_b[0] = 0
            pos = 0
            for j in range(nb):
                pos += j + 1
                indptr_b[j + 1] = pos
            r_idx = np.concatenate(rows_list)
            c_idx = np.concatenate(cols_list)
            diag_pos = np.flatnonzero(r_idx == c_idx)
            cached = (r_idx, c_idx, r_idx.copy(), indptr_b, diag_pos)
            _TRIU_CSC_CACHE[nb] = cached
        r_idx, c_idx, indices_b, indptr_b, diag_pos = cached
        nnz_b = int(indices_b.size)
        data = np.empty(nnz_b + ns, dtype=np.float64)
        data[:nnz_b] = H_base[r_idx, c_idx]
        if reg_eps != 0.0:
            data[diag_pos] += reg_eps
        indices = np.empty(nnz_b + ns, dtype=np.int32)
        indices[:nnz_b] = indices_b
        indptr = np.empty(n + 1, dtype=np.int32)
        indptr[: nb + 1] = indptr_b
        if ns > 0:
            data[nnz_b:] = np.asarray(slack_quads, dtype=np.float64) + reg_eps
            indices[nnz_b:] = np.arange(nb, n, dtype=np.int32)
            indptr[nb + 1 :] = nnz_b + np.arange(1, ns + 1, dtype=np.int32)
        return _RawCSC((n, n), data, indices, indptr, nnz_b + ns)

    # Larger sparse base blocks (e.g. 56-DoF dual-hand or 84-DoF collocation spline): drop explicit zeros in H_base.
    H_reg = H_base.copy()
    if reg_eps != 0.0:
        H_reg[np.diag_indices(nb)] += reg_eps
    triu_mask = np.triu(np.ones((nb, nb), dtype=bool))
    nz_mask = triu_mask & ((np.abs(H_reg) > 1e-12) | np.eye(nb, dtype=bool))
    # CSC requires column-major ordering; transpose mask to iterate (col, row) in ascending order.
    c_nz, r_nz = np.nonzero(nz_mask.T)
    nnz_b = int(r_nz.size)
    data = np.empty(nnz_b + ns, dtype=np.float64)
    data[:nnz_b] = H_reg[r_nz, c_nz]
    indices = np.empty(nnz_b + ns, dtype=np.int32)
    indices[:nnz_b] = r_nz.astype(np.int32)
    indptr = np.empty(n + 1, dtype=np.int32)
    indptr[0] = 0
    col_counts = np.bincount(c_nz, minlength=nb)
    np.cumsum(col_counts, out=indptr[1 : nb + 1])
    if ns > 0:
        data[nnz_b:] = np.asarray(slack_quads, dtype=np.float64) + reg_eps
        indices[nnz_b:] = np.arange(nb, n, dtype=np.int32)
        indptr[nb + 1 :] = nnz_b + np.arange(1, ns + 1, dtype=np.int32)
    return _RawCSC((n, n), data, indices, indptr, nnz_b + ns)


def _assemble_eye_ineq_csc(
    n_vars: int,
    n_rows: int,
    col_rows: list[list[int]],
    col_vals: list[list[float]],
) -> _RawCSC:
    """Build canonical int32 CSC [I_nvars; A_ineq] directly without SciPy overhead."""
    lengths = [len(r) for r in col_rows]
    indptr = np.empty(n_vars + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(lengths, dtype=np.int32, out=indptr[1:])
    nnz = int(indptr[n_vars])
    indices = np.fromiter(chain.from_iterable(col_rows), dtype=np.int32, count=nnz)
    data = np.fromiter(chain.from_iterable(col_vals), dtype=np.float64, count=nnz)
    return _RawCSC((n_rows, n_vars), data, indices, indptr, nnz)


def _make_osqp_settings(eps: float = 4e-5, max_iter: int = 200) -> object:
    st = _osqp_ext.OSQPSettings()
    _osqp_ext.osqp_set_default_settings(st)
    st.verbose = False
    st.eps_abs = eps
    st.eps_rel = eps
    st.max_iter = max_iter
    st.polishing = False
    st.scaling = 10
    return st


_OSQP_IK_SETTINGS = _make_osqp_settings(eps=4e-5, max_iter=200)
_OSQP_COLLOC_SETTINGS = _make_osqp_settings(eps=8e-5, max_iter=120)


def _solve_osqp_direct(
    P_csc: _RawCSC,
    q: np.ndarray,
    A_csc: _RawCSC,
    l: np.ndarray,
    u: np.ndarray,
    settings: object = _OSQP_IK_SETTINGS,
) -> np.ndarray | None:
    """Call osqp C++ ext_builtin.OSQPSolver directly (bitwise identical, 2.5-4x faster than wrapper)."""
    l_c = np.clip(l, -1e30, 1e30).astype(np.float64, copy=False)
    u_c = np.clip(u, -1e30, 1e30).astype(np.float64, copy=False)
    q_c = np.ascontiguousarray(q, dtype=np.float64)
    solver = _osqp_ext.OSQPSolver(
        _osqp_ext.CSC(P_csc),
        q_c,
        _osqp_ext.CSC(A_csc),
        l_c,
        u_c,
        A_csc.shape[0],
        P_csc.shape[0],
        settings,
    )
    solver.solve()
    x = solver.solution.x
    if x is None or not np.all(np.isfinite(x)):
        return None
    return np.asarray(x, dtype=np.float64)


def _critically_damped_gains() -> tuple[np.ndarray, np.ndarray]:
    kp = _BASE_KP_28.copy()
    kd = _BASE_KD_28.copy()
    kp[0:3] = [18000.0, 18000.0, 8200.0]
    kd[0:3] = [258.0, 258.0, 172.0]
    kp[3:6] = [52.0, 48.0, 72.0]
    kd[3:6] = [1.9, 1.7, 2.1]
    kp[6:8] = [20.0, 20.0]
    kd[6:8] = [0.42, 0.42]
    kp[8:28] = _BASE_KP_28[8:28] * 2.5
    kd[8:28] = _BASE_KD_28[8:28] * 0.64
    # Stiffen lateral finger abduction only so deceleration whip and tapered 13.3 deg black-key bevels never cause slide-off.
    for abd_i in (12, 16, 20, 24):
        kp[abd_i] *= 1.8
        kd[abd_i] *= 1.35
    kp[24:28] *= 1.20
    kd[24:28] = _BASE_KD_28[24:28] * 0.68
    kd[24] *= 1.35
    return kp, kd


_CRIT_KP, _CRIT_KD = _critically_damped_gains()

# Inverse-compliance diagonal weights for L3 joint anti-torque norm (finger joints 8..27).
_INV_KP_FINGERS = np.zeros(28, dtype=float)
_INV_KP_FINGERS[8:28] = 1.0 / np.maximum(_BASE_KP_28[8:28], 1.0)


def key_static_hold_force_n(
    is_black: bool,
    y_hinge_m: float,
    y_m: float,
    *,
    bottom_torque_nm: float | None = None,
) -> float:
    """Static downward normal force (N) needed to hold a hinged key at its bottom stop at y_m."""
    tau_max = (
        float(bottom_torque_nm)
        if bottom_torque_nm is not None
        else (_FALLBACK_BLACK_BOTTOM_TORQUE_NM if is_black else _FALLBACK_WHITE_BOTTOM_TORQUE_NM)
    )
    arm = max(0.055, float(y_hinge_m) - float(y_m))
    return tau_max / arm


@dataclass(frozen=True)
class HandRigIndices:
    """Resolved MuJoCo joint, DOF, actuator, limit, site, and collider geom indices for one hand."""

    hand: Hand
    qpos_idx: np.ndarray
    dof_idx: np.ndarray
    act_idx: np.ndarray
    q_lo: np.ndarray
    q_hi: np.ndarray
    ref_qpos: np.ndarray
    tip_site_ids: tuple[int, ...]
    distal_site_ids: tuple[int, ...]
    pp_body_ids: tuple[int, ...]
    wrist_site_id: int
    kp: np.ndarray
    kd: np.ndarray
    dp_geom_ids: tuple[tuple[int, ...], ...] = ()
    mp_geom_ids: tuple[int, ...] = ()
    pp_geom_ids: tuple[int, ...] = ()
    palm_geom_ids: tuple[int, ...] = ()
    all_geom_ids: tuple[int, ...] = ()
    qpos_slice: slice | np.ndarray = slice(0, 0)
    dof_slice: slice | np.ndarray = slice(0, 0)
    act_slice: slice | np.ndarray = slice(0, 0)


@dataclass(frozen=True)
class KeyGeometry:
    """Physical key surface envelope and hinge dynamics extracted directly from MJCF."""

    midi: int
    is_black: bool
    center_x_m: float
    y_hinge_m: float
    lever_m: float
    z_top_m: float
    travel_m: float
    x_min_m: float
    x_max_m: float
    y_min_m: float
    y_max_m: float
    bottom_torque_nm: float = _FALLBACK_WHITE_BOTTOM_TORQUE_NM
    rear_x_min_m: float | None = None
    rear_x_max_m: float | None = None
    rear_center_x_m: float | None = None
    rear_left_wall_m: float = 0.0
    rear_right_wall_m: float = 0.0
    rear_avail_radius_m: float = 0.0
    neighbor_black_x: tuple[tuple[float, float], ...] = ()
    neighbor_black_front_y_m: float = -0.1175
    geom_ids: tuple[int, ...] = ()
    top_x_min_m: float = 0.0
    top_x_max_m: float = 0.0
    neighbor_black_midis: tuple[int, ...] = ()


@dataclass(frozen=True)
class KeySurfaceRegion:
    """Continuous C1 L/T key surface manifold S_k in MuJoCo world coordinates (m)."""

    midi: int
    finger: int
    is_black: bool
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    x_pref: float
    y_pref: float
    z_top: float
    travel: float
    y_hinge: float
    lever_m: float
    pad_radius_m: float
    w_pref_x: float
    w_pref_y: float
    bottom_torque_nm: float = _FALLBACK_WHITE_BOTTOM_TORQUE_NM
    x_min_front: float = 0.0
    x_max_front: float = 0.0
    x_min_rear: float = 0.0
    x_max_rear: float = 0.0
    y_cut: float = -0.1175
    delta_y: float = 0.0025
    has_envelope: bool = False

    def lever_ratio(self, y_m: float) -> float:
        return max(0.35, min(1.0, (self.y_hinge - y_m) / self.lever_m))

    def contact_z(self, y_m: float) -> float:
        return self.z_top - self.travel * self.lever_ratio(y_m) + self.pad_radius_m

    def z_slope_y(self) -> float:
        return self.travel / self.lever_m

    def envelope_x(self, y_m: float) -> tuple[float, float, float, float]:
        """Return (x_L(y), x_R(y), dx_L/dy, dx_R/dy) for smooth C1 L/T lateral boundaries."""
        if not self.has_envelope:
            return self.x_min, self.x_max, 0.0, 0.0
        arg = max(-30.0, min(30.0, (y_m - self.y_cut) / self.delta_y))
        s = 1.0 / (1.0 + math.exp(-arg))
        ds = s * (1.0 - s) / self.delta_y
        x_l = (1.0 - s) * self.x_min_front + s * self.x_min_rear
        x_r = (1.0 - s) * self.x_max_front + s * self.x_max_rear
        dxl = ds * (self.x_min_rear - self.x_min_front)
        dxr = ds * (self.x_max_rear - self.x_max_front)
        if x_l > x_r:
            mid = 0.5 * (x_l + x_r)
            return mid, mid, 0.5 * (dxl + dxr), 0.5 * (dxl + dxr)
        return x_l, x_r, dxl, dxr

    def project_xy(self, x_m: float, y_m: float) -> tuple[float, float]:
        cy = float(np.clip(y_m, self.y_min, self.y_max))
        x_l, x_r, _, _ = self.envelope_x(cy)
        return float(np.clip(x_m, x_l, x_r)), cy


@dataclass(frozen=True)
class IKSolveOptions:
    """Bundled configuration for single-hand and dual-hand manifold SQP solves."""

    q_init: np.ndarray | None = None
    c_init: Mapping[int, np.ndarray] | None = None
    lock_wrist: np.ndarray | None = None
    lock_wrist_xy_weight: float = 80.0
    lock_wrist_z_weight: float = 22.0
    wrist_prior: np.ndarray | None = None
    wrist_prior_xy_weight: float = 10.0
    wrist_z_prior: tuple[float, float] | None = None
    max_iters: int = 14
    tip_weights: Mapping[int, float] | None = None
    q_anchor: np.ndarray | None = None
    q_anchor_weights: np.ndarray | None = None
    ulnar_flex: tuple[float, float] | None = None
    other_hand_qpos: np.ndarray | None = None
    interhand_min_dist_m: float = 0.008


@dataclass(frozen=True)
class PianoRigIndex:
    """Index of both M-hand rigs and all 88 hinged piano keys in the MuJoCo model."""

    hands: Mapping[Hand, HandRigIndices]
    key_qpos_adr: np.ndarray
    key_lever_mm: np.ndarray
    key_geom_to_midi: dict[int, int]
    dp_geom_to_hand_finger: dict[int, tuple[Hand, int]]
    geom_to_hand: dict[int, Hand]
    key_geoms: tuple[KeyGeometry, ...]
    fallboard_geom_id: int = -1

    @classmethod
    def from_model(cls, model: mujoco.MjModel) -> PianoRigIndex:
        hands: dict[Hand, HandRigIndices] = {}
        dp_geom_to_hand_finger: dict[int, tuple[Hand, int]] = {}
        geom_to_hand: dict[int, Hand] = {}

        for hand in ("LH", "RH"):
            prefix = "lh" if hand == "LH" else "rh"
            qpos_idx = np.zeros(len(M_HAND_JOINT_NAMES), dtype=int)
            dof_idx = np.zeros(len(M_HAND_JOINT_NAMES), dtype=int)
            act_idx = np.zeros(len(M_HAND_JOINT_NAMES), dtype=int)
            q_lo = np.zeros(len(M_HAND_JOINT_NAMES), dtype=float)
            q_hi = np.zeros(len(M_HAND_JOINT_NAMES), dtype=float)
            ref_qpos = np.zeros(len(M_HAND_JOINT_NAMES), dtype=float)

            for i, jname in enumerate(M_HAND_JOINT_NAMES):
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_{jname}")
                aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{prefix}_{jname}")
                if jid < 0 or aid < 0:
                    raise RuntimeError(f"Missing joint/actuator for {prefix}_{jname}")
                qpos_idx[i] = int(model.jnt_qposadr[jid])
                dof_idx[i] = int(model.jnt_dofadr[jid])
                act_idx[i] = int(aid)
                q_lo[i] = float(model.jnt_range[jid, 0])
                q_hi[i] = float(model.jnt_range[jid, 1])
                ref_qpos[i] = float(model.qpos0[qpos_idx[i]])

            tip_sites = tuple(
                int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_f{f}_tip"))
                for f in range(1, 6)
            )
            distal_sites = tuple(
                int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_f{f}_distal"))
                for f in range(1, 6)
            )
            if any(s < 0 for s in tip_sites) or any(s < 0 for s in distal_sites):
                raise RuntimeError(f"Missing tip/distal site for {prefix}")
            pp_bodies = tuple(
                int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_f{f}_pp"))
                for f in range(1, 6)
            )
            wrist_site = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_wrist_site"))

            dp_geoms: list[tuple[int, ...]] = []
            mp_geoms: list[int] = []
            pp_geoms: list[int] = []
            for f in range(1, 6):
                fg_ids: list[int] = []
                for suf in ("dp_col", "dp_shaft"):
                    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}_f{f}_{suf}")
                    if gid >= 0:
                        dp_geom_to_hand_finger[int(gid)] = (hand, f)
                        fg_ids.append(int(gid))
                dp_geoms.append(tuple(fg_ids))
                mg = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}_f{f}_mp_col")
                mp_geoms.append(int(mg) if mg >= 0 else -1)
                pg = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}_f{f}_pp_col")
                pp_geoms.append(int(pg) if pg >= 0 else -1)

            palm_geoms: list[int] = []
            all_geoms: list[int] = []
            for gid in range(model.ngeom):
                gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                if gname.startswith(f"{prefix}_"):
                    geom_to_hand[gid] = hand
                    if int(model.geom_contype[gid]) > 0 or int(model.geom_conaffinity[gid]) > 0:
                        all_geoms.append(gid)
                        if "palm" in gname or "metacarpal" in gname or "forearm" in gname or "wrist" in gname:
                            palm_geoms.append(gid)

            def _to_slice_or_arr(arr: np.ndarray) -> slice | np.ndarray:
                if arr.size > 0 and int(arr[-1] - arr[0]) == arr.size - 1 and bool(np.all(np.diff(arr) == 1)):
                    return slice(int(arr[0]), int(arr[-1]) + 1)
                return arr

            hands[hand] = HandRigIndices(
                hand=hand, qpos_idx=qpos_idx, dof_idx=dof_idx, act_idx=act_idx,
                q_lo=q_lo, q_hi=q_hi, ref_qpos=ref_qpos, tip_site_ids=tip_sites,
                distal_site_ids=tuple(distal_sites), pp_body_ids=pp_bodies, wrist_site_id=wrist_site,
                kp=_CRIT_KP.copy(), kd=_CRIT_KD.copy(), dp_geom_ids=tuple(dp_geoms),
                mp_geom_ids=tuple(mp_geoms), pp_geom_ids=tuple(pp_geoms), palm_geom_ids=tuple(palm_geoms),
                all_geom_ids=tuple(all_geoms), qpos_slice=_to_slice_or_arr(qpos_idx),
                dof_slice=_to_slice_or_arr(dof_idx), act_slice=_to_slice_or_arr(act_idx),
            )

        key_qpos = np.zeros(HAND_SIM_KEY_COUNT, dtype=int)
        key_lever = np.zeros(HAND_SIM_KEY_COUNT, dtype=float)
        key_geom_to_midi: dict[int, int] = {}
        key_gids_by_midi: dict[int, list[int]] = {m: [] for m in range(HAND_SIM_MIN_MIDI, HAND_SIM_MAX_MIDI + 1)}

        d_ref = mujoco.MjData(model)
        mujoco.mj_forward(model, d_ref)

        for gid in range(model.ngeom):
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith("key_"):
                parts = gname.split("_")
                if len(parts) >= 3 and parts[1].isdigit():
                    m_id = int(parts[1])
                    key_geom_to_midi[gid] = m_id
                    if m_id in key_gids_by_midi:
                        key_gids_by_midi[m_id].append(gid)

        raw_geoms: list[KeyGeometry] = []
        for idx, midi in enumerate(range(HAND_SIM_MIN_MIDI, HAND_SIM_MAX_MIDI + 1)):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"key_{midi}_hinge")
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"key_{midi}")
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"key_{midi}_front")
            if jid < 0 or bid < 0 or sid < 0:
                raise RuntimeError(f"Missing key joint/body/site for MIDI {midi}")
            key_qpos[idx] = int(model.jnt_qposadr[jid])
            lever_mm = float(abs(d_ref.xpos[bid, 1] - d_ref.site_xpos[sid, 1]) * 1000.0)
            lever_m = lever_mm / 1000.0
            key_lever[idx] = lever_mm
            is_b = is_black_key(midi)
            travel_m = 0.008 if is_b else 0.010
            stiff_nm = float(model.jnt_stiffness[jid])
            springref_rad = float(model.qpos_spring[key_qpos[idx]])
            bottom_torque_nm = stiff_nm * (math.asin(min(0.99, travel_m / max(0.05, lever_m))) - springref_rad)
            center_x_m = key_x_mm(midi) / 1000.0
            y_hinge_m = float(d_ref.xpos[bid, 1])
            k_gids = key_gids_by_midi[midi]

            if is_b:
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"key_{midi}_geom")
                gp = d_ref.geom_xpos[gid]
                if int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                    mesh_id = int(model.geom_dataid[gid])
                    v_adr = int(model.mesh_vertadr[mesh_id])
                    v_num = int(model.mesh_vertnum[mesh_id])
                    verts = model.mesh_vert[v_adr : v_adr + v_num]
                    rot = d_ref.geom_xmat[gid].reshape(3, 3)
                    w_verts = verts @ rot.T + gp
                    z_top_m = float(np.max(w_verts[:, 2]))
                    x_min_m, x_max_m = float(np.min(w_verts[:, 0])), float(np.max(w_verts[:, 0]))
                    y_min_m, y_max_m = float(np.min(w_verts[:, 1])), float(np.max(w_verts[:, 1]))
                    top_mask = w_verts[:, 2] >= (z_top_m - 1e-4)
                    top_x_min = float(np.min(w_verts[top_mask, 0]))
                    top_x_max = float(np.max(w_verts[top_mask, 0]))
                else:
                    gs = model.geom_size[gid]
                    z_top_m = float(gp[2] + gs[2])
                    x_min_m, x_max_m = float(gp[0] - gs[0]), float(gp[0] + gs[0])
                    y_min_m, y_max_m = float(gp[1] - gs[1]), float(gp[1] + gs[1])
                    top_x_min, top_x_max = x_min_m, x_max_m
                raw_geoms.append(
                    KeyGeometry(
                        midi=midi, is_black=True, center_x_m=center_x_m, y_hinge_m=y_hinge_m,
                        lever_m=lever_m, z_top_m=z_top_m, travel_m=travel_m,
                        x_min_m=x_min_m, x_max_m=x_max_m, y_min_m=y_min_m, y_max_m=y_max_m,
                        bottom_torque_nm=bottom_torque_nm, geom_ids=tuple(k_gids),
                        top_x_min_m=top_x_min, top_x_max_m=top_x_max,
                    )
                )
            else:
                fgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"key_{midi}_front_geom")
                rgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"key_{midi}_rear_geom")
                fgp, fgs = d_ref.geom_xpos[fgid], model.geom_size[fgid]
                rear_x_min = rear_x_max = None
                if rgid >= 0:
                    rgp, rgs = d_ref.geom_xpos[rgid], model.geom_size[rgid]
                    rear_x_min, rear_x_max = float(rgp[0] - rgs[0]), float(rgp[0] + rgs[0])
                raw_geoms.append(
                    KeyGeometry(
                        midi=midi, is_black=False, center_x_m=center_x_m, y_hinge_m=y_hinge_m,
                        lever_m=lever_m, z_top_m=float(fgp[2] + fgs[2]), travel_m=travel_m,
                        x_min_m=float(fgp[0] - fgs[0]), x_max_m=float(fgp[0] + fgs[0]),
                        y_min_m=float(fgp[1] - fgs[1]), y_max_m=float(fgp[1] + fgs[1]),
                        bottom_torque_nm=bottom_torque_nm, rear_x_min_m=rear_x_min, rear_x_max_m=rear_x_max,
                        geom_ids=tuple(k_gids), top_x_min_m=float(fgp[0] - fgs[0]), top_x_max_m=float(fgp[0] + fgs[0]),
                    )
                )

        key_geoms_list: list[KeyGeometry] = []
        for idx, kg in enumerate(raw_geoms):
            if kg.is_black:
                key_geoms_list.append(kg)
                continue
            nb_boxes: list[tuple[float, float]] = []
            nb_midis: list[int] = []
            nb_front_y = -0.1175
            for nb_idx in (idx - 1, idx + 1):
                if 0 <= nb_idx < len(raw_geoms) and raw_geoms[nb_idx].is_black:
                    nb_kg = raw_geoms[nb_idx]
                    nb_boxes.append((nb_kg.top_x_min_m, nb_kg.top_x_max_m))
                    nb_midis.append(nb_kg.midi)
                    nb_front_y = min(nb_front_y, nb_kg.y_min_m)
            rear_cx = None
            rear_avail_r = l_wall = r_wall = 0.0
            if kg.rear_x_min_m is not None and kg.rear_x_max_m is not None:
                rear_cx = 0.5 * (kg.rear_x_min_m + kg.rear_x_max_m)
                if idx > 0 and raw_geoms[idx - 1].is_black:
                    l_nb = raw_geoms[idx - 1]
                    l_wall = 0.5 * (l_nb.x_max_m + l_nb.top_x_max_m)
                else:
                    l_wall = kg.rear_x_min_m - 0.008
                if idx + 1 < len(raw_geoms) and raw_geoms[idx + 1].is_black:
                    r_nb = raw_geoms[idx + 1]
                    r_wall = 0.5 * (r_nb.x_min_m + r_nb.top_x_min_m)
                else:
                    r_wall = kg.rear_x_max_m + 0.008
                rear_avail_r = max(0.0, min(rear_cx - l_wall, r_wall - rear_cx))
            key_geoms_list.append(
                KeyGeometry(
                    midi=kg.midi, is_black=False, center_x_m=kg.center_x_m, y_hinge_m=kg.y_hinge_m,
                    lever_m=kg.lever_m, z_top_m=kg.z_top_m, travel_m=kg.travel_m,
                    x_min_m=kg.x_min_m, x_max_m=kg.x_max_m, y_min_m=kg.y_min_m, y_max_m=kg.y_max_m,
                    bottom_torque_nm=kg.bottom_torque_nm, rear_x_min_m=kg.rear_x_min_m,
                    rear_x_max_m=kg.rear_x_max_m, rear_center_x_m=rear_cx,
                    rear_left_wall_m=l_wall, rear_right_wall_m=r_wall, rear_avail_radius_m=rear_avail_r,
                    neighbor_black_x=tuple(nb_boxes), neighbor_black_front_y_m=nb_front_y,
                    geom_ids=kg.geom_ids, top_x_min_m=kg.top_x_min_m, top_x_max_m=kg.top_x_max_m,
                    neighbor_black_midis=tuple(nb_midis),
                )
            )

        fallboard_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fallboard"))
        return cls(
            hands=hands, key_qpos_adr=key_qpos, key_lever_mm=key_lever,
            key_geom_to_midi=key_geom_to_midi, dp_geom_to_hand_finger=dp_geom_to_hand_finger,
            geom_to_hand=geom_to_hand, key_geoms=tuple(key_geoms_list),
            fallboard_geom_id=fallboard_gid,
        )


def make_resting_qpos(rig: HandRigIndices, wrist_tx_override: float | None = None) -> np.ndarray:
    """High, collision-free resting hover posture above all white and black keys."""
    q = rig.ref_qpos.copy()
    if wrist_tx_override is not None:
        q[0] = wrist_tx_override
    q[1] = 0.240
    q[2] = 0.095
    q[3:6] = [0.0, 0.08, 0.0]
    q[6:12] = [0.06, 0.08, -0.22, -0.32, 0.12, 0.10]
    for f_i, base in enumerate((12, 16, 20, 24), start=2):
        q[base : base + 4] = [_ARCH_ABD_REST[f_i], 0.12, 0.42, 0.26]
    return np.clip(q, rig.q_lo, rig.q_hi)


def make_natural_arch_qpos(rig: HandRigIndices) -> np.ndarray:
    """Canonical natural arched hand posture q_arch (ORL dip=0.62*pip, soft palmar arch)."""
    q = rig.ref_qpos.copy()
    q[1] = 0.235
    q[2] = 0.058
    q[3:6] = [0.0, 0.12, 0.0]
    q[6:12] = [0.06, 0.08, 0.12, 0.24, 0.22, 0.22]
    for f_i, base in enumerate((12, 16, 20, 24), start=2):
        q[base : base + 4] = [_ARCH_ABD_REST[f_i], 0.34, 0.68, 0.42]
    return np.clip(q, rig.q_lo, rig.q_hi)


def _build_key_surface_region(
    hand: Hand,
    kg: KeyGeometry,
    finger: int,
    *,
    x_offset: float = 0.0,
    y_offset_svg: float = 0.0,
    tight_box: bool = False,
) -> KeySurfaceRegion:
    """Build unified continuous C1 L/T key surface manifold S_k directly from MJCF geometry."""
    r_z = M_HAND_PAD_RADIUS_MM[finger] / 1000.0
    r_lat = r_z * (_PHALANX_LATERAL_ASPECT if finger >= 2 else 1.0)

    if kg.is_black:
        half_x = 0.0010
        x_l_f = x_l_r = kg.center_x_m - half_x
        x_r_f = x_r_r = kg.center_x_m + half_x
        y_lo, y_hi = kg.y_min_m + 0.0120, -0.035
        x_pref, y_pref, w_pref_x, w_pref_y, has_env = kg.center_x_m, -0.096, 900.0, 1.50, False
    else:
        half_x_front = min(0.0022, max(0.0014, 0.0114 - r_lat - 0.0024))
        if finger == 1:
            x_l_f, x_r_f = (kg.center_x_m - 0.0006, kg.center_x_m + 0.0022) if hand == "RH" else (kg.center_x_m - 0.0022, kg.center_x_m + 0.0006)
        else:
            x_l_f, x_r_f = kg.center_x_m - half_x_front, kg.center_x_m + half_x_front
        if kg.rear_x_min_m is not None and kg.rear_x_max_m is not None and kg.rear_center_x_m is not None:
            rear_cx = kg.rear_center_x_m
            has_left_black = kg.rear_left_wall_m > kg.rear_x_min_m - 0.005
            has_right_black = kg.rear_right_wall_m < kg.rear_x_max_m + 0.005
            blk_wall_clr = 0.0008 if (has_left_black and has_right_black) else 0.0022
            x_l_r = (kg.rear_left_wall_m + blk_wall_clr + r_lat) if has_left_black else (kg.rear_x_min_m + r_lat + 0.0012)
            x_r_r = (kg.rear_right_wall_m - blk_wall_clr - r_lat) if has_right_black else (kg.rear_x_max_m - r_lat - 0.0012)
            if x_l_r > x_r_r:
                x_l_r, x_r_r = rear_cx - 0.0001, rear_cx + 0.0001
        else:
            x_l_r, x_r_r = x_l_f, x_r_f
        y_lo = kg.y_min_m + 0.0040
        y_hi = -0.118 if (finger == 1 and kg.neighbor_black_x) else -0.035
        x_pref = kg.center_x_m
        y_pref = -0.151 if finger == 1 else (-0.147 if finger == 5 else -0.138)
        w_pref_x, w_pref_y = 120.0, (14.00 if finger == 1 else (178.00 if finger == 5 else 30.00))
        has_env = (abs(x_l_r - x_l_f) > 1e-5 or abs(x_r_r - x_r_f) > 1e-5) and (y_hi > kg.neighbor_black_front_y_m - r_z - 0.005)

    if x_offset != 0.0 or tight_box:
        x_pref = float(np.clip(x_pref + x_offset, kg.x_min_m + 0.001, kg.x_max_m - 0.001))
        tol_x = 0.0010 if tight_box else 0.0014
        x_l_f = max(kg.x_min_m + 0.001, x_pref - tol_x)
        x_r_f = min(kg.x_max_m - 0.001, x_pref + tol_x)
        x_l_r, x_r_r = x_l_f, x_r_f
        has_env = False
    if y_offset_svg != 0.0 or tight_box:
        y_pref = float(np.clip(y_pref - y_offset_svg, -0.155, -0.055))
        tol_y = 0.0018 if tight_box else 0.0026
        y_lo = max(-0.155, y_pref - tol_y)
        y_hi = min(-0.055, y_pref + tol_y)
        has_env = False

    x_min_all, x_max_all = min(x_l_f, x_l_r), max(x_r_f, x_r_r)
    y_pref = float(np.clip(y_pref, y_lo, y_hi))
    x_pref = float(np.clip(x_pref, x_l_f, x_r_f))
    return KeySurfaceRegion(
        midi=kg.midi, finger=finger, is_black=kg.is_black,
        x_min=x_min_all, x_max=x_max_all, y_min=y_lo, y_max=y_hi,
        x_pref=x_pref, y_pref=y_pref, z_top=kg.z_top_m, travel=kg.travel_m,
        y_hinge=kg.y_hinge_m, lever_m=kg.lever_m, pad_radius_m=r_z,
        w_pref_x=w_pref_x, w_pref_y=w_pref_y, bottom_torque_nm=kg.bottom_torque_nm,
        x_min_front=x_l_f, x_max_front=x_r_f, x_min_rear=x_l_r, x_max_rear=x_r_r,
        y_cut=kg.neighbor_black_front_y_m - r_z, delta_y=0.0025, has_envelope=has_env,
    )


def normalize_ulnar_flex(ulnar_flex: tuple[float, float] | None) -> tuple[float, float] | None:
    """Return clamped `(flex34, flex45)` or `None` when standard (`>= 1.0 - 1e-6`)."""
    if ulnar_flex is None:
        return None
    f34 = max(0.0, min(1.0, float(ulnar_flex[0])))
    f45 = max(0.0, min(1.0, float(ulnar_flex[1])))
    if f34 >= 1.0 - 1e-6 and f45 >= 1.0 - 1e-6:
        return None
    return (f34, f45)


def compute_ulnar_tendon_energy(
    q: np.ndarray,
    ulnar_flex: tuple[float, float] | None,
    *,
    active_fingers: set[int] | frozenset[int] | None = None,
) -> float:
    """Scalar biomechanical strain energy from ulnar juncturae tendinum coupling on 28-DoF pose `q`."""
    norm = normalize_ulnar_flex(ulnar_flex)
    if norm is None:
        return 0.0
    stiff_map = {3: 1.0 - norm[0], 4: 1.0 - norm[1]}
    stiff35 = 0.6 * stiff_map[3] + 0.4 * stiff_map[4]
    energy = 0.0

    for fa, fb, abd_a, abd_b, mcp_a, mcp_b, cb, cs, mb, ms, ws, wh, w_ab, w_ba in _ULNAR_PAIR_SPECS:
        stiff = stiff_map[fa]
        if stiff <= 1e-6:
            continue
        both_active = (active_fingers is None) or (fa in active_fingers and fb in active_fingers)
        any_active = (active_fingers is None) or (fa in active_fingers or fb in active_fingers)
        d_abd = float(q[abd_b] - q[abd_a])
        splay_comf = max(0.14, cb - cs * stiff)
        splay_max = max(0.24, mb - ms * stiff)
        pair_scale = 1.0 if both_active else 0.35
        if d_abd > splay_comf:
            energy += 0.5 * ws * stiff * pair_scale * (d_abd - splay_comf) ** 2
        if d_abd > splay_max:
            energy += 0.5 * wh * stiff * pair_scale * (d_abd - splay_max) ** 2
        if both_active and d_abd < -0.18:
            energy += 0.5 * 8.0 * stiff * (d_abd + 0.18) ** 2
        if any_active:
            deadzone = max(0.24, 0.46 - 0.20 * stiff) if both_active else (
                max(0.18, 0.40 - 0.22 * stiff) if fa == 3 else max(0.30, 0.54 - 0.24 * stiff)
            )
            c_scale = 1.0 if both_active else (0.55 if fa == 3 else 0.30)
            diff_ab = float(q[mcp_a] - q[mcp_b])
            if diff_ab > deadzone:
                energy += 0.5 * w_ab * stiff * c_scale * (diff_ab - deadzone) ** 2
            elif -diff_ab > deadzone:
                energy += 0.5 * w_ba * stiff * c_scale * ((-diff_ab) - deadzone) ** 2

    if stiff35 > 1e-6 and (active_fingers is None or (3 in active_fingers and 5 in active_fingers)):
        d_abd35 = float(q[24] - q[16])
        splay35_max = max(0.42, 0.76 - 0.30 * stiff35)
        if d_abd35 > splay35_max:
            energy += 0.5 * 8.0 * stiff35 * (d_abd35 - splay35_max) ** 2
    return float(energy)


def build_biomechanical_precision_matrix(
    active_set: set[int] | frozenset[int],
    rig: HandRigIndices,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the 28x28 non-diagonal tendon-Laplacian precision matrix K_bio = K_intra + K_inter."""
    q_arch = make_natural_arch_qpos(rig)
    K = np.zeros((28, 28), dtype=float)

    # 1. Wrist & palmar arch baseline (anisotropic sagittal wrist_ty admittance; K[2,2] scaled in m^2)
    K[0, 0], K[1, 1], K[2, 2] = 0.005, 0.012, 120.0
    K[3, 3], K[4, 4], K[5, 5] = 0.42, 1.15, 2.20
    K[6, 6], K[7, 7] = 0.025, 0.025

    # 2. Thumb f1
    if 1 in active_set:
        K[8, 8], K[9, 9], K[10, 10], K[11, 11] = 0.010, 0.020, 0.025, 0.025
    else:
        q_arch[8:12] = [-0.22, -0.30, 0.12, 0.10]
        K[8, 8], K[9, 9], K[10, 10], K[11, 11] = 0.20, 0.45, 0.15, 0.15

    # 3. Intra-finger K_intra for rays f2..f5 (ORL DIP-PIP coupling + MCP-PIP arch covariance)
    for f in (2, 3, 4, 5):
        b = 12 + (f - 2) * 4
        i_abd, i_mcp, i_pip, i_dip = b, b + 1, b + 2, b + 3
        is_act = f in active_set
        if is_act:
            q_arch[i_abd : i_dip + 1] = [_ARCH_ABD_REST[f], 0.42, 0.68, 0.42]
            K[i_abd, i_abd], K[i_mcp, i_mcp], K[i_pip, i_pip], K[i_dip, i_dip] = 0.06, 0.22, 0.14, 0.16
            k_orl, k_arch, k_sum = 14.0, 1.6, 0.55
        else:
            q_arch[i_abd : i_dip + 1] = [_ARCH_ABD_REST[f], 0.08, 0.44, 0.27]
            K[i_abd, i_abd], K[i_mcp, i_mcp], K[i_pip, i_pip], K[i_dip, i_dip] = 0.55, 1.10, 0.85, 0.70
            k_orl, k_arch, k_sum = 18.0, 1.2, 0.0

        # ORL tendon: k_orl * (dip - 0.62 * pip)^2
        K[i_dip, i_dip] += k_orl
        K[i_pip, i_pip] += k_orl * (0.62 * 0.62)
        K[i_dip, i_pip] -= k_orl * 0.62
        K[i_pip, i_dip] -= k_orl * 0.62
        # MCP-PIP arch: k_arch * (pip - 0.75 * mcp)^2
        K[i_pip, i_pip] += k_arch
        K[i_mcp, i_mcp] += k_arch * (0.75 * 0.75)
        K[i_pip, i_mcp] -= k_arch * 0.75
        K[i_mcp, i_pip] -= k_arch * 0.75
        if k_sum > 0.0:
            K[i_mcp, i_mcp] += k_sum
            K[i_pip, i_pip] += k_sum
            K[i_mcp, i_pip] += k_sum
            K[i_pip, i_mcp] += k_sum

    # 4. Inter-finger harmonic Laplacian K_inter across adjacent rays (2-3, 3-4, 4-5)
    for fa, fb, w_mcp, w_pip, w_abd in ((2, 3, 0.28, 0.22, 0.35), (3, 4, 0.55, 0.45, 0.50), (4, 5, 0.42, 0.34, 0.40)):
        ba, bb = 12 + (fa - 2) * 4, 12 + (fb - 2) * 4
        pair_scale = 0.20 if (fa in active_set and fb in active_set) else 1.0
        for off, w0 in ((0, w_abd), (1, w_mcp), (2, w_pip)):
            w = w0 * pair_scale
            ia, ib = ba + off, bb + off
            K[ia, ia] += w
            K[ib, ib] += w
            K[ia, ib] -= w
            K[ib, ia] -= w

    return K, q_arch


class HandIKSolver:
    """Unified L2/L3 continuous manifold SQP IK solver (28-DoF single-hand & 56-DoF dual-hand)."""

    def __init__(self, model: mujoco.MjModel, rig_index: PianoRigIndex) -> None:
        self.model = model
        self.rig_index = rig_index
        self.d_ik = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv), dtype=float)
        self._jacp_b = np.zeros((3, model.nv), dtype=float)
        self._fromto = np.zeros(6, dtype=float)
        self._n_out = np.zeros(3, dtype=float)
        self._p1 = np.zeros(3, dtype=float)
        self._p2 = np.zeros(3, dtype=float)

        # Precompute natural-arch fingertip offsets (tip_world - wrist_world) for FK projection seeding.
        self._arch_tip_offsets: dict[Hand, dict[int, np.ndarray]] = {}
        d_seed = mujoco.MjData(model)
        for hand in ("LH", "RH"):
            rig = rig_index.hands[hand]
            mujoco.mj_resetData(model, d_seed)
            d_seed.qpos[rig.qpos_idx] = make_natural_arch_qpos(rig)
            mujoco.mj_kinematics(model, d_seed)
            w_pos = d_seed.site_xpos[rig.wrist_site_id].copy()
            self._arch_tip_offsets[hand] = {
                f: d_seed.site_xpos[rig.tip_site_ids[f - 1]].copy() - w_pos for f in range(1, 6)
            }

        self._all_key_entries: tuple[tuple[int, bool, float, float, tuple[int, ...]], ...] = tuple(
            (kg.midi, kg.is_black, kg.center_x_m, kg.z_top_m, kg.geom_ids)
            for kg in rig_index.key_geoms
            if kg.geom_ids
        )
        self._cache: dict[tuple[object, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._k_bio_cache: dict[tuple[Hand, frozenset[int]], tuple[np.ndarray, np.ndarray]] = {}

    def build_key_regions(
        self,
        hand: Hand,
        notes: list[tuple[int, int]],
        *,
        finger_x_offsets: Mapping[int, float] | None = None,
        finger_y_offsets: Mapping[int, float] | None = None,
    ) -> tuple[dict[int, KeySurfaceRegion], bool]:
        """Build continuous C1 L/T key-surface manifolds for active (finger, midi) notes."""
        has_black = any(is_black_key(midi) for _, midi in notes)
        same_key_bridge = len({m for _, m in notes}) < len(notes)
        regions: dict[int, KeySurfaceRegion] = {}
        for f, midi in notes:
            kg = self.rig_index.key_geoms[midi - HAND_SIM_MIN_MIDI]
            x_off = float(finger_x_offsets[f]) if (finger_x_offsets and f in finger_x_offsets) else 0.0
            y_off = float(finger_y_offsets[f]) if (finger_y_offsets and f in finger_y_offsets) else 0.0
            regions[f] = _build_key_surface_region(
                hand, kg, f, x_offset=x_off, y_offset_svg=y_off, tight_box=same_key_bridge,
            )
        return regions, has_black

    def measure_tip_xy(
        self, hand: Hand, qpos: np.ndarray, notes: list[tuple[int, int]],
    ) -> tuple[tuple[int, float, float], ...]:
        rig = self.rig_index.hands[hand]
        self.d_ik.qpos[rig.qpos_idx] = qpos
        mujoco.mj_kinematics(self.model, self.d_ik)
        return tuple(
            (f, float(self.d_ik.site_xpos[rig.tip_site_ids[f - 1]][0]), float(self.d_ik.site_xpos[rig.tip_site_ids[f - 1]][1]))
            for f, _ in notes
        )

    def _natural_arch_fk_seed(
        self,
        hand: Hand,
        notes: list[tuple[int, int]],
        regions: Mapping[int, KeySurfaceRegion],
        wrist_prior: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        rig = self.rig_index.hands[hand]
        q_seed = make_natural_arch_qpos(rig)
        offs = self._arch_tip_offsets[hand]
        if notes:
            if any(f == 1 for f, _ in notes) and len(notes) > 1:
                x1 = regions[1].x_pref
                others = [f for f, _ in notes if f != 1]
                sign_h = 1.0 if hand == "RH" else -1.0
                max_dx_extra = max(
                    sign_h * ((regions[fo].x_pref - x1) - (float(offs[fo][0]) - float(offs[1][0])))
                    for fo in others
                )
                if max_dx_extra > 0.005:
                    q_seed[8] = float(np.clip(0.12 + max_dx_extra / 0.068, float(rig.q_lo[8]), 0.82))
            self.d_ik.qpos[rig.qpos_idx] = q_seed
            mujoco.mj_kinematics(self.model, self.d_ik)
            w_pos_s = self.d_ik.site_xpos[rig.wrist_site_id].copy()
            wx_vals, wx_w, wy_vals = [], [], []
            for f, midi in notes:
                reg = regions[f]
                kg = self.rig_index.key_geoms[midi - HAND_SIM_MIN_MIDI]
                off_f = self.d_ik.site_xpos[rig.tip_site_ids[f - 1]] - w_pos_s
                y_anchor = -0.095 if kg.is_black else (-0.148 if f == 1 else -0.138)
                wx_vals.append(reg.x_pref - float(off_f[0]))
                wx_w.append(1.0 if f == 1 else 2.2)
                wy_vals.append(float(off_f[1]) - y_anchor)
            q_seed[0] = float(np.average(wx_vals, weights=wx_w))
            q_seed[1] = float(np.clip(np.mean(wy_vals), 0.165, 0.275))
            if wrist_prior is not None:
                q_seed[0] = float(0.65 * q_seed[0] + 0.35 * float(wrist_prior[0]))
        q_seed = np.clip(q_seed, rig.q_lo, rig.q_hi)

        self.d_ik.qpos[rig.qpos_idx] = q_seed
        mujoco.mj_kinematics(self.model, self.d_ik)
        c_seed: dict[int, np.ndarray] = {}
        for f, _ in notes:
            p0 = self.d_ik.site_xpos[rig.tip_site_ids[f - 1]]
            cx, cy = regions[f].project_xy(float(p0[0]), float(p0[1]))
            c_seed[f] = np.array([cx, cy], dtype=float)
        return q_seed, c_seed

    def _geom_distance_normal(
        self, g_obs: int, g_fin: int, distmax: float,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Query exact MuJoCo GJK/EPA signed distance and outward separation normal (g_obs -> g_fin)."""
        ft = self._fromto
        dist = float(mujoco.mj_geomDistance(self.model, self.d_ik, g_obs, g_fin, distmax, ft))
        if dist >= distmax - 1e-9:
            return dist, _ZERO_3, _ZERO_3, _ZERO_3
        vx, vy, vz = float(ft[3] - ft[0]), float(ft[4] - ft[1]), float(ft[5] - ft[2])
        norm_v = math.sqrt(vx * vx + vy * vy + vz * vz)
        n_out = self._n_out
        if norm_v > 1e-7:
            inv = (1.0 / norm_v) if dist >= 0.0 else (-1.0 / norm_v)
            n_out[0], n_out[1], n_out[2] = vx * inv, vy * inv, vz * inv
        else:
            gp2, gp1 = self.d_ik.geom_xpos[g_fin], self.d_ik.geom_xpos[g_obs]
            dx, dy, dz = float(gp2[0] - gp1[0]), float(gp2[1] - gp1[1]), float(gp2[2] - gp1[2])
            nc = math.sqrt(dx * dx + dy * dy + dz * dz)
            if nc > 1e-7:
                n_out[0], n_out[1], n_out[2] = dx / nc, dy / nc, dz / nc
            else:
                n_out[0], n_out[1], n_out[2] = 0.0, 0.0, 1.0
        p1, p2 = self._p1, self._p2
        p1[0], p1[1], p1[2] = ft[0], ft[1], ft[2]
        p2[0], p2[1], p2[2] = ft[3], ft[4], ft[5]
        return dist, n_out, p1, p2

    @staticmethod
    def _append_linear_row(
        ineq_rows: list[tuple[list[int] | int, list[float] | np.ndarray, float, float, int | None]],
        j_row: np.ndarray,
        col_offset: int,
        lo: float,
        hi: float,
        slack_group: int | None,
    ) -> None:
        if j_row.max() > 1e-8 or j_row.min() < -1e-8:
            ineq_rows.append((col_offset, j_row, lo, hi, slack_group))

    def _build_hand_k_bio(
        self,
        rig: HandRigIndices,
        active_set: set[int],
        opts: IKSolveOptions,
        q_cur: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float, bool]:
        """Build 28x28 K_bio, q_nom, and ulnar stiffness coefficients (branch-free)."""
        kb_key = (rig.hand, frozenset(active_set))
        cached_kb = self._k_bio_cache.get(kb_key)
        if cached_kb is None:
            cached_kb = build_biomechanical_precision_matrix(active_set, rig)
            self._k_bio_cache[kb_key] = cached_kb
        K_bio = cached_kb[0].copy()
        q_nom = cached_kb[1].copy()
        q_nom[0:2] = q_cur[0:2]
        ulnar_norm = normalize_ulnar_flex(opts.ulnar_flex)
        stiff34 = 0.0 if ulnar_norm is None else (1.0 - ulnar_norm[0])
        stiff45 = 0.0 if ulnar_norm is None else (1.0 - ulnar_norm[1])
        stiff35 = 0.6 * stiff34 + 0.4 * stiff45
        has_ulnar = (stiff34 > 1e-6) or (stiff45 > 1e-6)

        if opts.q_anchor is not None:
            q_nom = np.clip(opts.q_anchor.copy(), rig.q_lo, rig.q_hi)
            if opts.q_anchor_weights is not None:
                K_bio = np.diag(opts.q_anchor_weights.astype(float))
                for f in (2, 3, 4, 5):
                    b = 12 + (f - 2) * 4
                    K_bio[b + 3, b + 3] += 6.0
                    K_bio[b + 2, b + 2] += 6.0 * (0.62 * 0.62)
                    K_bio[b + 3, b + 2] -= 6.0 * 0.62
                    K_bio[b + 2, b + 3] -= 6.0 * 0.62
        elif opts.lock_wrist is not None:
            q_nom[0:3] = opts.lock_wrist
            K_bio[0, 0] = opts.lock_wrist_xy_weight
            K_bio[1, 1] = opts.lock_wrist_xy_weight
            K_bio[2, 2] = opts.lock_wrist_z_weight
        elif opts.wrist_prior is not None:
            q_nom[0] = float(opts.wrist_prior[0])
            q_nom[1] = float(opts.wrist_prior[1])
            K_bio[0, 0] = max(0.005, float(opts.wrist_prior_xy_weight))
            # Anisotropic wrist admittance: sagittal ty weight <= 0.15 * lateral tx weight
            K_bio[1, 1] = max(0.012, min(0.15 * float(opts.wrist_prior_xy_weight), 2.5))

        if opts.wrist_z_prior is not None and opts.q_anchor is None and opts.lock_wrist is None:
            q_nom[2] = float(np.clip(opts.wrist_z_prior[0], rig.q_lo[2], rig.q_hi[2]))
            K_bio[2, 2] = max(1.0, float(opts.wrist_z_prior[1]))

        if has_ulnar:
            s_max = max(stiff34, stiff45)
            # Gently relax wrist yaw under ulnar stiffness while keeping forearm roll intact so
            # natural vs awkward B/W arches preserve authentic rotational contrast.
            K_bio[5, 5] = max(0.75, K_bio[5, 5] * (1.0 - 0.25 * s_max))
            if 3 not in active_set:
                K_bio[18, 18] += 1.0 * stiff34
            if 4 not in active_set:
                K_bio[22, 22] += 1.4 * s_max
            if 5 not in active_set:
                K_bio[26, 26] += 1.0 * stiff45

        return K_bio, q_nom, stiff34, stiff45, stiff35, has_ulnar

    def _assemble_single_hand_block(
        self,
        hand: Hand,
        q_off: int,
        notes: list[tuple[int, int]],
        active_set: set[int],
        notes_by_f: dict[int, int],
        same_key_bridge: bool,
        finger_regions: Mapping[int, KeySurfaceRegion] | None,
        finger_targets: Mapping[int, np.ndarray] | None,
        region_fingers: list[int],
        region_col: dict[int, int],
        c_cur: dict[int, np.ndarray],
        q_cur: np.ndarray,
        K_bio: np.ndarray,
        q_nom: np.ndarray,
        opts: IKSolveOptions,
        stiff34: float,
        stiff45: float,
        stiff35: float,
        has_ulnar: bool,
        local_keys: list[tuple[int, bool, float, float, tuple[int, ...]]],
        H_base: np.ndarray,
        g_base: np.ndarray,
        ineq_rows: list[tuple[list[int] | int, list[float] | np.ndarray, float, float, int | None]],
    ) -> tuple[float, float]:
        """Populate Hessian, gradient, and linear constraints for one hand at variable offset q_off."""
        rig = self.rig_index.hands[hand]
        H_base[q_off : q_off + 28, q_off : q_off + 28] += K_bio
        g_base[q_off : q_off + 28] += K_bio @ (q_cur - q_nom)

        tip_pts_pre = [self.d_ik.site_xpos[rig.tip_site_ids[f - 1]].copy() for f in range(1, 6)]
        if has_ulnar:
            self._add_ulnar_coupling_terms(
                H_base[q_off : q_off + 28, q_off : q_off + 28],
                g_base[q_off : q_off + 28],
                q_cur, active_set, tip_pts_pre, stiff34, stiff45, stiff35,
            )

        base_w_tip = np.array([11500.0, 4400.0, 8800.0], dtype=float)
        J_tips: dict[int, np.ndarray] = {}
        max_err = 0.0
        clear_err = 0.0

        # 1. Fingertip contact tracking + true L3 coupled anti-torque norm + idle height barrier
        for f in range(1, 6):
            sid = rig.tip_site_ids[f - 1]
            p_cur = tip_pts_pre[f - 1]
            mujoco.mj_jacSite(self.model, self.d_ik, self._jacp, None, sid)
            J = self._jacp[:, rig.dof_slice].copy()
            J_tips[f] = J

            if f in active_set:
                scale = opts.tip_weights.get(f, 1.0) if opts.tip_weights is not None else 1.0
                is_blk_f = (
                    (finger_regions is not None and f in finger_regions and finger_regions[f].is_black)
                    or (f in notes_by_f and is_black_key(notes_by_f[f]))
                )
                is_canyon_upper = False
                if (not is_blk_f) and f >= 2 and f in notes_by_f:
                    kg_f = self.rig_index.key_geoms[notes_by_f[f] - HAND_SIM_MIN_MIDI]
                    if len(kg_f.neighbor_black_midis) >= 2:
                        cy_chk = (
                            float(c_cur[f][1])
                            if (finger_regions is not None and f in finger_regions)
                            else (float(finger_targets[f][1]) if finger_targets is not None else -0.14)
                        )
                        is_canyon_upper = cy_chk > -0.1175
                wx = 24000.0 if is_blk_f else (32000.0 if is_canyon_upper else float(base_w_tip[0]))
                w_vec = np.array([wx, 4400.0, 9200.0 if is_blk_f else 8800.0], dtype=float) * scale

                if finger_regions is not None and f in finger_regions:
                    reg = finger_regions[f]
                    cf = c_cur[f]
                    cx_f, cy_f = float(cf[0]), float(cf[1])
                    tgt_3d = np.array([cx_f, cy_f, reg.contact_z(cy_f)], dtype=float)
                    err = p_cur - tgt_3d
                    e_norm = math.sqrt(float(err[0] * err[0] + err[1] * err[1] + err[2] * err[2]))
                    if e_norm > max_err:
                        max_err = e_norm
                    sz = reg.z_slope_y()
                    idx_c = region_col[f]
                    JT_W = J.T * w_vec
                    H_base[q_off : q_off + 28, q_off : q_off + 28] += JT_W @ J
                    c0 = JT_W[:, 0]
                    c1 = JT_W[:, 1] + sz * JT_W[:, 2]
                    H_base[q_off : q_off + 28, idx_c] -= c0
                    H_base[q_off : q_off + 28, idx_c + 1] -= c1
                    H_base[idx_c, q_off : q_off + 28] -= c0
                    H_base[idx_c + 1, q_off : q_off + 28] -= c1
                    H_base[idx_c, idx_c] += float(w_vec[0])
                    H_base[idx_c + 1, idx_c + 1] += float(w_vec[1]) + sz * sz * float(w_vec[2])
                    g_base[q_off : q_off + 28] += JT_W @ err
                    g_base[idx_c] -= float(w_vec[0] * err[0])
                    g_base[idx_c + 1] -= float(w_vec[1] * err[1] + sz * w_vec[2] * err[2])

                    # Exact Gauss-Newton 2x2 block for 0.5 * w_pref_x * (c_x - x_mid_c(c_y))^2
                    x_l_c, x_r_c, dxl_c, dxr_c = reg.envelope_x(cy_f)
                    x_mid_c = 0.5 * (x_l_c + x_r_c)
                    dm_c = 0.5 * (dxl_c + dxr_c)
                    r_x = cx_f - x_mid_c
                    H_base[idx_c, idx_c] += reg.w_pref_x
                    H_base[idx_c, idx_c + 1] -= reg.w_pref_x * dm_c
                    H_base[idx_c + 1, idx_c] -= reg.w_pref_x * dm_c
                    H_base[idx_c + 1, idx_c + 1] += reg.w_pref_x * (dm_c * dm_c)
                    g_base[idx_c] += reg.w_pref_x * r_x
                    g_base[idx_c + 1] -= reg.w_pref_x * r_x * dm_c

                    # True L3 joint anti-torque norm: 0.5 * alpha_tau * ||W_tau^{1/2} J_z(q)^T f_key(c_y)||_2^2
                    f_key = key_static_hold_force_n(
                        reg.is_black, reg.y_hinge, cy_f, bottom_torque_nm=reg.bottom_torque_nm
                    )
                    arm = max(0.055, reg.y_hinge - cy_f)
                    df_dy = f_key / arm
                    jz_norm_sq = float(np.sum(_INV_KP_FINGERS * (J[2] * J[2])))
                    alpha_tau = 0.85
                    H_base[idx_c + 1, idx_c + 1] += reg.w_pref_y + alpha_tau * jz_norm_sq * (df_dy * df_dy)
                    g_base[idx_c + 1] += reg.w_pref_y * (cy_f - reg.y_pref) + alpha_tau * jz_norm_sq * f_key * df_dy
                else:
                    assert finger_targets is not None
                    err = p_cur - finger_targets[f]
                    e_norm = math.sqrt(float(err[0] * err[0] + err[1] * err[1] + err[2] * err[2]))
                    if e_norm > max_err:
                        max_err = e_norm
                    JT_W = J.T * w_vec
                    H_base[q_off : q_off + 28, q_off : q_off + 28] += JT_W @ J
                    g_base[q_off : q_off + 28] += JT_W @ err
            else:
                min_tip_z = 0.0235 if (has_ulnar and f in (3, 4, 5)) else 0.0305
                if float(p_cur[2]) < min_tip_z + 0.022:
                    if float(p_cur[2]) < min_tip_z:
                        clear_err = max(clear_err, float(min_tip_z - p_cur[2]))
                    self._append_linear_row(ineq_rows, J[2], q_off, min_tip_z - float(p_cur[2]), np.inf, 2)

        # (A0) Fallboard mj_geomDistance barrier for ALL 5 fingers (active & idle) since L2 y_hi opens to -35mm!
        # Strictly project along -Y (out of the fallboard front face) so fingers near the fallboard's z=+16mm
        # bottom face are NEVER pushed downward (-Z) through the keyboard!
        fb_gid = self.rig_index.fallboard_geom_id
        if fb_gid >= 0:
            n_fb_out = np.array([0.0, -1.0, 0.0], dtype=float)
            for f in range(1, 6):
                d_safe_fb = 0.0060 if f in active_set else 0.0240
                if float(tip_pts_pre[f - 1][1]) < -0.045 - d_safe_fb:
                    continue
                fgid_fb = rig.dp_geom_ids[f - 1][0]
                dist_fb, _, _, p2_fb = self._geom_distance_normal(fb_gid, fgid_fb, d_safe_fb + 0.008)
                if dist_fb < d_safe_fb + 0.008:
                    if dist_fb < d_safe_fb:
                        clear_err = max(clear_err, d_safe_fb - dist_fb)
                    body_fb = int(self.model.geom_bodyid[fgid_fb])
                    mujoco.mj_jac(self.model, self.d_ik, self._jacp, None, p2_fb, body_fb)
                    J_fb = n_fb_out @ self._jacp[:, rig.dof_slice]
                    self._append_linear_row(ineq_rows, J_fb, q_off, d_safe_fb - dist_fb, np.inf, 2)

        # (A) Continuous C1 L/T key surface envelope linearization
        if finger_regions is not None:
            for f in region_fingers:
                reg = finger_regions[f]
                if not reg.has_envelope:
                    continue
                idx_c = region_col[f]
                cx_f, cy_f = float(c_cur[f][0]), float(c_cur[f][1])
                x_l, x_r, dxl, dxr = reg.envelope_x(cy_f)
                ineq_rows.append(([idx_c, idx_c + 1], [1.0, -dxl], x_l - cx_f, np.inf, None))
                ineq_rows.append(([idx_c, idx_c + 1], [1.0, -dxr], -np.inf, x_r - cx_f, None))

        # (B) Intra-finger ORL DIP-PIP cone + anti-claw & anti-collapse linear constraints
        for f in (2, 3, 4, 5):
            b = q_off + 12 + (f - 2) * 4
            i_mcp, i_pip, i_dip = b + 1, b + 2, b + 3
            q_mcp, q_pip, q_dip = float(q_cur[i_mcp - q_off]), float(q_cur[i_pip - q_off]), float(q_cur[i_dip - q_off])
            ineq_rows.append(([i_dip, i_pip], [1.0, -0.25], (0.25 * q_pip - 0.05) - q_dip, np.inf, 0))
            ineq_rows.append(([i_dip, i_pip], [1.0, -0.85], -np.inf, (0.85 * q_pip + 0.15) - q_dip, 0))
            if f in active_set:
                ineq_rows.append(([i_pip, i_mcp], [1.0, -1.5], -np.inf, 1.05 - (q_pip - 1.5 * q_mcp), 0))
                if opts.q_anchor is None:
                    ineq_rows.append(([i_mcp], [1.0], -np.inf, 1.04 - q_mcp, 0))

        # (C) Monotonic abduction order + direct 3D world-X tip ordering across rays (2 <= 3 <= 4 <= 5)
        if not same_key_bridge:
            sign_h = 1.0 if hand == "RH" else -1.0
            for fa, fb in ((2, 3), (3, 4), (4, 5)):
                ia = q_off + 12 + (fa - 2) * 4
                ib = q_off + 12 + (fb - 2) * 4
                both_act = (fa in active_set) and (fb in active_set)
                delta_min = -0.02 if both_act else 0.03
                ineq_rows.append(([ib, ia], [1.0, -1.0], delta_min - float(q_cur[ib - q_off] - q_cur[ia - q_off]), np.inf, 1))
                gap_x = sign_h * float(tip_pts_pre[fb - 1][0] - tip_pts_pre[fa - 1][0])
                min_gap_x = 0.008
                if gap_x < min_gap_x + 0.015:
                    if gap_x < min_gap_x:
                        clear_err = max(clear_err, min_gap_x - gap_x)
                    self._append_linear_row(
                        ineq_rows, sign_h * (J_tips[fb][0] - J_tips[fa][0]), q_off, min_gap_x - gap_x, np.inf, 1
                    )

        # (D) Native 3D mj_geomDistance barriers — strictly branch-free across ALL 4 stages!
        # 1. Active fingers vs nearby non-target black keys AND immediate adjacent non-target white keys (f1..f5)
        is_fixed_stage = finger_regions is None
        for f in active_set:
            midi_f = notes_by_f.get(f)
            if midi_f is None:
                continue
            pad_gid = rig.dp_geom_ids[f - 1][0]
            f_geoms: list[int] = list(rig.dp_geom_ids[f - 1])
            mp_g = rig.mp_geom_ids[f - 1]
            if mp_g >= 0:
                f_geoms.append(mp_g)
            tip_x, tip_y, tip_z = float(tip_pts_pre[f - 1][0]), float(tip_pts_pre[f - 1][1]), float(tip_pts_pre[f - 1][2])
            x_rad = 0.044 if f == 1 else 0.034
            kg_f = self.rig_index.key_geoms[midi_f - HAND_SIM_MIN_MIDI]

            for k_midi, k_is_b, k_cx, k_ztop, k_gids in local_keys:
                if k_midi == midi_f:
                    continue
                if (not k_is_b) and abs(k_midi - midi_f) > 2:
                    continue
                # A black key sits directly above its two adjacent white keys; skip underlying white rear strips
                # unless the black-key finger overhangs the front white pad (y <= -122mm).
                if (not k_is_b) and kg_f.is_black and abs(k_midi - midi_f) == 1 and tip_y > -0.122:
                    continue
                if abs(k_cx - tip_x) > x_rad:
                    continue
                if k_is_b and tip_y < -0.145 and f >= 2:
                    continue
                if tip_z - k_ztop > 0.032:
                    continue
                is_flank = abs(k_midi - midi_f) == 1
                check_geoms = f_geoms if k_is_b else rig.dp_geom_ids[f - 1][:1]
                k_gids_chk = k_gids[:1] if ((not k_is_b) and len(k_gids) == 2 and tip_y < -0.136) else k_gids
                for kgid in k_gids_chk:
                    for fgid in check_geoms:
                        if fgid == pad_gid:
                            if tip_z - k_ztop > 0.020:
                                continue
                            if k_is_b and f >= 2 and tip_y < -0.137:
                                continue
                        # Spec L215: uniform >= 0.6mm clearance against flanking black keys on dp_col/shaft/mp;
                        # >= 0.6-0.8mm against adjacent white keys so wide-span pinkies/thumbs never trigger neighbors.
                        if not k_is_b:
                            d_safe = 0.0008 if f == 1 else 0.0006
                            sg_row = 2 if (not is_fixed_stage or f == 1) else 4
                        elif is_flank and f >= 2:
                            # Spec L215: uniform 0.6mm barrier against tapered flanking black keys (no 1.4mm step wall at -126mm!).
                            d_safe = 0.0006
                            sg_row = 4 if is_fixed_stage else 2
                        else:
                            d_safe = 0.0010
                            sg_row = 2

                        dist, n_out, _, p2 = self._geom_distance_normal(kgid, fgid, 0.010)
                        # Never let an intervening key (black or white) trap an active finger on the wrong side of its target!
                        dir_to_tgt = -1.0 if midi_f < k_midi else 1.0
                        if (tip_x - k_cx) * dir_to_tgt < -0.002 and float(n_out[0]) * dir_to_tgt < -0.20:
                            continue
                        if dist < 0.010:
                            # On virtual overdrive q_press inside a tapered black-key canyon, project flanking black
                            # normals strictly horizontally (n_out[2]=0) so opposing 13.3-deg bevels center the pad
                            # without wedging q_press upward off its target white key!
                            n_eff = n_out
                            if is_fixed_stage and k_is_b and is_flank and f >= 2 and (not kg_f.is_black):
                                nh = math.hypot(float(n_out[0]), float(n_out[1]))
                                if nh > 1e-5:
                                    n_eff = np.array([float(n_out[0]) / nh, float(n_out[1]) / nh, 0.0], dtype=float)
                                else:
                                    continue
                            if dist < d_safe:
                                clear_err = max(clear_err, d_safe - dist)
                            body2 = int(self.model.geom_bodyid[fgid])
                            mujoco.mj_jac(self.model, self.d_ik, self._jacp, None, p2, body2)
                            J_row = n_eff @ self._jacp[:, rig.dof_slice]
                            self._append_linear_row(ineq_rows, J_row, q_off, d_safe - dist, np.inf, sg_row)

        # 2. Idle fingers vs nearby key tops below them (active across ALL 4 stages -> IDLE_STAB -> 0)
        for f in range(1, 6):
            if f in active_set:
                continue
            tip_p = tip_pts_pre[f - 1]
            tz_idle = float(tip_p[2])
            if tz_idle > 0.034:
                continue
            idle_geoms = list(rig.dp_geom_ids[f - 1][:1])
            if rig.mp_geom_ids[f - 1] >= 0 and tz_idle < 0.032:
                idle_geoms.append(rig.mp_geom_ids[f - 1])
            tx = float(tip_p[0])
            ty_idle = float(tip_p[1])
            for k_midi, k_is_b, k_cx, _, k_gids in local_keys:
                if abs(k_cx - tx) > 0.026:
                    continue
                if (not k_is_b) and tz_idle > 0.026:
                    continue
                k_gids_i = k_gids[:1] if ((not k_is_b) and len(k_gids) == 2 and ty_idle < -0.136) else k_gids
                d_safe = 0.0075 if k_is_b else 0.0085
                for kgid in k_gids_i:
                    for fgid in idle_geoms:
                        if k_is_b and f >= 2 and ty_idle < -0.138 and fgid == idle_geoms[0]:
                            continue
                        dist, n_out, _, p2 = self._geom_distance_normal(kgid, fgid, 0.011)
                        if dist < 0.011:
                            if dist < d_safe:
                                clear_err = max(clear_err, d_safe - dist)
                            body2 = int(self.model.geom_bodyid[fgid])
                            mujoco.mj_jac(self.model, self.d_ik, self._jacp, None, p2, body2)
                            J_row = n_out @ self._jacp[:, rig.dof_slice]
                            self._append_linear_row(ineq_rows, J_row, q_off, d_safe - dist, np.inf, 2)

        # 3. Inter-finger clearance between adjacent rays
        for fa in range(1, 5):
            fb = fa + 1
            pa, pb = tip_pts_pre[fa - 1], tip_pts_pre[fb - 1]
            dx_ab = float(pa[0] - pb[0])
            dy_ab = float(pa[1] - pb[1])
            dz_ab = float(pa[2] - pb[2])
            if dx_ab * dx_ab + dy_ab * dy_ab + dz_ab * dz_ab > 0.032 * 0.032:
                continue
            pairs_ab = [(rig.dp_geom_ids[fa - 1][0], rig.dp_geom_ids[fb - 1][0])]
            if same_key_bridge:
                mp_a, mp_b = rig.mp_geom_ids[fa - 1], rig.mp_geom_ids[fb - 1]
                if mp_a >= 0 and mp_b >= 0:
                    pairs_ab.append((mp_a, mp_b))
                if mp_a >= 0:
                    pairs_ab.append((mp_a, rig.dp_geom_ids[fb - 1][0]))
                if mp_b >= 0:
                    pairs_ab.append((rig.dp_geom_ids[fa - 1][0], mp_b))
                pp_a, pp_b = rig.pp_geom_ids[fa - 1], rig.pp_geom_ids[fb - 1]
                if pp_a >= 0 and pp_b >= 0:
                    pairs_ab.append((pp_a, pp_b))
                if pp_a >= 0 and mp_b >= 0:
                    pairs_ab.append((pp_a, mp_b))
                if mp_a >= 0 and pp_b >= 0:
                    pairs_ab.append((mp_a, pp_b))
            d_safe = 0.0024 if same_key_bridge else 0.0018
            for ga, gb in pairs_ab:
                dist, n_out, p1, p2 = self._geom_distance_normal(ga, gb, 0.008)
                if dist < 0.008:
                    if dist < d_safe:
                        clear_err = max(clear_err, d_safe - dist)
                    mujoco.mj_jac(self.model, self.d_ik, self._jacp, None, p1, int(self.model.geom_bodyid[ga]))
                    mujoco.mj_jac(self.model, self.d_ik, self._jacp_b, None, p2, int(self.model.geom_bodyid[gb]))
                    J_row = n_out @ (self._jacp_b[:, rig.dof_slice] - self._jacp[:, rig.dof_slice])
                    self._append_linear_row(ineq_rows, J_row, q_off, d_safe - dist, np.inf, 2)

        return max_err, clear_err

    @staticmethod
    def _solve_sqp_step(
        H_base: np.ndarray,
        g_base: np.ndarray,
        l_base: np.ndarray,
        u_base: np.ndarray,
        ineq_rows: list[tuple[list[int] | int, list[float] | np.ndarray, float, float, int | None]],
    ) -> np.ndarray | None:
        """Assemble & solve one OSQP step with vectorized CSC [I; A_ineq] and independent per-row slacks."""
        n_base_vars = H_base.shape[0]
        # Independent per-row slack penalties (zero shared-slack free violations!)
        slack_weights: dict[int, tuple[float, float]] = {
            0: (180.0, 24000.0),    # ORL DIP-PIP / anti-claw / anti-collapse cone
            1: (140.0, 16000.0),    # monotonic abduction & tip-X order
            2: (900.0, 90000.0),    # 3D mj_geomDistance key/finger barriers (IDLE_STAB -> 0)
            3: (420.0, 42000.0),    # 3D mj_geomDistance dual-hand barriers (firm separation, < sum W_tip)
            4: (260.0, 28000.0),    # q_press flanking key barriers (lifts arch / centers without dropping key)
        }
        n_ineq = len(ineq_rows)
        slack_lin: list[float] = []
        slack_quad: list[float] = []
        slack_rows: list[int] = []
        slack_signs: list[float] = []

        A_base = np.zeros((n_ineq, n_base_vars), dtype=np.float64)
        l_ineq = np.empty(n_ineq, dtype=np.float64)
        u_ineq = np.empty(n_ineq, dtype=np.float64)

        for r_idx, (c_spec, v_spec, lo_r, hi_r, sg) in enumerate(ineq_rows):
            if isinstance(c_spec, int):
                A_base[r_idx, c_spec : c_spec + v_spec.size] = v_spec
            else:
                for c, v in zip(c_spec, v_spec):
                    A_base[r_idx, c] = v
            l_ineq[r_idx] = lo_r
            u_ineq[r_idx] = hi_r
            if sg is not None:
                wl, wq = slack_weights[sg]
                slack_lin.append(wl)
                slack_quad.append(wq)
                slack_rows.append(r_idx)
                slack_signs.append(1.0 if math.isfinite(lo_r) else -1.0)

        n_slacks = len(slack_lin)
        n_vars = n_base_vars + n_slacks

        g = np.empty(n_vars, dtype=np.float64)
        g[:n_base_vars] = g_base
        if n_slacks > 0:
            g[n_base_vars:] = slack_lin
        P = _block_diag_triu_to_csc(H_base, slack_quad, reg_eps=1e-4)

        l_all = np.empty(n_vars + n_ineq, dtype=np.float64)
        u_all = np.empty(n_vars + n_ineq, dtype=np.float64)
        l_all[:n_base_vars] = l_base
        u_all[:n_base_vars] = u_base
        if n_slacks > 0:
            l_all[n_base_vars:n_vars] = 0.0
            u_all[n_base_vars:n_vars] = 0.50
        l_all[n_vars:] = l_ineq
        u_all[n_vars:] = u_ineq

        A_T = A_base.T
        c_nz, r_nz = np.nonzero((A_T > 1e-8) | (A_T < -1e-8))
        counts_base = np.bincount(c_nz, minlength=n_base_vars) + 1
        indptr = np.empty(n_vars + 1, dtype=np.int32)
        indptr[0] = 0
        np.cumsum(counts_base, dtype=np.int32, out=indptr[1 : n_base_vars + 1])
        nnz_base = int(indptr[n_base_vars])
        if n_slacks > 0:
            indptr[n_base_vars + 1 :] = nnz_base + 2 * np.arange(1, n_slacks + 1, dtype=np.int32)
        nnz = nnz_base + 2 * n_slacks

        indices = np.empty(nnz, dtype=np.int32)
        data = np.empty(nnz, dtype=np.float64)
        diag_pos = indptr[:n_base_vars]
        indices[diag_pos] = np.arange(n_base_vars, dtype=np.int32)
        data[diag_pos] = 1.0
        if c_nz.size > 0:
            nz_mask = np.ones(nnz_base, dtype=bool)
            nz_mask[diag_pos] = False
            indices[:nnz_base][nz_mask] = (n_vars + r_nz).astype(np.int32)
            data[:nnz_base][nz_mask] = A_T[c_nz, r_nz]
        if n_slacks > 0:
            s_even = nnz_base + 2 * np.arange(n_slacks, dtype=np.int32)
            indices[s_even] = np.arange(n_base_vars, n_vars, dtype=np.int32)
            data[s_even] = 1.0
            indices[s_even + 1] = n_vars + np.asarray(slack_rows, dtype=np.int32)
            data[s_even + 1] = np.asarray(slack_signs, dtype=np.float64)

        A_mat = _RawCSC((n_vars + n_ineq, n_vars), data, indices, indptr, nnz)
        return _solve_osqp_direct(P, g, A_mat, l_all, u_all, _OSQP_IK_SETTINGS)

    @staticmethod
    def _fill_hand_box_bounds(
        rig: HandRigIndices,
        q_cur: np.ndarray,
        opts: IKSolveOptions,
        l_out: np.ndarray,
        u_out: np.ndarray,
    ) -> None:
        step_lim = np.full(28, 0.25, dtype=float)
        step_lim[0:3] = 0.045
        l_out[:] = np.maximum(-step_lim, rig.q_lo - q_cur)
        u_out[:] = np.minimum(step_lim, rig.q_hi - q_cur)
        if opts.q_anchor is None and (opts.lock_wrist is None or float(opts.lock_wrist[2]) >= 0.040 - 1e-4):
            dq_wz_lo = 0.040 - float(q_cur[2])
            if dq_wz_lo > l_out[2]:
                l_out[2] = min(float(u_out[2]), dq_wz_lo)
        if opts.q_anchor is None:
            l_out[4] = max(float(l_out[4]), min(float(u_out[4]), -0.05 - float(q_cur[4])))
            u_out[4] = min(float(u_out[4]), max(float(l_out[4]), 0.45 - float(q_cur[4])))
        for f in (2, 3, 4, 5):
            i_dip = 12 + (f - 2) * 4 + 3
            dq_dip_lo = 0.0 - float(q_cur[i_dip])
            if dq_dip_lo > l_out[i_dip]:
                l_out[i_dip] = min(float(u_out[i_dip]), dq_dip_lo)

    def _solve_ik_core(
        self,
        hand: Hand,
        notes: list[tuple[int, int]],
        finger_targets: Mapping[int, np.ndarray] | None,
        *,
        finger_regions: Mapping[int, KeySurfaceRegion] | None = None,
        opts: IKSolveOptions = IKSolveOptions(),
    ) -> tuple[np.ndarray, dict[int, tuple[float, float]]]:
        rig = self.rig_index.hands[hand]
        other_rig = self.rig_index.hands["RH" if hand == "LH" else "LH"]
        active_set = set(finger_regions.keys()) if finger_regions is not None else set(
            finger_targets.keys() if finger_targets is not None else ()
        )
        notes_by_f = {f: m for f, m in notes}
        active_midis = set(notes_by_f.values())
        same_key_bridge = len(active_midis) < len(notes)

        region_fingers = sorted(finger_regions.keys()) if finger_regions is not None else []
        region_col = {f: 28 + 2 * i for i, f in enumerate(region_fingers)}
        n_base_vars = 28 + 2 * len(region_fingers)

        mujoco.mj_resetData(self.model, self.d_ik)
        if opts.other_hand_qpos is not None:
            self.d_ik.qpos[other_rig.qpos_idx] = opts.other_hand_qpos

        c_cur: dict[int, np.ndarray] = {}
        if finger_regions is not None:
            if opts.q_init is None or opts.c_init is None:
                q_seed, c_seed = self._natural_arch_fk_seed(hand, notes, finger_regions, opts.wrist_prior)
                q_cur = np.clip(opts.q_init.copy() if opts.q_init is not None else q_seed, rig.q_lo, rig.q_hi)
                for f in region_fingers:
                    c_cur[f] = opts.c_init[f].copy() if (opts.c_init is not None and f in opts.c_init) else c_seed[f].copy()
            else:
                q_cur = np.clip(opts.q_init.copy(), rig.q_lo, rig.q_hi)
                for f in region_fingers:
                    c_cur[f] = opts.c_init[f].copy()
        else:
            q_arch = make_natural_arch_qpos(rig)
            q_cur = np.clip(opts.q_init.copy() if opts.q_init is not None else q_arch, rig.q_lo, rig.q_hi)
            if finger_targets is not None:
                for f, tgt in finger_targets.items():
                    c_cur[f] = np.array([float(tgt[0]), float(tgt[1])], dtype=float)
                if opts.q_init is None and notes:
                    offs = self._arch_tip_offsets[hand]
                    q_cur[0] = float(np.mean([float(finger_targets[f][0]) - float(offs[f][0]) for f, _ in notes]))
                    q_cur[1] = float(np.clip(
                        np.mean([float(offs[f][1]) - float(finger_targets[f][1]) for f, _ in notes]), 0.165, 0.275
                    ))
                    q_cur = np.clip(q_cur, rig.q_lo, rig.q_hi)

        K_bio, q_nom, stiff34, stiff45, stiff35, has_ulnar = self._build_hand_k_bio(rig, active_set, opts, q_cur)
        if opts.wrist_z_prior is not None and opts.q_init is None and opts.q_anchor is None and opts.lock_wrist is None:
            q_cur[2] = q_nom[2]

        active_xs = [self.rig_index.key_geoms[m - HAND_SIM_MIN_MIDI].center_x_m for m in active_midis]
        x_lo_local = (min(active_xs) - 0.085) if active_xs else -1.0
        x_hi_local = (max(active_xs) + 0.085) if active_xs else 2.0
        local_keys = [e for e in self._all_key_entries if x_lo_local <= e[2] <= x_hi_local]
        other_geoms = list(other_rig.all_geom_ids) if opts.other_hand_qpos is not None else []

        for it in range(opts.max_iters):
            self.d_ik.qpos[rig.qpos_idx] = q_cur
            if opts.other_hand_qpos is not None:
                self.d_ik.qpos[other_rig.qpos_idx] = opts.other_hand_qpos
            mujoco.mj_kinematics(self.model, self.d_ik)
            mujoco.mj_comPos(self.model, self.d_ik)

            H_base = np.zeros((n_base_vars, n_base_vars), dtype=float)
            g_base = np.zeros(n_base_vars, dtype=float)
            ineq_rows: list[tuple[list[int] | int, list[float] | np.ndarray, float, float, int | None]] = []

            max_err, clear_err = self._assemble_single_hand_block(
                hand, 0, notes, active_set, notes_by_f, same_key_bridge,
                finger_regions, finger_targets, region_fingers, region_col, c_cur,
                q_cur, K_bio, q_nom, opts, stiff34, stiff45, stiff35, has_ulnar,
                local_keys, H_base, g_base, ineq_rows,
            )

            # One-sided dual-hand barrier when called with a fixed opposite hand pose
            if other_geoms:
                for g_my in rig.all_geom_ids:
                    p_my = self.d_ik.geom_xpos[g_my]
                    for g_oth in other_geoms:
                        p_oth = self.d_ik.geom_xpos[g_oth]
                        if (
                            abs(float(p_my[0] - p_oth[0])) > 0.065
                            or abs(float(p_my[1] - p_oth[1])) > 0.085
                            or abs(float(p_my[2] - p_oth[2])) > 0.055
                        ):
                            continue
                        dist, n_out, _, p2 = self._geom_distance_normal(g_oth, g_my, 0.016)
                        if dist < 0.016:
                            if dist < opts.interhand_min_dist_m:
                                clear_err = max(clear_err, opts.interhand_min_dist_m - dist)
                            mujoco.mj_jac(self.model, self.d_ik, self._jacp, None, p2, int(self.model.geom_bodyid[g_my]))
                            J_row = n_out @ self._jacp[:, rig.dof_slice]
                            self._append_linear_row(ineq_rows, J_row, 0, opts.interhand_min_dist_m - dist, np.inf, 3)

            if (
                finger_regions is None
                and max_err < 0.0005
                and clear_err < 0.0010
                and (it >= 2 or (it >= 1 and opts.max_iters <= 2 and opts.other_hand_qpos is None))
            ):
                break

            l_base = np.empty(n_base_vars, dtype=float)
            u_base = np.empty(n_base_vars, dtype=float)
            self._fill_hand_box_bounds(rig, q_cur, opts, l_base[:28], u_base[:28])
            if finger_regions is not None:
                for f in region_fingers:
                    reg = finger_regions[f]
                    idx_c = region_col[f]
                    cf = c_cur[f]
                    l_base[idx_c] = max(-0.030, reg.x_min - float(cf[0]))
                    u_base[idx_c] = min(0.030, reg.x_max - float(cf[0]))
                    l_base[idx_c + 1] = max(-0.035, reg.y_min - float(cf[1]))
                    u_base[idx_c + 1] = min(0.035, reg.y_max - float(cf[1]))

            x_sol = self._solve_sqp_step(H_base, g_base, l_base, u_base, ineq_rows)
            if x_sol is None:
                break

            dq = x_sol[:28]
            dc = x_sol[28:n_base_vars]
            q_cur = np.clip(q_cur + dq, rig.q_lo, rig.q_hi)
            if finger_regions is not None:
                for f in region_fingers:
                    idx_c = region_col[f] - 28
                    cf = c_cur[f]
                    cf[0], cf[1] = finger_regions[f].project_xy(float(cf[0] + dc[idx_c]), float(cf[1] + dc[idx_c + 1]))

            dq_norm = math.sqrt(float(dq @ dq))
            dc_norm = math.sqrt(float(dc @ dc)) if dc.size > 0 else 0.0
            if dq_norm < 7e-4 and dc_norm < 3e-4 and max_err < 5e-4 and clear_err < 0.0008 and it >= 3:
                break

        return q_cur, {f: (float(pt[0]), float(pt[1])) for f, pt in c_cur.items()}

    def _solve_dual_hand_ik_core(
        self,
        lh_notes: list[tuple[int, int]],
        rh_notes: list[tuple[int, int]],
        lh_targets: Mapping[int, np.ndarray] | None,
        rh_targets: Mapping[int, np.ndarray] | None,
        *,
        lh_regions: Mapping[int, KeySurfaceRegion] | None = None,
        rh_regions: Mapping[int, KeySurfaceRegion] | None = None,
        lh_opts: IKSolveOptions = IKSolveOptions(),
        rh_opts: IKSolveOptions = IKSolveOptions(),
        max_iters: int = 12,
        interhand_min_dist_m: float = 0.008,
    ) -> tuple[np.ndarray, np.ndarray, dict[int, tuple[float, float]], dict[int, tuple[float, float]]]:
        """True coupled 56-DoF dual-hand manifold SQP optimizing [dq_LH, dq_RH, dc_LH, dc_RH] jointly."""
        rig_l, rig_r = self.rig_index.hands["LH"], self.rig_index.hands["RH"]
        act_l = set(lh_regions.keys()) if lh_regions is not None else set(lh_targets.keys() if lh_targets else ())
        act_r = set(rh_regions.keys()) if rh_regions is not None else set(rh_targets.keys() if rh_targets else ())
        nbf_l, nbf_r = {f: m for f, m in lh_notes}, {f: m for f, m in rh_notes}
        skb_l = len(set(nbf_l.values())) < len(lh_notes)
        skb_r = len(set(nbf_r.values())) < len(rh_notes)

        rf_l = sorted(lh_regions.keys()) if lh_regions is not None else []
        rf_r = sorted(rh_regions.keys()) if rh_regions is not None else []
        rc_l = {f: 56 + 2 * i for i, f in enumerate(rf_l)}
        rc_r = {f: 56 + 2 * len(rf_l) + 2 * i for i, f in enumerate(rf_r)}
        n_base_vars = 56 + 2 * (len(rf_l) + len(rf_r))

        mujoco.mj_resetData(self.model, self.d_ik)

        def _init_side(
            hand: Hand,
            notes_h: list[tuple[int, int]],
            regs_h: Mapping[int, KeySurfaceRegion] | None,
            tgts_h: Mapping[int, np.ndarray] | None,
            rf_h: list[int],
            o_h: IKSolveOptions,
        ) -> tuple[np.ndarray, dict[int, np.ndarray]]:
            rig_h = self.rig_index.hands[hand]
            cc: dict[int, np.ndarray] = {}
            if regs_h is not None:
                q_s, c_s = self._natural_arch_fk_seed(hand, notes_h, regs_h, o_h.wrist_prior)
                q_c = np.clip(o_h.q_init.copy() if o_h.q_init is not None else q_s, rig_h.q_lo, rig_h.q_hi)
                for f in rf_h:
                    cc[f] = o_h.c_init[f].copy() if (o_h.c_init is not None and f in o_h.c_init) else c_s[f].copy()
            else:
                q_c = np.clip(
                    o_h.q_init.copy() if o_h.q_init is not None else make_natural_arch_qpos(rig_h),
                    rig_h.q_lo, rig_h.q_hi,
                )
                if tgts_h is not None:
                    for f, t3 in tgts_h.items():
                        cc[f] = np.array([float(t3[0]), float(t3[1])], dtype=float)
            return q_c, cc

        ql, cl = _init_side("LH", lh_notes, lh_regions, lh_targets, rf_l, lh_opts)
        qr, cr = _init_side("RH", rh_notes, rh_regions, rh_targets, rf_r, rh_opts)

        Kl, qnl, s34l, s45l, s35l, hul = self._build_hand_k_bio(rig_l, act_l, lh_opts, ql)
        Kr, qnr, s34r, s45r, s35r, hur = self._build_hand_k_bio(rig_r, act_r, rh_opts, qr)
        if lh_opts.wrist_z_prior is not None and lh_opts.q_init is None and lh_opts.lock_wrist is None:
            ql[2] = qnl[2]
        if rh_opts.wrist_z_prior is not None and rh_opts.q_init is None and rh_opts.lock_wrist is None:
            qr[2] = qnr[2]

        def _local_keys(mids: set[int]) -> list[tuple[int, bool, float, float, tuple[int, ...]]]:
            if not mids:
                return []
            xs = [self.rig_index.key_geoms[m - HAND_SIM_MIN_MIDI].center_x_m for m in mids]
            return [e for e in self._all_key_entries if min(xs) - 0.085 <= e[2] <= max(xs) + 0.085]

        lk_l, lk_r = _local_keys(set(nbf_l.values())), _local_keys(set(nbf_r.values()))

        for it in range(max_iters):
            self.d_ik.qpos[rig_l.qpos_idx] = ql
            self.d_ik.qpos[rig_r.qpos_idx] = qr
            mujoco.mj_kinematics(self.model, self.d_ik)
            mujoco.mj_comPos(self.model, self.d_ik)

            H_base = np.zeros((n_base_vars, n_base_vars), dtype=float)
            g_base = np.zeros(n_base_vars, dtype=float)
            ineq_rows: list[tuple[list[int] | int, list[float] | np.ndarray, float, float, int | None]] = []

            err_l, clr_l = self._assemble_single_hand_block(
                "LH", 0, lh_notes, act_l, nbf_l, skb_l, lh_regions, lh_targets, rf_l, rc_l, cl,
                ql, Kl, qnl, lh_opts, s34l, s45l, s35l, hul, lk_l, H_base, g_base, ineq_rows,
            )
            err_r, clr_r = self._assemble_single_hand_block(
                "RH", 28, rh_notes, act_r, nbf_r, skb_r, rh_regions, rh_targets, rf_r, rc_r, cr,
                qr, Kr, qnr, rh_opts, s34r, s45r, s35r, hur, lk_r, H_base, g_base, ineq_rows,
            )
            max_err = max(err_l, err_r)
            clear_err = max(clr_l, clr_r)

            # Bilateral coupled 56-DoF dual-hand distance barrier: n_out @ (J_RH * dq_RH - J_LH * dq_LH) >= d_min - dist
            for g_l in rig_l.all_geom_ids:
                p_l = self.d_ik.geom_xpos[g_l]
                for g_r in rig_r.all_geom_ids:
                    p_r = self.d_ik.geom_xpos[g_r]
                    if (
                        abs(float(p_l[0] - p_r[0])) > 0.065
                        or abs(float(p_l[1] - p_r[1])) > 0.085
                        or abs(float(p_l[2] - p_r[2])) > 0.055
                    ):
                        continue
                    dist, n_out, p1, p2 = self._geom_distance_normal(g_l, g_r, 0.016)
                    if dist < 0.016:
                        if dist < interhand_min_dist_m:
                            clear_err = max(clear_err, interhand_min_dist_m - dist)
                        mujoco.mj_jac(self.model, self.d_ik, self._jacp, None, p1, int(self.model.geom_bodyid[g_l]))
                        mujoco.mj_jac(self.model, self.d_ik, self._jacp_b, None, p2, int(self.model.geom_bodyid[g_r]))
                        j_lr = np.empty(56, dtype=np.float64)
                        j_lr[:28] = -(n_out @ self._jacp[:, rig_l.dof_slice])
                        j_lr[28:] = n_out @ self._jacp_b[:, rig_r.dof_slice]
                        self._append_linear_row(ineq_rows, j_lr, 0, interhand_min_dist_m - dist, np.inf, 3)

            if lh_regions is None and rh_regions is None and max_err < 0.0005 and clear_err < 0.0012 and it >= 2:
                break

            l_base = np.empty(n_base_vars, dtype=float)
            u_base = np.empty(n_base_vars, dtype=float)
            self._fill_hand_box_bounds(rig_l, ql, lh_opts, l_base[0:28], u_base[0:28])
            self._fill_hand_box_bounds(rig_r, qr, rh_opts, l_base[28:56], u_base[28:56])
            for regs_h, rf_h, rc_h, cc_h in ((lh_regions, rf_l, rc_l, cl), (rh_regions, rf_r, rc_r, cr)):
                if regs_h is not None:
                    for f in rf_h:
                        reg = regs_h[f]
                        idx_c = rc_h[f]
                        cf = cc_h[f]
                        l_base[idx_c] = max(-0.030, reg.x_min - float(cf[0]))
                        u_base[idx_c] = min(0.030, reg.x_max - float(cf[0]))
                        l_base[idx_c + 1] = max(-0.035, reg.y_min - float(cf[1]))
                        u_base[idx_c + 1] = min(0.035, reg.y_max - float(cf[1]))

            x_sol = self._solve_sqp_step(H_base, g_base, l_base, u_base, ineq_rows)
            if x_sol is None:
                break

            dql, dqr = x_sol[0:28], x_sol[28:56]
            ql = np.clip(ql + dql, rig_l.q_lo, rig_l.q_hi)
            qr = np.clip(qr + dqr, rig_r.q_lo, rig_r.q_hi)
            for regs_h, rf_h, rc_h, cc_h in ((lh_regions, rf_l, rc_l, cl), (rh_regions, rf_r, rc_r, cr)):
                if regs_h is not None:
                    for f in rf_h:
                        idx_c = rc_h[f]
                        cf = cc_h[f]
                        cf[0], cf[1] = regs_h[f].project_xy(float(cf[0] + x_sol[idx_c]), float(cf[1] + x_sol[idx_c + 1]))

            dq_norm = math.sqrt(float(dql @ dql + dqr @ dqr))
            if dq_norm < 8.0e-4 and clear_err < 0.0012 and it >= 3:
                break

        return (
            ql, qr,
            {f: (float(pt[0]), float(pt[1])) for f, pt in cl.items()},
            {f: (float(pt[0]), float(pt[1])) for f, pt in cr.items()},
        )

    def get_dual_hand_posture_pack(
        self, lh_notes: list[tuple[int, int]], rh_notes: list[tuple[int, int]], *,
        lh_wrist_prior: np.ndarray | None = None, rh_wrist_prior: np.ndarray | None = None,
        lh_q_init: np.ndarray | None = None, rh_q_init: np.ndarray | None = None,
        lh_z_prior: tuple[float, float] | None = None, rh_z_prior: tuple[float, float] | None = None,
        lh_ulnar_flex: tuple[float, float] | None = None, rh_ulnar_flex: tuple[float, float] | None = None,
        interhand_min_dist_m: float = 0.008,
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Solve coupled 56-DoF dual-hand posture packs (LH pack, RH pack) maintaining >= d_min clearance."""
        regs_l, _ = self.build_key_regions("LH", lh_notes)
        regs_r, _ = self.build_key_regions("RH", rh_notes)
        ul_l, ul_r = normalize_ulnar_flex(lh_ulnar_flex), normalize_ulnar_flex(rh_ulnar_flex)

        ql_c, qr_c, xyl, xyr = self._solve_dual_hand_ik_core(
            lh_notes, rh_notes, None, None,
            lh_regions=regs_l, rh_regions=regs_r,
            lh_opts=IKSolveOptions(q_init=lh_q_init, wrist_prior=lh_wrist_prior, wrist_prior_xy_weight=8.0, wrist_z_prior=lh_z_prior, ulnar_flex=ul_l),
            rh_opts=IKSolveOptions(q_init=rh_q_init, wrist_prior=rh_wrist_prior, wrist_prior_xy_weight=8.0, wrist_z_prior=rh_z_prior, ulnar_flex=ul_r),
            max_iters=12, interhand_min_dist_m=interhand_min_dist_m,
        )
        hl, rl, _, pl = self.build_stage_targets(lh_notes, regs_l, xyl)
        hr, rr, _, pr = self.build_stage_targets(rh_notes, regs_r, xyr)

        ql_p, qr_p, _, _ = self._solve_dual_hand_ik_core(
            lh_notes, rh_notes, pl, pr,
            lh_opts=IKSolveOptions(q_init=ql_c, lock_wrist=ql_c[0:3].copy(), lock_wrist_xy_weight=50.0, lock_wrist_z_weight=120.0, ulnar_flex=ul_l),
            rh_opts=IKSolveOptions(q_init=qr_c, lock_wrist=qr_c[0:3].copy(), lock_wrist_xy_weight=50.0, lock_wrist_z_weight=120.0, ulnar_flex=ul_r),
            max_iters=6, interhand_min_dist_m=interhand_min_dist_m,
        )
        wl_a, wr_a = ql_p[0:3].copy(), qr_p[0:3].copy()
        ql_r, qr_r, _, _ = self._solve_dual_hand_ik_core(
            lh_notes, rh_notes, rl, rr,
            lh_opts=IKSolveOptions(q_init=ql_p, lock_wrist=wl_a + np.array([0.0, 0.0, 0.003]), lock_wrist_xy_weight=400.0, lock_wrist_z_weight=24.0, ulnar_flex=ul_l),
            rh_opts=IKSolveOptions(q_init=qr_p, lock_wrist=wr_a + np.array([0.0, 0.0, 0.003]), lock_wrist_xy_weight=400.0, lock_wrist_z_weight=24.0, ulnar_flex=ul_r),
            max_iters=2, interhand_min_dist_m=interhand_min_dist_m,
        )
        ql_h, qr_h, _, _ = self._solve_dual_hand_ik_core(
            lh_notes, rh_notes, hl, hr,
            lh_opts=IKSolveOptions(q_init=ql_r, lock_wrist=wl_a + np.array([0.0, 0.0, 0.012]), lock_wrist_xy_weight=400.0, lock_wrist_z_weight=24.0, ulnar_flex=ul_l),
            rh_opts=IKSolveOptions(q_init=qr_r, lock_wrist=wr_a + np.array([0.0, 0.0, 0.012]), lock_wrist_xy_weight=400.0, lock_wrist_z_weight=24.0, ulnar_flex=ul_r),
            max_iters=2, interhand_min_dist_m=interhand_min_dist_m,
        )
        return (ql_h, ql_r, ql_c, ql_p), (qr_h, qr_r, qr_c, qr_p)

    @staticmethod
    def _add_pair_quad(
        H: np.ndarray, g: np.ndarray, i_pos: int, i_neg: int, w: float, rem: float,
        pos_act: bool, neg_act: bool,
    ) -> None:
        if pos_act and neg_act:
            H[i_pos, i_pos] += w; H[i_neg, i_neg] += w
            H[i_pos, i_neg] -= w; H[i_neg, i_pos] -= w
            g[i_pos] += w * rem; g[i_neg] -= w * rem
        elif pos_act:
            H[i_neg, i_neg] += w; g[i_neg] -= w * rem
        elif neg_act:
            H[i_pos, i_pos] += w; g[i_pos] += w * rem

    @staticmethod
    def _add_ulnar_coupling_terms(
        H: np.ndarray, g: np.ndarray, q_cur: np.ndarray, active_set: set[int],
        tip_pts: list[np.ndarray], stiff34: float, stiff45: float, stiff35: float,
    ) -> None:
        """Inject K_ulnar(u) active-set abduction splay & asymmetric MCP extensor coupling."""
        stiff_map = {3: stiff34, 4: stiff45}
        add_pq = HandIKSolver._add_pair_quad
        for fa, fb, abd_a, abd_b, mcp_a, mcp_b, cb, cs, mb, ms, ws, wh, w_ab, w_ba in _ULNAR_PAIR_SPECS:
            stiff = stiff_map[fa]
            if stiff <= 1e-6:
                continue
            fa_act, fb_act = (fa in active_set), (fb in active_set)
            both_active, any_active = (fa_act and fb_act), (fa_act or fb_act)
            pair_scale = 1.0 if both_active else 0.35
            d_abd = float(q_cur[abd_b] - q_cur[abd_a])
            for thresh, w_base in ((max(0.14, cb - cs * stiff), ws), (max(0.24, mb - ms * stiff), wh)):
                if d_abd > thresh:
                    add_pq(H, g, abd_b, abd_a, w_base * stiff * pair_scale, d_abd - thresh, fb_act, fa_act)
            if both_active and d_abd < -0.18:
                add_pq(H, g, abd_b, abd_a, 8.0 * stiff, d_abd + 0.18, True, True)
            if not any_active:
                continue
            if both_active:
                deadzone, c_scale, diff_ab = max(0.24, 0.46 - 0.20 * stiff), 1.0, float(q_cur[mcp_a] - q_cur[mcp_b])
            else:
                deadzone = max(0.18, 0.40 - 0.22 * stiff) if fa == 3 else max(0.30, 0.54 - 0.24 * stiff)
                passive_z = float(tip_pts[(fb if fa_act else fa) - 1][2])
                z_fade = float(np.clip((passive_z - 0.0195) / 0.0055, 0.0, 1.0)) if passive_z < 0.025 else 1.0
                c_scale = (0.75 if fa == 3 else 0.35) * z_fade
                if c_scale <= 1e-5:
                    continue
                mcp_a_eff = min(float(q_cur[mcp_a]), 0.72) if fa_act else float(q_cur[mcp_a])
                mcp_b_eff = min(float(q_cur[mcp_b]), 0.72) if fb_act else float(q_cur[mcp_b])
                diff_ab = mcp_a_eff - mcp_b_eff
            if diff_ab > deadzone:
                add_pq(H, g, mcp_a, mcp_b, w_ab * stiff * c_scale, diff_ab - deadzone, fa_act, fb_act)
            elif -diff_ab > deadzone:
                add_pq(H, g, mcp_b, mcp_a, w_ba * stiff * c_scale, (-diff_ab) - deadzone, fb_act, fa_act)

        if stiff35 > 1e-6 and (3 in active_set) and (5 in active_set):
            d_abd35, splay35_max = float(q_cur[24] - q_cur[16]), max(0.42, 0.76 - 0.30 * stiff35)
            if d_abd35 > splay35_max:
                add_pq(H, g, 24, 16, 8.0 * stiff35, d_abd35 - splay35_max, True, True)
        for f_u, idx_pip, s_u in ((3, 18, stiff34), (4, 22, max(stiff34, stiff45)), (5, 26, stiff45)):
            if s_u > 1e-6 and f_u in active_set and float(q_cur[idx_pip]) > 1.35:
                w_p = 4.0 * s_u
                H[idx_pip, idx_pip] += w_p
                g[idx_pip] += w_p * (float(q_cur[idx_pip]) - 1.35)

    def _biomechanical_energy(
        self,
        hand: Hand,
        q: np.ndarray,
        notes: list[tuple[int, int]],
        regions: Mapping[int, KeySurfaceRegion],
        chosen_xy: Mapping[int, tuple[float, float]],
    ) -> float:
        rig = self.rig_index.hands[hand]
        K_bio, q_arch = build_biomechanical_precision_matrix({f for f, _ in notes}, rig)
        dq = q - q_arch
        dq[0:2] = 0.0
        e_bio = 0.5 * float(dq @ (K_bio @ dq))
        self.d_ik.qpos[rig.qpos_idx] = q
        mujoco.mj_kinematics(self.model, self.d_ik)
        e_tip = 0.0
        e_reg = 0.0
        for f, _ in notes:
            reg = regions[f]
            cx, cy = chosen_xy[f]
            err = self.d_ik.site_xpos[rig.tip_site_ids[f - 1]] - np.array([cx, cy, reg.contact_z(cy)])
            e_tip += 2500.0 * float(err @ err)
            # Include gentle key longitudinal preference so solo white keys stay on front pad while strained mixed chords enter upper corridors.
            e_reg += 0.025 * reg.w_pref_y * ((cy - reg.y_pref) ** 2)
        return e_bio + e_tip + e_reg

    def solve_ik(
        self, hand: Hand, notes: list[tuple[int, int]], finger_targets: Mapping[int, np.ndarray], *,
        q_init: np.ndarray | None = None, has_black: bool = False, lock_wrist: np.ndarray | None = None,
        lock_wrist_xy_weight: float = 80.0, lock_wrist_z_weight: float = 22.0,
        wrist_prior: np.ndarray | None = None, max_iters: int = 14, tip_weights: Mapping[int, float] | None = None,
        wrist_prior_xy_weight: float = 10.0, q_anchor: np.ndarray | None = None,
        q_anchor_weights: np.ndarray | None = None, ulnar_flex: tuple[float, float] | None = None,
        other_hand_qpos: np.ndarray | None = None, interhand_min_dist_m: float = 0.008,
        wrist_z_prior: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Solve fixed-target IK returning joint configuration qpos."""
        _ = has_black
        q_opt, _ = self._solve_ik_core(
            hand, notes, finger_targets, finger_regions=None,
            opts=IKSolveOptions(
                q_init=q_init, lock_wrist=lock_wrist, lock_wrist_xy_weight=lock_wrist_xy_weight,
                lock_wrist_z_weight=lock_wrist_z_weight, wrist_prior=wrist_prior,
                wrist_prior_xy_weight=wrist_prior_xy_weight, wrist_z_prior=wrist_z_prior,
                max_iters=max_iters, tip_weights=tip_weights, q_anchor=q_anchor,
                q_anchor_weights=q_anchor_weights, ulnar_flex=ulnar_flex,
                other_hand_qpos=other_hand_qpos, interhand_min_dist_m=interhand_min_dist_m,
            ),
        )
        return q_opt

    def solve_ik_with_regions(
        self, hand: Hand, notes: list[tuple[int, int]], finger_regions: Mapping[int, KeySurfaceRegion], *,
        q_init: np.ndarray | None = None, has_black: bool = False, lock_wrist: np.ndarray | None = None,
        lock_wrist_xy_weight: float = 80.0, lock_wrist_z_weight: float = 22.0,
        wrist_prior: np.ndarray | None = None, max_iters: int = 14, tip_weights: Mapping[int, float] | None = None,
        wrist_prior_xy_weight: float = 10.0, q_anchor: np.ndarray | None = None,
        q_anchor_weights: np.ndarray | None = None, ulnar_flex: tuple[float, float] | None = None,
        other_hand_qpos: np.ndarray | None = None, interhand_min_dist_m: float = 0.008,
        wrist_z_prior: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, dict[int, tuple[float, float]]]:
        """Single-stage continuous manifold SQP optimizing (q, c_x, c_y) with branch-free 2-seed fallback."""
        _ = has_black
        opts = IKSolveOptions(
            q_init=q_init, lock_wrist=lock_wrist, lock_wrist_xy_weight=lock_wrist_xy_weight,
            lock_wrist_z_weight=lock_wrist_z_weight, wrist_prior=wrist_prior,
            wrist_prior_xy_weight=wrist_prior_xy_weight, wrist_z_prior=wrist_z_prior,
            max_iters=max_iters, tip_weights=tip_weights, q_anchor=q_anchor,
            q_anchor_weights=q_anchor_weights, ulnar_flex=ulnar_flex,
            other_hand_qpos=other_hand_qpos, interhand_min_dist_m=interhand_min_dist_m,
        )
        q_sol, xy_sol = self._solve_ik_core(hand, notes, None, finger_regions=finger_regions, opts=opts)
        if q_anchor is None and lock_wrist is None and any(
            (not finger_regions[f].is_black) and f >= 2 and xy_sol[f][1] <= -0.115 and finger_regions[f].y_max > -0.105
            for f, _ in notes
        ):
            e1 = self._biomechanical_energy(hand, q_sol, notes, finger_regions, xy_sol)
            if e1 > 0.042:
                high_strain = abs(float(q_sol[5])) > 0.11 or e1 > 0.25
                c_alt: dict[int, np.ndarray] = {}
                changed = False
                for f, midi in notes:
                    reg, (cx, cy) = finger_regions[f], xy_sol[f]
                    if (not reg.is_black) and f >= 2 and cy <= -0.115 and (cy >= -0.132 or high_strain) and reg.y_max > -0.105:
                        kg = self.rig_index.key_geoms[midi - HAND_SIM_MIN_MIDI]
                        rx = kg.rear_center_x_m if kg.rear_center_x_m is not None else reg.x_pref
                        c_alt[f], changed = np.array(reg.project_xy(rx, -0.098), dtype=float), True
                    else:
                        c_alt[f] = np.array([cx, cy], dtype=float)
                if changed:
                    rig = self.rig_index.hands[hand]
                    q_alt_seed = q_sol.copy()
                    q_alt_seed[1] = max(0.165, float(q_sol[1]) - 0.028)
                    q_alt_seed = np.clip(q_alt_seed, rig.q_lo, rig.q_hi)
                    opts2 = IKSolveOptions(
                        q_init=q_alt_seed, c_init=c_alt, wrist_prior=wrist_prior,
                        wrist_prior_xy_weight=wrist_prior_xy_weight, wrist_z_prior=wrist_z_prior,
                        max_iters=max_iters, tip_weights=tip_weights, ulnar_flex=ulnar_flex,
                        other_hand_qpos=other_hand_qpos, interhand_min_dist_m=interhand_min_dist_m,
                    )
                    q2, xy2 = self._solve_ik_core(hand, notes, None, finger_regions=finger_regions, opts=opts2)
                    if self._biomechanical_energy(hand, q2, notes, finger_regions, xy2) + 0.002 < e1:
                        return q2, xy2
        return q_sol, xy_sol

    def build_stage_targets(
        self,
        notes: list[tuple[int, int]],
        regions: Mapping[int, KeySurfaceRegion],
        chosen_xy: Mapping[int, tuple[float, float]],
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
        """Build (hover, ready, contact, press) 3D targets at frozen contact points using lever-arm physics."""
        hover_tgts: dict[int, np.ndarray] = {}
        ready_tgts: dict[int, np.ndarray] = {}
        contact_tgts: dict[int, np.ndarray] = {}
        press_tgts: dict[int, np.ndarray] = {}
        for f, _ in notes:
            reg = regions[f]
            x_m, y_m = chosen_xy[f]
            r_m, z_top = reg.pad_radius_m, reg.z_top
            z_contact = reg.contact_z(y_m)
            # With L3 Jacobian-transpose feedforward (tau_ff) compensating key spring torque, overdrive only needs
            # to cover MuJoCo solimp compliance (~2.6-3.0mm) without double-counting the spring or cheating stiff tests.
            tau_plan = min(reg.bottom_torque_nm, 0.16)
            f_key = key_static_hold_force_n(reg.is_black, reg.y_hinge, y_m, bottom_torque_nm=tau_plan)
            overdrive = min(0.0085, 0.0013 + 0.60 * f_key / _KEY_OVERDRIVE_KEFF_NM)
            hover_tgts[f] = np.array([x_m, y_m, max(z_top + r_m + 0.011, 0.021 + r_m)], dtype=float)
            ready_tgts[f] = np.array([x_m, y_m, z_top + r_m + 0.0010], dtype=float)
            contact_tgts[f] = np.array([x_m, y_m, z_contact], dtype=float)
            press_tgts[f] = np.array([x_m, y_m, z_contact - overdrive], dtype=float)
        return hover_tgts, ready_tgts, contact_tgts, press_tgts

    def build_targets(
        self,
        hand: Hand,
        notes: list[tuple[int, int]],
        *,
        finger_x_offsets: Mapping[int, float] | None = None,
        finger_y_offsets: Mapping[int, float] | None = None,
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray], bool]:
        regions, has_black = self.build_key_regions(
            hand, notes, finger_x_offsets=finger_x_offsets, finger_y_offsets=finger_y_offsets
        )
        pref_xy = {f: (reg.x_pref, reg.y_pref) for f, reg in regions.items()}
        h_t, r_t, c_t, p_t = self.build_stage_targets(notes, regions, pref_xy)
        return h_t, r_t, c_t, p_t, has_black

    def get_posture_pack(
        self,
        hand: Hand,
        notes: list[tuple[int, int]],
        *,
        wrist_prior: np.ndarray | None = None,
        wrist_prior_xy_weight: float = 10.0,
        finger_x_offsets: Mapping[int, float] | None = None,
        finger_y_offsets: Mapping[int, float] | None = None,
        ulnar_flex: tuple[float, float] | None = None,
        other_hand_qpos: np.ndarray | None = None,
        interhand_min_dist_m: float = 0.008,
        wrist_z_prior: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (q_hover, q_ready, q_contact, q_press) from unified single-stage manifold IK."""
        ulnar_norm = normalize_ulnar_flex(ulnar_flex)
        ulnar_bucket = (round(ulnar_norm[0], 2), round(ulnar_norm[1], 2)) if ulnar_norm is not None else None
        prior_bucket = tuple(round(float(v), 3) for v in wrist_prior) if wrist_prior is not None else None
        offset_key = (
            tuple(sorted((int(k), round(float(v) * 10000)) for k, v in finger_x_offsets.items()))
            if finger_x_offsets else (),
            tuple(sorted((int(k), round(float(v) * 10000)) for k, v in finger_y_offsets.items()))
            if finger_y_offsets else (),
        )
        z_bucket = (round(wrist_z_prior[0], 3), round(wrist_z_prior[1], 1)) if wrist_z_prior is not None else None
        use_cache = other_hand_qpos is None
        key = (hand, tuple(sorted(notes)), prior_bucket, round(wrist_prior_xy_weight, 1), offset_key, ulnar_bucket, z_bucket)
        if use_cache and key in self._cache:
            return self._cache[key]

        regions, _ = self.build_key_regions(
            hand, notes, finger_x_offsets=finger_x_offsets, finger_y_offsets=finger_y_offsets
        )
        q_contact, chosen_xy = self.solve_ik_with_regions(
            hand, notes, regions, wrist_prior=wrist_prior, wrist_prior_xy_weight=wrist_prior_xy_weight,
            max_iters=12 if other_hand_qpos is not None else 10, ulnar_flex=ulnar_norm,
            other_hand_qpos=other_hand_qpos, interhand_min_dist_m=interhand_min_dist_m, wrist_z_prior=wrist_z_prior,
        )
        hover_tgts, ready_tgts, _, press_tgts = self.build_stage_targets(notes, regions, chosen_xy)
        wrist_contact = q_contact[0:3].copy()

        q_press = self.solve_ik(
            hand, notes, press_tgts, q_init=q_contact, lock_wrist=wrist_contact,
            lock_wrist_xy_weight=55.0, lock_wrist_z_weight=16.0,
            max_iters=6 if other_hand_qpos is not None else 5, ulnar_flex=ulnar_norm,
            other_hand_qpos=other_hand_qpos, interhand_min_dist_m=interhand_min_dist_m,
        )

        # Fallback to unconstrained manifold solve if wrist_prior prevented reaching key bottom.
        if wrist_prior is not None and other_hand_qpos is None:
            rig = self.rig_index.hands[hand]
            self.d_ik.qpos[rig.qpos_idx] = q_press
            mujoco.mj_kinematics(self.model, self.d_ik)
            max_3d_err = max(
                (float(np.linalg.norm(self.d_ik.site_xpos[rig.tip_site_ids[f - 1]] - press_tgts[f])) for f in press_tgts),
                default=0.0,
            )
            if max_3d_err > 0.007 and other_hand_qpos is None:
                fb_z = (wrist_z_prior[0], wrist_z_prior[1] * 0.25) if wrist_z_prior is not None else None
                fb_pack = self.get_posture_pack(
                    hand, notes, wrist_prior=None, wrist_prior_xy_weight=0.0,
                    finger_x_offsets=finger_x_offsets, finger_y_offsets=finger_y_offsets,
                    ulnar_flex=ulnar_norm, wrist_z_prior=fb_z,
                )
                self.d_ik.qpos[rig.qpos_idx] = fb_pack[3]
                mujoco.mj_kinematics(self.model, self.d_ik)
                fb_err = max(
                    (
                        max(
                            0.0,
                            float(self.d_ik.site_xpos[rig.tip_site_ids[f - 1]][2])
                            - regions[f].contact_z(
                                float(np.clip(self.d_ik.site_xpos[rig.tip_site_ids[f - 1]][1], regions[f].y_min, regions[f].y_max))
                            ),
                        )
                        for f in regions
                    ),
                    default=0.0,
                )
                if fb_err + 0.002 < max_3d_err:
                    self._cache[key] = fb_pack
                    return fb_pack

        wrist_anchor = q_press[0:3].copy()
        q_ready = self.solve_ik(
            hand, notes, ready_tgts, q_init=q_press,
            lock_wrist=wrist_anchor + np.array([0.0, 0.0, 0.003]),
            lock_wrist_xy_weight=500.0, lock_wrist_z_weight=24.0, max_iters=2,
            ulnar_flex=ulnar_norm, other_hand_qpos=other_hand_qpos, interhand_min_dist_m=interhand_min_dist_m,
        )
        q_hover_init = q_ready.copy()
        if other_hand_qpos is None:
            q_hover_init[2] = min(float(self.rig_index.hands[hand].q_hi[2]), float(q_hover_init[2]) + 0.010)
        q_hover = self.solve_ik(
            hand, notes, hover_tgts, q_init=q_hover_init,
            lock_wrist=wrist_anchor + np.array([0.0, 0.0, 0.012]),
            lock_wrist_xy_weight=500.0, lock_wrist_z_weight=24.0,
            max_iters=2 if other_hand_qpos is not None else 1,
            ulnar_flex=ulnar_norm, other_hand_qpos=other_hand_qpos, interhand_min_dist_m=interhand_min_dist_m,
        )

        result = (q_hover, q_ready, q_contact, q_press)
        if use_cache:
            self._cache[key] = result
        return result

    def get_postures(
        self,
        hand: Hand,
        notes: list[tuple[int, int]],
        *,
        wrist_prior: np.ndarray | None = None,
        wrist_prior_xy_weight: float = 10.0,
        ulnar_flex: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_h, q_r, _, q_p = self.get_posture_pack(
            hand, notes, wrist_prior=wrist_prior, wrist_prior_xy_weight=wrist_prior_xy_weight, ulnar_flex=ulnar_flex
        )
        return q_h, q_r, q_p

    def solve_held_transition(
        self, hand: Hand, held_notes: list[tuple[int, int]], all_target_notes: list[tuple[int, int]],
        q_from: np.ndarray, q_to: np.ndarray, alpha: float = 0.5, ulnar_flex: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Compute intermediate posture pinning held fingertip(s) along the continuous key manifold."""
        _ = alpha
        regions, _ = self.build_key_regions(hand, all_target_notes)
        from_xy = {f: (x, y) for f, x, y in self.measure_tip_xy(hand, q_from, held_notes)}
        to_xy = {f: (x, y) for f, x, y in self.measure_tip_xy(hand, q_to, all_target_notes)}
        chosen_xy: dict[int, tuple[float, float]] = {}
        held_fingers = {f for f, _ in held_notes}
        for f, _ in all_target_notes:
            reg = regions[f]
            if f in held_fingers and f in from_xy:
                fx, fy = from_xy[f]
                tx, ty = to_xy.get(f, (fx, fy))
                chosen_xy[f] = reg.project_xy(0.5 * (fx + tx), 0.5 * (fy + ty))
            elif f in to_xy:
                chosen_xy[f] = reg.project_xy(*to_xy[f])
            else:
                chosen_xy[f] = (reg.x_pref, reg.y_pref)

        hover_tgts, _, _, press_tgts = self.build_stage_targets(all_target_notes, regions, chosen_xy)
        mid_tgts: dict[int, np.ndarray] = {}
        tip_weights: dict[int, float] = {}
        for f, _ in held_notes:
            mid_tgts[f] = press_tgts[f] + np.array([0.0, 0.0, -0.0040])
            tip_weights[f] = 4.5
        for f, _ in all_target_notes:
            if f not in held_fingers:
                mid_tgts[f] = np.array(
                    [hover_tgts[f][0], hover_tgts[f][1], max(float(hover_tgts[f][2]) - 0.002, 0.024)], dtype=float
                )
                tip_weights[f] = 2.4

        q_mid_ref = 0.5 * (q_from + q_to)
        w_anchor = np.full(28, 0.02, dtype=float)
        w_anchor[0:8] = 180.0
        for f in range(1, 6):
            sl = slice(8, 12) if f == 1 else slice(12 + (f - 2) * 4, 16 + (f - 2) * 4)
            if f in held_fingers:
                w_anchor[sl] = 0.40
            else:
                w_anchor[sl.start], w_anchor[sl.start + 1], w_anchor[sl.start + 2 : sl.stop] = 0.08, 0.01, 0.20

        return self.solve_ik(
            hand, all_target_notes, mid_tgts, q_init=q_mid_ref.copy(), max_iters=10,
            tip_weights=tip_weights, q_anchor=q_mid_ref, q_anchor_weights=w_anchor, ulnar_flex=ulnar_flex,
        )

    def solve_substitution_bridge(
        self, hand: Hand, notes_during_bridge: list[tuple[int, int]], sub_midi: int,
        f_out: int, f_in: int, q_from: np.ndarray, q_to: np.ndarray,
        finger_x_offsets: Mapping[int, float] | None = None, finger_y_offsets: Mapping[int, float] | None = None,
        ulnar_flex: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Solve simultaneous dual-pad bridge posture for silent finger substitution on the same key."""
        _ = sub_midi
        regions, _ = self.build_key_regions(
            hand, notes_during_bridge, finger_x_offsets=finger_x_offsets, finger_y_offsets=finger_y_offsets
        )
        pref_xy = {f: (reg.x_pref, reg.y_pref) for f, reg in regions.items()}
        _, _, _, press_tgts = self.build_stage_targets(notes_during_bridge, regions, pref_xy)
        bridge_tgts = dict(press_tgts)
        # Separate departing/entering pads gently along Y (and X on white keys only, staying centered on black crowns).
        is_blk_sub = is_black_key(sub_midi)
        sign_sub = (1.0 if f_in > f_out else -1.0) * (1.0 if hand == "RH" else -1.0)
        dx_sub = 0.0 if is_blk_sub else (0.0020 * sign_sub)
        dy_sub = 0.0032 if is_blk_sub else 0.0030
        bridge_tgts[f_out] = press_tgts[f_out] + np.array([-dx_sub, -dy_sub, -0.0032], dtype=float)
        bridge_tgts[f_in] = press_tgts[f_in] + np.array([dx_sub, dy_sub, -0.0032], dtype=float)
        if not is_blk_sub:
            bridge_tgts[f_out][1] = min(float(bridge_tgts[f_out][1]), -0.136)
            bridge_tgts[f_in][1] = min(float(bridge_tgts[f_in][1]), -0.132)
        q_seed = 0.5 * (q_from + q_to)
        tip_weights = {f: (2.4 if f in (f_out, f_in) else 1.5) for f, _ in notes_during_bridge}
        return self.solve_ik(
            hand, notes_during_bridge, bridge_tgts, q_init=q_seed, wrist_prior=q_seed[0:3].copy(),
            wrist_prior_xy_weight=14.0, max_iters=14, tip_weights=tip_weights, ulnar_flex=ulnar_flex,
        )


def compute_key_press_feedforward(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rig: HandRigIndices,
    rig_index: PianoRigIndex,
    active_notes: Sequence[tuple[int, int]],
    *,
    force_scale: float = 1.25,
    jacp_buf: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Jacobian-transpose key-spring feedforward torque tau_ff = sum J_z^T (-scale * f_key(y))."""
    tau_ff = np.zeros(28, dtype=float)
    if not active_notes:
        return tau_ff
    jacp = jacp_buf if jacp_buf is not None else np.zeros((3, model.nv), dtype=float)
    for f, midi in active_notes:
        kg = rig_index.key_geoms[midi - HAND_SIM_MIN_MIDI]
        sid = rig.tip_site_ids[f - 1]
        tip_p = data.site_xpos[sid]
        z_top = kg.z_top_m + (M_HAND_PAD_RADIUS_MM[f] / 1000.0)
        if float(tip_p[2]) > z_top + 0.008:
            continue
        # Never hammer downward onto a tapered 13.3-deg black-key side bevel when pad is >5.6mm off center!
        if kg.is_black and abs(float(tip_p[0]) - kg.center_x_m) > 0.0056:
            continue
        tau_plan = min(kg.bottom_torque_nm, 0.16)
        f_key = key_static_hold_force_n(
            kg.is_black, kg.y_hinge_m, float(tip_p[1]), bottom_torque_nm=tau_plan
        )
        eff_scale = force_scale * (1.32 if kg.is_black else 1.0)
        mujoco.mj_jacSite(model, data, jacp, None, sid)
        tau_ff += (-eff_scale * f_key) * jacp[2, rig.dof_slice]
    return tau_ff


_CTRL_BUF1 = np.empty(28, dtype=np.float64)
_CTRL_BUF2 = np.empty(28, dtype=np.float64)


def apply_hand_impedance_control(
    data: mujoco.MjData,
    rig: HandRigIndices,
    q_des: np.ndarray,
    qd_des: np.ndarray,
    tau_ff: np.ndarray | None = None,
) -> None:
    """Drive MuJoCo actuators with gravity/Coriolis compensation, critically damped PD, and optional tau_ff."""
    q_sl = rig.qpos_slice
    d_sl = rig.dof_slice
    np.subtract(q_des, data.qpos[q_sl], out=_CTRL_BUF1)
    np.multiply(_CTRL_BUF1, rig.kp, out=_CTRL_BUF1)
    np.subtract(qd_des, data.qvel[d_sl], out=_CTRL_BUF2)
    np.multiply(_CTRL_BUF2, rig.kd, out=_CTRL_BUF2)
    np.add(_CTRL_BUF1, _CTRL_BUF2, out=_CTRL_BUF1)
    np.add(_CTRL_BUF1, data.qfrc_bias[d_sl], out=_CTRL_BUF1)
    if tau_ff is not None:
        np.add(_CTRL_BUF1, tau_ff, out=_CTRL_BUF1)
    data.ctrl[rig.act_slice] = _CTRL_BUF1
