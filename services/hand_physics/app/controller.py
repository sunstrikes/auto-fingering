"""Biomechanical OSQP inverse kinematics and MuJoCo impedance/PD actuator controller."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import inspect
import mujoco
import numpy as np
import osqp
from scipy import sparse

try:
    osqp.OSQP(algebra="builtin")
    _OSQP_KWARGS: dict[str, object] = {"algebra": "builtin"}
except TypeError:
    _OSQP_KWARGS = {}

_OSQP_SOLVE_KWARGS: dict[str, object] = (
    {"raise_error": False}
    if "raise_error" in inspect.signature(osqp.OSQP.solve).parameters
    else {}
)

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

# Canonical anatomical X offsets of fingertips from wrist_tx at neutral rest (LH positive sign, RH mirrored).
_FINGER_REST_X_OFFSET_M: dict[int, float] = {
    1: 0.068,
    2: 0.022,
    3: 0.001,
    4: -0.019,
    5: -0.038,
}

# Target SVG Y (m from fallboard rear): keep inner white fingers forward of black-key fronts (117.5 mm).
_WHITE_TARGET_Y_SVG_M: dict[int, float] = {
    1: 0.151,
    2: 0.143,
    3: 0.141,
    4: 0.143,
    5: 0.146,
}
_BLACK_TARGET_Y_SVG_M: dict[int, float] = {
    1: 0.108,
    2: 0.097,
    3: 0.093,
    4: 0.096,
    5: 0.094,
}

# Distal phalanx lengths (distal_site -> tip_site, m) matching services/hand_physics/assets/piano_hands_m.xml.
_DISTAL_PHALANX_LEN_M: dict[int, float] = {
    2: 0.0180,
    3: 0.0199,
    4: 0.0187,
    5: 0.0154,
}

# Inactive finger abduction fan (radians) keeping raised fingers separated and clear of active neighbors.
_INACTIVE_ABD_RAD: dict[int, float] = {
    2: 0.0,
    3: 0.0,
    4: 0.0,
    5: 0.14,
}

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
    # Slightly firmer pinky drive helps short 5th finger reach full travel without bounce.
    kp[24:28] *= 1.20
    kd[24:28] = _BASE_KD_28[24:28] * 0.68
    return kp, kd


_CRIT_KP, _CRIT_KD = _critically_damped_gains()


@dataclass(frozen=True)
class HandRigIndices:
    """Resolved MuJoCo joint, DOF, actuator, limit, and site indices for one hand."""

    hand: Hand
    qpos_idx: np.ndarray
    dof_idx: np.ndarray
    act_idx: np.ndarray
    q_lo: np.ndarray
    q_hi: np.ndarray
    ref_qpos: np.ndarray
    tip_site_ids: tuple[int, ...]
    distal_site_ids: tuple[int, ...]
    wrist_site_id: int
    kp: np.ndarray
    kd: np.ndarray


@dataclass(frozen=True)
class KeyGeometry:
    """Physical key surface envelope and hinge geometry extracted directly from MJCF."""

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
    rear_x_min_m: float | None = None
    rear_x_max_m: float | None = None
    rear_center_x_m: float | None = None
    rear_left_wall_m: float = 0.0
    rear_right_wall_m: float = 0.0
    rear_avail_radius_m: float = 0.0
    neighbor_black_x: tuple[tuple[float, float], ...] = ()
    neighbor_black_front_y_m: float = -0.1175


@dataclass(frozen=True)
class KeySurfaceRegion:
    """Convex feasible contact box on a piano key surface in MuJoCo world coordinates (m)."""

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
    in_rear_corridor: bool = False

    def lever_ratio(self, y_m: float) -> float:
        """Ratio of effective contact lever arm at y_m to nominal front-edge lever arm."""
        return max(0.45, min(1.0, (self.y_hinge - y_m) / self.lever_m))

    def contact_z(self, y_m: float) -> float:
        """Exact fingertip-center Z when the hinged key rests on its bottom stop at depth y_m."""
        return self.z_top - self.travel * self.lever_ratio(y_m) + self.pad_radius_m

    def z_slope_y(self) -> float:
        """Partial derivative d(contact_z)/d(y_m) along the depressed key slope."""
        return self.travel / self.lever_m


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

    @classmethod
    def from_model(cls, model: mujoco.MjModel) -> PianoRigIndex:
        hands: dict[Hand, HandRigIndices] = {}
        dp_geom_to_hand_finger: dict[int, tuple[Hand, int]] = {}
        geom_to_hand: dict[int, Hand] = {}

        for hand in ("LH", "RH"):
            prefix = hand.lower()
            qpos_list: list[int] = []
            dof_list: list[int] = []
            act_list: list[int] = []
            lo_list: list[float] = []
            hi_list: list[float] = []
            ref_list: list[float] = []

            for jname in M_HAND_JOINT_NAMES:
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_{jname}")
                aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{prefix}_{jname}")
                if jid < 0 or aid < 0:
                    raise RuntimeError(f"Missing MJCF joint/actuator for {prefix}_{jname}")
                qpos_list.append(int(model.jnt_qposadr[jid]))
                dof_list.append(int(model.jnt_dofadr[jid]))
                act_list.append(int(aid))
                lo_list.append(float(model.jnt_range[jid, 0]))
                hi_list.append(float(model.jnt_range[jid, 1]))
                ref_list.append(float(model.qpos0[model.jnt_qposadr[jid]]))

            tip_sites = tuple(
                int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_f{f}_tip"))
                for f in range(1, 6)
            )
            distal_sites = tuple(
                int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_f{f}_distal"))
                for f in range(1, 6)
            )
            wrist_sid = int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_wrist_site")
            )

            hands[hand] = HandRigIndices(
                hand=hand,
                qpos_idx=np.array(qpos_list, dtype=np.intp),
                dof_idx=np.array(dof_list, dtype=np.intp),
                act_idx=np.array(act_list, dtype=np.intp),
                q_lo=np.array(lo_list, dtype=float),
                q_hi=np.array(hi_list, dtype=float),
                ref_qpos=np.array(ref_list, dtype=float),
                tip_site_ids=tip_sites,
                distal_site_ids=distal_sites,
                wrist_site_id=wrist_sid,
                kp=_CRIT_KP.copy(),
                kd=_CRIT_KD.copy(),
            )

            for f in range(1, 6):
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}_f{f}_dp_col")
                if gid >= 0:
                    dp_geom_to_hand_finger[int(gid)] = (hand, f)

            for gid in range(model.ngeom):
                gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
                if gname and gname.startswith(f"{prefix}_"):
                    geom_to_hand[gid] = hand

        key_qpos = np.zeros(HAND_SIM_KEY_COUNT, dtype=np.intp)
        key_lever = np.zeros(HAND_SIM_KEY_COUNT, dtype=float)
        key_geom_to_midi: dict[int, int] = {}
        d_ref = mujoco.MjData(model)
        mujoco.mj_forward(model, d_ref)
        raw_geoms: list[KeyGeometry] = []
        for midi in range(HAND_SIM_MIN_MIDI, HAND_SIM_MAX_MIDI + 1):
            idx = midi - HAND_SIM_MIN_MIDI
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"key_{midi}_hinge")
            if jid < 0:
                raise RuntimeError(f"Missing MJCF key joint key_{midi}_hinge")
            key_qpos[idx] = int(model.jnt_qposadr[jid])
            black = is_black_key(midi)
            lever_mm = 135.0 if black else 175.0
            key_lever[idx] = lever_mm
            for suffix in ("geom", "front_geom", "rear_geom"):
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"key_{midi}_{suffix}")
                if gid >= 0:
                    key_geom_to_midi[int(gid)] = midi

            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"key_{midi}")
            y_hinge_m = float(d_ref.xpos[bid][1]) if bid >= 0 else (0.0175 if black else 0.016375)
            center_x_m = key_x_mm(midi) / 1000.0
            if black:
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"key_{midi}_geom")
                gp = d_ref.geom_xpos[gid]
                gs = model.geom_size[gid]
                raw_geoms.append(
                    KeyGeometry(
                        midi=midi,
                        is_black=True,
                        center_x_m=center_x_m,
                        y_hinge_m=y_hinge_m,
                        lever_m=lever_mm / 1000.0,
                        z_top_m=float(gp[2] + gs[2]),
                        travel_m=0.008,
                        x_min_m=float(gp[0] - gs[0]),
                        x_max_m=float(gp[0] + gs[0]),
                        y_min_m=float(gp[1] - gs[1]),
                        y_max_m=float(gp[1] + gs[1]),
                    )
                )
            else:
                fgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"key_{midi}_front_geom")
                rgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"key_{midi}_rear_geom")
                fgp = d_ref.geom_xpos[fgid]
                fgs = model.geom_size[fgid]
                rear_x_min: float | None = None
                rear_x_max: float | None = None
                if rgid >= 0:
                    rgp = d_ref.geom_xpos[rgid]
                    rgs = model.geom_size[rgid]
                    rear_x_min = float(rgp[0] - rgs[0])
                    rear_x_max = float(rgp[0] + rgs[0])
                raw_geoms.append(
                    KeyGeometry(
                        midi=midi,
                        is_black=False,
                        center_x_m=center_x_m,
                        y_hinge_m=y_hinge_m,
                        lever_m=lever_mm / 1000.0,
                        z_top_m=float(fgp[2] + fgs[2]),
                        travel_m=0.010,
                        x_min_m=float(fgp[0] - fgs[0]),
                        x_max_m=float(fgp[0] + fgs[0]),
                        y_min_m=float(fgp[1] - fgs[1]),
                        y_max_m=float(fgp[1] + fgs[1]),
                        rear_x_min_m=rear_x_min,
                        rear_x_max_m=rear_x_max,
                    )
                )

        key_geoms_list: list[KeyGeometry] = []
        for idx, kg in enumerate(raw_geoms):
            if kg.is_black:
                key_geoms_list.append(kg)
                continue
            nb_boxes: list[tuple[float, float]] = []
            nb_front_y = -0.1175
            for nb_idx in (idx - 1, idx + 1):
                if 0 <= nb_idx < len(raw_geoms) and raw_geoms[nb_idx].is_black:
                    nb_kg = raw_geoms[nb_idx]
                    nb_boxes.append((nb_kg.x_min_m, nb_kg.x_max_m))
                    nb_front_y = min(nb_front_y, nb_kg.y_min_m)
            rear_cx: float | None = None
            rear_avail_r = 0.0
            l_wall = 0.0
            r_wall = 0.0
            if kg.rear_x_min_m is not None and kg.rear_x_max_m is not None:
                rear_cx = 0.5 * (kg.rear_x_min_m + kg.rear_x_max_m)
                if idx > 0:
                    l_nb = raw_geoms[idx - 1]
                    l_wall = l_nb.x_max_m if l_nb.is_black else (
                        l_nb.rear_x_max_m if l_nb.rear_x_max_m is not None else l_nb.x_max_m
                    )
                else:
                    l_wall = kg.rear_x_min_m - 0.010
                if idx + 1 < len(raw_geoms):
                    r_nb = raw_geoms[idx + 1]
                    r_wall = r_nb.x_min_m if r_nb.is_black else (
                        r_nb.rear_x_min_m if r_nb.rear_x_min_m is not None else r_nb.x_min_m
                    )
                else:
                    r_wall = kg.rear_x_max_m + 0.010
                rear_avail_r = max(0.0, min(rear_cx - l_wall, r_wall - rear_cx))
            key_geoms_list.append(
                KeyGeometry(
                    midi=kg.midi,
                    is_black=False,
                    center_x_m=kg.center_x_m,
                    y_hinge_m=kg.y_hinge_m,
                    lever_m=kg.lever_m,
                    z_top_m=kg.z_top_m,
                    travel_m=kg.travel_m,
                    x_min_m=kg.x_min_m,
                    x_max_m=kg.x_max_m,
                    y_min_m=kg.y_min_m,
                    y_max_m=kg.y_max_m,
                    rear_x_min_m=kg.rear_x_min_m,
                    rear_x_max_m=kg.rear_x_max_m,
                    rear_center_x_m=rear_cx,
                    rear_left_wall_m=l_wall,
                    rear_right_wall_m=r_wall,
                    rear_avail_radius_m=rear_avail_r,
                    neighbor_black_x=tuple(nb_boxes),
                    neighbor_black_front_y_m=nb_front_y,
                )
            )

        return cls(
            hands=hands,
            key_qpos_adr=key_qpos,
            key_lever_mm=key_lever,
            key_geom_to_midi=key_geom_to_midi,
            dp_geom_to_hand_finger=dp_geom_to_hand_finger,
            geom_to_hand=geom_to_hand,
            key_geoms=tuple(key_geoms_list),
        )


def make_resting_qpos(rig: HandRigIndices, wrist_tx_override: float | None = None) -> np.ndarray:
    """High, collision-free resting hover posture above all white and black keys."""
    q = rig.ref_qpos.copy()
    if wrist_tx_override is not None:
        q[0] = wrist_tx_override
    q[1] = 0.240
    q[2] = 0.095
    q[3:6] = [0.0, 0.0, 0.0]
    q[6:12] = [0.08, 0.12, -0.10, 0.10, 0.15, 0.15]
    for f_i, base in enumerate((12, 16, 20, 24), start=2):
        q[base : base + 4] = [_INACTIVE_ABD_RAD[f_i], -0.14, 0.72, 0.38]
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
    """Build a collision-safe convex contact box on one key derived from MJCF geometry."""
    r_m = M_HAND_PAD_RADIUS_MM[finger] / 1000.0
    if kg.is_black:
        # Keep black-key contact well inside the +-6.9 mm top flat so fast leaps never roll off the edge.
        half_x = min(0.0018, max(0.0012, 0.5 * (kg.x_max_m - kg.x_min_m) - 0.55 * r_m))
        x_lo = kg.center_x_m - half_x
        x_hi = kg.center_x_m + half_x
        # Stay safely behind black-key front cliff (+8.0 mm) and forward of fallboard (-72 mm).
        y_lo = kg.y_min_m + 0.0080
        y_hi = -0.072
        x_pref = kg.center_x_m
        y_pref = -_BLACK_TARGET_Y_SVG_M[finger]
        w_pref_x = 180.0
        w_pref_y = 10.0
    else:
        # Adjacent white-key edge is 12.2 mm from key center (23.5 mm pitch - 11.3 mm half-width).
        # Reserve pad radius + 3.8 mm capsule-tilt/PD margin so fingers never scrape adjacent white keys.
        half_x = min(0.0022, max(0.0010, 0.0122 - r_m - 0.0038))
        if finger == 1:
            # Thumb f1_dp_col extends 26 mm toward the palm (+X on RH, -X on LH): never shift palm-ward,
            # while allowing slight outward reach away from the palm on wide spans.
            if hand == "RH":
                x_lo = kg.center_x_m - 0.0032
                x_hi = kg.center_x_m
            else:
                x_lo = kg.center_x_m
                x_hi = kg.center_x_m + 0.0032
        else:
            x_lo = kg.center_x_m - half_x
            x_hi = kg.center_x_m + half_x
        # Stay cleanly inside wide front pad: 3.6 mm behind front cliff, and far enough forward of flanking
        # black keys that curled distal joints (+8-10 mm deeper in +Y than tip) clear the -117.5 mm wall.
        y_lo = kg.y_min_m + 0.0036
        y_hi = (kg.neighbor_black_front_y_m - r_m - 0.0095) if kg.neighbor_black_x else -0.100
        if y_hi < y_lo + 0.004:
            y_hi = y_lo + 0.004
        x_pref = kg.center_x_m
        y_pref = -_WHITE_TARGET_Y_SVG_M[finger]
        w_pref_x = 150.0
        w_pref_y = 10.0

    # Honor explicit planner offsets (silent substitution separation, dual-hand deconfliction).
    if x_offset != 0.0 or tight_box:
        x_pref = float(np.clip(x_pref + x_offset, kg.x_min_m + 0.001, kg.x_max_m - 0.001))
        tol_x = 0.0010 if tight_box else 0.0014
        x_lo = max(kg.x_min_m + 0.001, x_pref - tol_x)
        x_hi = min(kg.x_max_m - 0.001, x_pref + tol_x)
    if y_offset_svg != 0.0 or tight_box:
        y_pref = float(np.clip(y_pref - y_offset_svg, -0.156, -0.060))
        tol_y = 0.0016 if tight_box else 0.0024
        y_lo = max(-0.156, y_pref - tol_y)
        y_hi = min(-0.060, y_pref + tol_y)

    x_pref = float(np.clip(x_pref, x_lo, x_hi))
    y_pref = float(np.clip(y_pref, y_lo, y_hi))
    return KeySurfaceRegion(
        midi=kg.midi,
        finger=finger,
        is_black=kg.is_black,
        x_min=x_lo,
        x_max=x_hi,
        y_min=y_lo,
        y_max=y_hi,
        x_pref=x_pref,
        y_pref=y_pref,
        z_top=kg.z_top_m,
        travel=kg.travel_m,
        y_hinge=kg.y_hinge_m,
        lever_m=kg.lever_m,
        pad_radius_m=r_m,
        w_pref_x=w_pref_x,
        w_pref_y=w_pref_y,
        in_rear_corridor=False,
    )


def _build_upper_corridor_region(kg: KeyGeometry, finger: int) -> KeySurfaceRegion | None:
    """Build upper white-key corridor box (rear_geom) when MJCF geometry clears the finger pad cleanly.

    White keys have an L/T-shaped surface: front_geom (wide front pad) union rear_geom (narrow upper strip).
    Single-flanked white keys (C, E, F, B, C8) have 13.7-14.0 mm rear width (avail radius 7.31-7.45 mm),
    allowing non-thumb fingers with sufficient lateral clearance to step comfortably into the upper key zone
    alongside neighboring black keys instead of curling backward onto the front pad.
    """
    if kg.is_black or finger == 1 or kg.rear_center_x_m is None:
        return None
    if len(kg.neighbor_black_x) > 1:
        # Avoid double-walled black-key canyons (D, G, A) where lateral dynamic margin is tight on both sides.
        return None
    r_m = M_HAND_PAD_RADIUS_MM[finger] / 1000.0
    if kg.rear_avail_radius_m < r_m + 0.00075:
        return None
    rear_cx = kg.rear_center_x_m
    half_x = min(0.0005, max(0.00015, kg.rear_avail_radius_m - r_m - 0.00065))
    return KeySurfaceRegion(
        midi=kg.midi,
        finger=finger,
        is_black=False,
        x_min=rear_cx - half_x,
        x_max=rear_cx + half_x,
        y_min=-0.145,
        y_max=-0.100,
        x_pref=rear_cx,
        y_pref=-0.108,
        z_top=kg.z_top_m,
        travel=kg.travel_m,
        y_hinge=kg.y_hinge_m,
        lever_m=kg.lever_m,
        pad_radius_m=r_m,
        w_pref_x=450.0,
        w_pref_y=6.0,
        in_rear_corridor=True,
    )


def _make_nominal_playing_qpos(
    rig: HandRigIndices,
    notes: list[tuple[int, int]],
    has_black: bool,
) -> np.ndarray:
    """Biomechanical nominal posture recruiting forearm roll, CMC4/5 arch, and thumb opposition."""
    q = rig.ref_qpos.copy()
    sign = 1.0 if rig.hand == "LH" else -1.0
    span_semitones = (max(m for _, m in notes) - min(m for _, m in notes)) if len(notes) > 1 else 0
    wide_span = span_semitones >= 7
    has_white = any(not is_black_key(m) for _, m in notes)

    if notes:
        est_tx = [key_x_mm(midi) / 1000.0 - sign * _FINGER_REST_X_OFFSET_M[f] for f, midi in notes]
        q[0] = float(np.mean(est_tx))
        active_fs = {f for f, _ in notes}
        if wide_span and 1 in active_fs and 5 in active_fs:
            # Thumb has greater abduction span than pinky; shift palm slightly toward pinky on 1-5 spans.
            q[0] += 0.012 if rig.hand == "RH" else -0.012
        mean_pref_y = float(
            np.mean([
                -(_BLACK_TARGET_Y_SVG_M[f] if is_black_key(m) else _WHITE_TARGET_Y_SVG_M[f])
                for f, m in notes
            ])
        )
        q[1] = float(np.clip(0.112 - mean_pref_y, 0.214, 0.264))
    else:
        q[1] = 0.260

    q[2] = 0.062 if (has_black and not has_white) else (0.060 if has_black else (0.056 if (wide_span and len(notes) >= 3) else 0.058))

    # Forearm roll (symmetric across LH/RH): +roll lowers f1 / raises f4-f5; -roll raises f1 / lowers f4-f5.
    black_fingers = [f for f, m in notes if is_black_key(m)]
    roll_nom = 0.0
    if any(f == 1 for f in black_fingers) and not any(f in (4, 5) for f in black_fingers):
        roll_nom = -0.08
    elif any(f in (4, 5) for f in black_fingers) and not any(f == 1 for f in black_fingers):
        roll_nom = 0.08 if span_semitones < 13 else -0.02
    elif wide_span and len(notes) >= 3:
        roll_nom = -0.05

    pitch_nom = 0.11 if has_black else (0.04 if (wide_span and len(notes) <= 2) else 0.10)
    q[3:6] = [roll_nom, pitch_nom, 0.0]

    # Palm arch (cmc4_flex, cmc5_flex): flatten on wide octaves/4-note spans, cup slightly on compact shapes.
    cmc_arch = 0.00 if wide_span else (0.04 if len(notes) >= 3 else 0.10)
    thumb_abd_nom = 0.35 if wide_span else 0.08
    q[6:12] = [cmc_arch, cmc_arch + 0.02, thumb_abd_nom, 0.22, 0.22, 0.22]

    for f_i, base in enumerate((12, 16, 20, 24), start=2):
        q[base : base + 4] = [_INACTIVE_ABD_RAD[f_i], 0.32, 0.72, 0.42]
    return np.clip(q, rig.q_lo, rig.q_hi)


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
    """Compute scalar biomechanical strain energy from ulnar juncturae tendinum coupling on 28-DoF pose `q`.

    Uses empirically verified `piano_hands_m.xml` joint conventions (identical for LH & RH):
      - `+mcp_abd` (indices 16, 20, 24 for f3, f4, f5) moves ulnarward -> splay = q[b] - q[a].
      - `+mcp_flex` (indices 17, 21, 25) flexes downward toward keybed; `-mcp_flex` lifts dorsally.
    Returns strictly `0.0` when `ulnar_flex` is `None` or `(1.0, 1.0)`.
    """
    norm = normalize_ulnar_flex(ulnar_flex)
    if norm is None:
        return 0.0
    s34 = 1.0 - norm[0]
    s45 = 1.0 - norm[1]
    s35 = 0.6 * s34 + 0.4 * s45
    energy = 0.0

    # 1. Abduction splay & reverse crossover energy (calibrated to MJCF neutral fan)
    for fa, fb, abd_a, abd_b, stiff, comf_base, comf_slope, max_base, max_slope, w_soft, w_hard in (
        (3, 4, 16, 20, s34, 0.24, 0.10, 0.44, 0.20, 2.8, 22.0),
        (4, 5, 20, 24, s45, 0.28, 0.12, 0.50, 0.22, 2.2, 16.0),
    ):
        if stiff <= 1e-6:
            continue
        both_act = active_fingers is None or ((fa in active_fingers) and (fb in active_fingers))
        any_act = active_fingers is None or ((fa in active_fingers) or (fb in active_fingers))
        if not any_act:
            continue
        p_scale = 1.0 if both_act else 0.20
        d_abd = float(q[abd_b] - q[abd_a])
        splay_comf = max(0.14, comf_base - comf_slope * stiff)
        splay_max = max(0.24, max_base - max_slope * stiff)
        if d_abd > splay_comf:
            energy += w_soft * stiff * p_scale * ((d_abd - splay_comf) ** 2)
        if d_abd > splay_max:
            energy += w_hard * stiff * p_scale * ((d_abd - splay_max) ** 2)
        if both_act and d_abd < -0.18:
            energy += 10.0 * stiff * ((-0.18 - d_abd) ** 2)

    if s35 > 1e-6 and (active_fingers is None or ((3 in active_fingers) and (5 in active_fingers))):
        d_abd35 = float(q[24] - q[16])
        splay35_max = max(0.42, 0.76 - 0.30 * s35)
        if d_abd35 > splay35_max:
            energy += 10.0 * s35 * ((d_abd35 - splay35_max) ** 2)

    # 2. Asymmetric extensor tendon coupling (juncturae tendinum) across MCP flexion differences
    for fa, fb, mcp_a, mcp_b, stiff, w_a_down_b_up, w_b_down_a_up in (
        (3, 4, 17, 21, s34, 4.5, 3.0),
        (4, 5, 21, 25, s45, 2.2, 3.6),
    ):
        if stiff <= 1e-6:
            continue
        both_act = active_fingers is None or ((fa in active_fingers) and (fb in active_fingers))
        any_act = active_fingers is None or ((fa in active_fingers) or (fb in active_fingers))
        if not any_act:
            continue
        if both_act:
            deadzone = max(0.24, 0.46 - 0.20 * stiff)
            c_scale = 1.0
        else:
            deadzone = max(0.32, 0.56 - 0.20 * stiff) if (fa == 3 and fb == 4) else max(0.42, 0.68 - 0.20 * stiff)
            c_scale = 0.25 if (fa == 3 and fb == 4) else 0.12
        diff_ab = float(q[mcp_a] - q[mcp_b])
        if diff_ab > deadzone:
            energy += w_a_down_b_up * stiff * c_scale * ((diff_ab - deadzone) ** 2)
        elif -diff_ab > deadzone:
            energy += w_b_down_a_up * stiff * c_scale * (((-diff_ab) - deadzone) ** 2)

    return float(energy)


class HandIKSolver:
    """OSQP damped quadratic-program IK solver with convex key-surface contact regions."""

    def __init__(self, model: mujoco.MjModel, rig_index: PianoRigIndex) -> None:
        self.model = model
        self.rig_index = rig_index
        self.d_ik = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv), dtype=float)
        self._A_by_dim: dict[int, sparse.csc_matrix] = {
            28 + 2 * k: sparse.eye(28 + 2 * k, format="csc") for k in range(6)
        }
        self._cache: dict[
            tuple[
                Hand,
                tuple[tuple[int, int], ...],
                tuple[float, float, float] | None,
                float,
                tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]],
            ],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ] = {}
        self._layered_cache: dict[
            tuple[object, ...],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ] = {}

    def build_key_regions(
        self,
        hand: Hand,
        notes: list[tuple[int, int]],
        *,
        finger_x_offsets: Mapping[int, float] | None = None,
        finger_y_offsets: Mapping[int, float] | None = None,
    ) -> tuple[dict[int, KeySurfaceRegion], bool]:
        """Build feasible key-surface contact boxes for active (finger, midi) notes."""
        has_black = any(is_black_key(midi) for _, midi in notes)
        same_key_bridge = len({m for _, m in notes}) < len(notes)
        regions: dict[int, KeySurfaceRegion] = {}
        for f, midi in notes:
            kg = self.rig_index.key_geoms[midi - HAND_SIM_MIN_MIDI]
            x_off = float(finger_x_offsets[f]) if (finger_x_offsets and f in finger_x_offsets) else 0.0
            y_off = float(finger_y_offsets[f]) if (finger_y_offsets and f in finger_y_offsets) else 0.0
            regions[f] = _build_key_surface_region(
                hand,
                kg,
                f,
                x_offset=x_off,
                y_offset_svg=y_off,
                tight_box=same_key_bridge,
            )
        return regions, has_black

    def measure_tip_xy(
        self,
        hand: Hand,
        qpos: np.ndarray,
        notes: list[tuple[int, int]],
    ) -> tuple[tuple[int, float, float], ...]:
        """Evaluate world fingertip (x_m, y_m) via forward kinematics for active notes."""
        rig = self.rig_index.hands[hand]
        self.d_ik.qpos[rig.qpos_idx] = qpos
        mujoco.mj_kinematics(self.model, self.d_ik)
        return tuple(
            (
                f,
                float(self.d_ik.site_xpos[rig.tip_site_ids[f - 1]][0]),
                float(self.d_ik.site_xpos[rig.tip_site_ids[f - 1]][1]),
            )
            for f, _ in notes
        )

    def _solve_ik_core(
        self,
        hand: Hand,
        notes: list[tuple[int, int]],
        finger_targets: Mapping[int, np.ndarray] | None,
        *,
        finger_regions: Mapping[int, KeySurfaceRegion] | None = None,
        q_init: np.ndarray | None = None,
        has_black: bool = False,
        lock_wrist: np.ndarray | None = None,
        lock_wrist_xy_weight: float = 80.0,
        lock_wrist_z_weight: float = 22.0,
        wrist_prior: np.ndarray | None = None,
        max_iters: int = 24,
        tip_weights: Mapping[int, float] | None = None,
        wrist_prior_xy_weight: float = 10.0,
        q_anchor: np.ndarray | None = None,
        q_anchor_weights: np.ndarray | None = None,
        ulnar_flex: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, dict[int, tuple[float, float]]]:
        rig = self.rig_index.hands[hand]
        q_nom = _make_nominal_playing_qpos(rig, notes, has_black)
        q_cur = np.clip(q_init.copy() if q_init is not None else q_nom.copy(), rig.q_lo, rig.q_hi)
        ulnar_norm = normalize_ulnar_flex(ulnar_flex)
        stiff34 = 0.0 if ulnar_norm is None else (1.0 - ulnar_norm[0])
        stiff45 = 0.0 if ulnar_norm is None else (1.0 - ulnar_norm[1])
        stiff35 = 0.6 * stiff34 + 0.4 * stiff45
        has_ulnar_stiffness = (stiff34 > 1e-6) or (stiff45 > 1e-6)

        span_semitones = (max(m for _, m in notes) - min(m for _, m in notes)) if len(notes) > 1 else 0
        wide_span = span_semitones >= 7
        has_white = any(not is_black_key(m) for _, m in notes)
        notes_by_f = {f: m for f, m in notes}

        active_set = set(finger_regions.keys()) if finger_regions is not None else set(
            finger_targets.keys() if finger_targets is not None else ()
        )
        region_fingers = sorted(finger_regions.keys()) if finger_regions is not None else []
        region_col: dict[int, int] = {f: 28 + 2 * i for i, f in enumerate(region_fingers)}
        n_vars = 28 + 2 * len(region_fingers)
        A_mat = self._A_by_dim[n_vars]

        c_cur: dict[int, np.ndarray] = {}
        if finger_regions is not None:
            for f in region_fingers:
                reg = finger_regions[f]
                c_cur[f] = np.array([reg.x_pref, reg.y_pref], dtype=float)
        elif finger_targets is not None:
            for f, tgt in finger_targets.items():
                c_cur[f] = np.array([float(tgt[0]), float(tgt[1])], dtype=float)

        w_z_reg = (
            110.0
            if len(notes) <= 1
            else (
                110.0
                if (wide_span and not has_black and len(notes) <= 2)
                else (32.0 if (has_black and has_white) else 45.0)
            )
        )
        w_reg = np.full(28, 0.008, dtype=float)
        w_reg[0:3] = [0.005, 0.08, w_z_reg]
        w_reg[3:6] = [
            0.45 if (has_black or wide_span) else 0.18,
            0.35 if (wide_span and not has_black and len(notes) <= 2) else (0.28 if (has_black and has_white) else 0.08),
            0.50 if (has_black or wide_span) else 0.18,
        ]
        # Free palm arch cupping (cmc4/5) and thumb CMC1 saddle opposition to optimize hand span.
        w_reg[6:8] = [0.015, 0.015]
        w_reg[8:10] = [0.006, 0.012]
        for base in (12, 16, 20, 24):
            w_reg[base] = 0.085 if len(notes) >= 2 else 0.025

        if q_anchor is not None:
            q_nom = np.clip(q_anchor.copy(), rig.q_lo, rig.q_hi)
            if q_anchor_weights is not None:
                w_reg = q_anchor_weights.copy()
        elif lock_wrist is not None:
            q_nom[0:3] = lock_wrist
            w_reg[0:3] = [lock_wrist_xy_weight, lock_wrist_xy_weight, lock_wrist_z_weight]
        elif wrist_prior is not None:
            q_nom[0:2] = wrist_prior[0:2]
            w_reg[0:3] = [wrist_prior_xy_weight, wrist_prior_xy_weight, w_z_reg]

        same_key_bridge = len({m for _, m in notes}) < len(notes)
        for f in range(1, 6):
            if q_anchor is None and f not in active_set:
                if f == 1:
                    if 2 in active_set and has_black:
                        q_nom[8], q_nom[9], q_nom[10], q_nom[11] = 0.05, -0.32, -0.05, 0.05
                    else:
                        q_nom[8], q_nom[9], q_nom[10] = -0.24, -0.28, 0.15
                else:
                    base = 12 + (f - 2) * 4
                    w_reg[base + 1] = 0.80
                    tight_curl = has_black and not has_white
                    compact_white = (not has_black) and (not wide_span) and len(notes) <= 2
                    wide_white_pair = (not has_black) and wide_span and len(notes) <= 2
                    trailing_ulnar = (
                        len(notes) >= 2
                        and f in (4, 5)
                        and (f - 1 in active_set or (f == 5 and 3 in active_set and 4 not in active_set))
                        and all(ff not in active_set for ff in range(f, 6))
                    )
                    inner_mixed_bridge = (
                        len(notes) >= 3
                        and has_black
                        and has_white
                        and f in (2, 3)
                        and any(ff < f for ff in active_set)
                        and any(ff > f for ff in active_set)
                    )
                    natural_curl = tight_curl or trailing_ulnar or inner_mixed_bridge
                    pip_rest = 1.20 if natural_curl else (0.62 if compact_white else (0.86 if wide_white_pair else 0.52))
                    dip_rest = 0.60 if natural_curl else (0.34 if compact_white else (0.46 if wide_white_pair else 0.28))
                    mcp_nom = -0.50 if compact_white else (-0.44 if (wide_white_pair or trailing_ulnar or inner_mixed_bridge) else -0.53)
                    if f == 5:
                        if 4 in active_set:
                            abd_f5 = 0.26 if (has_black and has_white) else (0.52 if wide_span else 0.35)
                            w_reg[base] = 0.50 if (has_black and has_white) else 1.5
                        elif len(notes) >= 2 and 3 in active_set and 4 not in active_set:
                            abd_f5 = 0.28 if wide_span else 0.24
                            w_reg[base] = 0.35
                        else:
                            abd_f5 = _INACTIVE_ABD_RAD[f]
                        q_nom[base : base + 4] = [abd_f5, mcp_nom, pip_rest, dip_rest]
                    elif f == 4:
                        if len(notes) >= 2 and 5 in active_set and not same_key_bridge:
                            abd_f4 = 0.04
                            w_reg[base] = 0.35
                        elif 3 in active_set:
                            abd_f4 = 0.20 if wide_span else 0.22
                            w_reg[base] = 0.35 if wide_span else 1.5
                        else:
                            abd_f4 = 0.05 if wide_white_pair else (0.02 if wide_span else _INACTIVE_ABD_RAD[f])
                        q_nom[base : base + 4] = [abd_f4, mcp_nom, pip_rest, dip_rest]
                    else:
                        abd_f23 = -0.04 if (wide_white_pair and f == 2) else _INACTIVE_ABD_RAD[f]
                        q_nom[base : base + 4] = [
                            abd_f23,
                            mcp_nom,
                            1.22 if natural_curl else (0.64 if compact_white else (0.88 if wide_white_pair else 0.54)),
                            dip_rest,
                        ]

        mujoco.mj_resetData(self.model, self.d_ik)
        if has_ulnar_stiffness:
            # Anti-cheat PIP regularization on inactive/suspended ulnar fingers around pip_rest
            # (active white/black fingers keep natural curl flexibility; only extreme PIP>1.35 is penalized in-loop),
            # plus mild wrist-compensation stiffness so IK shares strain rather than extreme wrist twist.
            s_max = max(stiff34, stiff45)
            w_reg[3:6] += np.array([1.0 * s_max, 0.4 * s_max, 1.2 * s_max], dtype=float)
            if 3 not in active_set:
                w_reg[18] += 1.2 * stiff34
            if 4 not in active_set:
                w_reg[22] += 1.8 * s_max
            if 5 not in active_set:
                w_reg[26] += 1.2 * stiff45
        base_w_tip = np.array([4200.0, 3200.0, 5200.0], dtype=float)
        white_note_set = {f for f, m in notes if not is_black_key(m)}

        for it in range(max_iters):
            self.d_ik.qpos[rig.qpos_idx] = q_cur
            mujoco.mj_kinematics(self.model, self.d_ik)
            mujoco.mj_comPos(self.model, self.d_ik)

            H = np.zeros((n_vars, n_vars), dtype=float)
            g = np.zeros(n_vars, dtype=float)
            H[:28, :28] = np.diag(w_reg)
            g[:28] = w_reg * (q_cur - q_nom)

            # Keep wrist pitch within natural biomechanical limits so inactive fingers never dip into keys.
            if q_cur[4] > 0.45 or q_cur[4] < -0.12:
                pitch_clamped = min(0.45, max(-0.12, float(q_cur[4])))
                H[4, 4] += 2400.0
                g[4] += 2400.0 * (q_cur[4] - pitch_clamped)

            # Active-Set ulnar juncturae tendinum coupling (abduction splay resistance + asymmetric MCP extensor lock).
            # Dimensionally calibrated to fingertip angular stiffness (~27 N*m/rad^2) so comfortable adjacent
            # white-key steps stay cleanly planted while wide 3-4/4-5 stretches & reverse B/W shear build real resistance.
            # Strictly skipped when standard (flex34 == 1.0, flex45 == 1.0) for bitwise zero drift.
            if has_ulnar_stiffness:
                for fa, fb, abd_a, abd_b, stiff, comf_base, comf_slope, max_base, max_slope, w_soft, w_hard in (
                    (3, 4, 16, 20, stiff34, 0.24, 0.10, 0.44, 0.20, 2.8, 22.0),
                    (4, 5, 20, 24, stiff45, 0.28, 0.12, 0.50, 0.22, 2.2, 16.0),
                ):
                    if stiff <= 1e-6:
                        continue
                    both_active = (fa in active_set) and (fb in active_set)
                    pair_scale = 1.0 if both_active else 0.35
                    d_abd = float(q_cur[abd_b] - q_cur[abd_a])
                    splay_comf = max(0.14, comf_base - comf_slope * stiff)
                    splay_max = max(0.24, max_base - max_slope * stiff)
                    if d_abd > splay_comf:
                        r_soft = d_abd - splay_comf
                        w_s = w_soft * stiff * pair_scale
                        if both_active:
                            H[abd_b, abd_b] += w_s
                            H[abd_a, abd_a] += w_s
                            H[abd_b, abd_a] -= w_s
                            H[abd_a, abd_b] -= w_s
                            g[abd_b] += w_s * r_soft
                            g[abd_a] -= w_s * r_soft
                        elif fa in active_set and fb not in active_set:
                            H[abd_b, abd_b] += w_s
                            g[abd_b] += w_s * r_soft
                        elif fb in active_set and fa not in active_set:
                            H[abd_a, abd_a] += w_s
                            g[abd_a] -= w_s * r_soft
                    if d_abd > splay_max:
                        r_hard = d_abd - splay_max
                        w_h = w_hard * stiff * pair_scale
                        if both_active:
                            H[abd_b, abd_b] += w_h
                            H[abd_a, abd_a] += w_h
                            H[abd_b, abd_a] -= w_h
                            H[abd_a, abd_b] -= w_h
                            g[abd_b] += w_h * r_hard
                            g[abd_a] -= w_h * r_hard
                        elif fa in active_set and fb not in active_set:
                            H[abd_b, abd_b] += w_h
                            g[abd_b] += w_h * r_hard
                        elif fb in active_set and fa not in active_set:
                            H[abd_a, abd_a] += w_h
                            g[abd_a] -= w_h * r_hard
                    if both_active and d_abd < -0.18:
                        r_rev = d_abd + 0.18
                        w_r = 10.0 * stiff
                        H[abd_b, abd_b] += w_r
                        H[abd_a, abd_a] += w_r
                        H[abd_b, abd_a] -= w_r
                        H[abd_a, abd_b] -= w_r
                        g[abd_b] += w_r * r_rev
                        g[abd_a] -= w_r * r_rev

                if stiff35 > 1e-6 and (3 in active_set) and (5 in active_set):
                    d_abd35 = float(q_cur[24] - q_cur[16])
                    splay35_max = max(0.42, 0.76 - 0.30 * stiff35)
                    if d_abd35 > splay35_max:
                        r35 = d_abd35 - splay35_max
                        w35 = 10.0 * stiff35
                        H[24, 24] += w35
                        H[16, 16] += w35
                        H[24, 16] -= w35
                        H[16, 24] -= w35
                        g[24] += w35 * r35
                        g[16] -= w35 * r35

                # Active-set PIP over-curl anti-cheat for active ulnar fingers
                for f_u, idx_pip, s_u in ((3, 18, stiff34), (4, 22, max(stiff34, stiff45)), (5, 26, stiff45)):
                    if s_u > 1e-6 and f_u in active_set and float(q_cur[idx_pip]) > 1.35:
                        r_pip = float(q_cur[idx_pip]) - 1.35
                        w_p = 4.0 * s_u
                        H[idx_pip, idx_pip] += w_p
                        g[idx_pip] += w_p * r_pip

                # Asymmetric MCP extensor coupling: +mcp_flex presses downward, -mcp_flex lifts dorsally.
                # Lifting finger 4 while 3 or 5 presses incurs strongest juncturae resistance.
                # For active-vs-inactive pairs, soften coupling so trailing fingers sympathetically droop
                # without lifting active pressed fingers off the keybed.
                for fa, fb, mcp_a, mcp_b, stiff, w_a_down_b_up, w_b_down_a_up in (
                    (3, 4, 17, 21, stiff34, 4.5, 3.0),
                    (4, 5, 21, 25, stiff45, 2.2, 3.6),
                ):
                    if stiff <= 1e-6:
                        continue
                    both_active = (fa in active_set) and (fb in active_set)
                    any_active = (fa in active_set) or (fb in active_set)
                    if not any_active:
                        continue
                    # When one finger is merely hovering passively, only couple the passive finger gently
                    # (and apply a wider deadzone for 4-down/5-hover since 5 has independent extensor digiti minimi).
                    if both_active:
                        deadzone = max(0.24, 0.46 - 0.20 * stiff)
                        c_scale = 1.0
                    else:
                        deadzone = max(0.32, 0.56 - 0.20 * stiff) if (fa == 3 and fb == 4) else max(0.42, 0.68 - 0.20 * stiff)
                        c_scale = 0.55 if (fa == 3 and fb == 4) else 0.30
                    diff_ab = float(q_cur[mcp_a] - q_cur[mcp_b])
                    if diff_ab > deadzone:
                        r_cpl = diff_ab - deadzone
                        w_c = w_a_down_b_up * stiff * c_scale
                        if both_active:
                            H[mcp_a, mcp_a] += w_c
                            H[mcp_b, mcp_b] += w_c
                            H[mcp_a, mcp_b] -= w_c
                            H[mcp_b, mcp_a] -= w_c
                            g[mcp_a] += w_c * r_cpl
                            g[mcp_b] -= w_c * r_cpl
                        elif fa in active_set and fb not in active_set:
                            # Pull inactive b sympathetically downward toward active a without yanking a off its key
                            H[mcp_b, mcp_b] += w_c
                            g[mcp_b] -= w_c * r_cpl
                        else:
                            H[mcp_a, mcp_a] += w_c
                            g[mcp_a] += w_c * r_cpl
                    elif -diff_ab > deadzone:
                        r_cpl = (-diff_ab) - deadzone
                        w_c = w_b_down_a_up * stiff * c_scale
                        if both_active:
                            H[mcp_b, mcp_b] += w_c
                            H[mcp_a, mcp_a] += w_c
                            H[mcp_b, mcp_a] -= w_c
                            H[mcp_a, mcp_b] -= w_c
                            g[mcp_b] += w_c * r_cpl
                            g[mcp_a] -= w_c * r_cpl
                        elif fb in active_set and fa not in active_set:
                            H[mcp_a, mcp_a] += w_c
                            g[mcp_a] -= w_c * r_cpl
                        else:
                            H[mcp_b, mcp_b] += w_c
                            g[mcp_b] += w_c * r_cpl

            max_err = 0.0
            clear_err = 0.0

            tip_pts: list[np.ndarray] = []
            for f in range(1, 6):
                sid = rig.tip_site_ids[f - 1]
                p_cur = self.d_ik.site_xpos[sid].copy()
                tip_pts.append(p_cur)
                mujoco.mj_jacSite(self.model, self.d_ik, self._jacp, None, sid)
                J = self._jacp[:, rig.dof_idx].copy()

                if f in active_set:
                    scale = tip_weights.get(f, 1.0) if tip_weights is not None else 1.0
                    W_tip = np.diag(base_w_tip * scale)
                    if finger_regions is not None and f in finger_regions:
                        reg = finger_regions[f]
                        cf = c_cur[f]
                        tgt_z = reg.contact_z(float(cf[1]))
                        tgt_3d = np.array([float(cf[0]), float(cf[1]), tgt_z], dtype=float)
                        err = p_cur - tgt_3d
                        max_err = max(max_err, float(np.linalg.norm(err)))
                        T_f = np.array(
                            [
                                [1.0, 0.0],
                                [0.0, 1.0],
                                [0.0, reg.z_slope_y()],
                            ],
                            dtype=float,
                        )
                        idx_c = region_col[f]
                        JT_W = J.T @ W_tip
                        TT_W = T_f.T @ W_tip
                        H[:28, :28] += JT_W @ J
                        cross = JT_W @ T_f
                        H[:28, idx_c : idx_c + 2] -= cross
                        H[idx_c : idx_c + 2, :28] -= cross.T
                        H[idx_c : idx_c + 2, idx_c : idx_c + 2] += TT_W @ T_f + np.diag(
                            [reg.w_pref_x, reg.w_pref_y]
                        )
                        g[:28] += JT_W @ err
                        g[idx_c : idx_c + 2] += -TT_W @ err + np.array(
                            [
                                reg.w_pref_x * (float(cf[0]) - reg.x_pref),
                                reg.w_pref_y * (float(cf[1]) - reg.y_pref),
                            ],
                            dtype=float,
                        )
                    else:
                        assert finger_targets is not None
                        tgt_3d = finger_targets[f]
                        tgt_z = float(tgt_3d[2])
                        err = p_cur - tgt_3d
                        max_err = max(max_err, float(np.linalg.norm(err)))
                        H[:28, :28] += J.T @ W_tip @ J
                        g[:28] += J.T @ (W_tip @ err)

                    # Geometric black-key clearance for distal phalanx using real MJCF flanking black key envelopes.
                    midi_f = notes_by_f.get(f)
                    if midi_f is not None:
                        kg_f = self.rig_index.key_geoms[midi_f - HAND_SIM_MIN_MIDI]
                        r_f = M_HAND_PAD_RADIUS_MM[f] / 1000.0
                        if f in white_note_set and f >= 2 and kg_f.neighbor_black_x:
                            dsid = rig.distal_site_ids[f - 1]
                            d_cur = self.d_ik.site_xpos[dsid].copy()
                            mujoco.mj_jacSite(self.model, self.d_ik, self._jacp, None, dsid)
                            Jd_full = self._jacp[:, rig.dof_idx].copy()
                            in_corridor = (
                                (finger_regions is not None and f in finger_regions and finger_regions[f].in_rear_corridor)
                                or (
                                    finger_regions is None
                                    and finger_targets is not None
                                    and float(finger_targets[f][1]) > kg_f.neighbor_black_front_y_m - r_f - 0.004
                                    and kg_f.rear_center_x_m is not None
                                )
                            )
                            # Smoothly ramp active white-key distal uprightness as the distal joint approaches
                            # the flanking black-key zone (preventing backward-hooked middle phalanges from
                            # crushing +12 mm black keys without step-switching SQP oscillation).
                            prox_alpha = 1.0 if in_corridor else float(
                                np.clip(
                                    (float(d_cur[1]) - (kg_f.neighbor_black_front_y_m - 0.029)) / 0.012,
                                    0.0,
                                    1.0,
                                )
                            )
                            min_arch_dz = (0.42 + 0.36 * prox_alpha) * _DISTAL_PHALANX_LEN_M[f]
                            cur_arch_dz = float(d_cur[2] - p_cur[2])
                            if cur_arch_dz < min_arch_dz:
                                J_rel_z = Jd_full[2] - J[2]
                                pen_arch = min_arch_dz - cur_arch_dz
                                w_arch = 2400.0 + 3600.0 * prox_alpha
                                H[:28, :28] += w_arch * np.outer(J_rel_z, J_rel_z)
                                g[:28] += -w_arch * pen_arch * J_rel_z
                            if in_corridor and kg_f.rear_center_x_m is not None:
                                # Keep the whole distal phalanx centered down the narrow upper corridor centerline
                                # rather than letting lateral black-key repulsion shove it into the adjacent white key.
                                err_dx = float(d_cur[0]) - kg_f.rear_center_x_m
                                Jdx = Jd_full[0]
                                H[:28, :28] += 2800.0 * np.outer(Jdx, Jdx)
                                g[:28] += 2800.0 * err_dx * Jdx
                            elif d_cur[2] < 0.012 + r_f:
                                blk_front_y = kg_f.neighbor_black_front_y_m
                                clear_dist = r_f + 0.0025
                                for bx_lo, bx_hi in kg_f.neighbor_black_x:
                                    qx = float(np.clip(d_cur[0], bx_lo, bx_hi))
                                    qy = max(blk_front_y, float(d_cur[1]))
                                    vx = float(d_cur[0]) - qx
                                    vy = float(d_cur[1]) - qy
                                    dist_xy = math.hypot(vx, vy)
                                    if dist_xy < clear_dist:
                                        if dist_xy > 1e-6:
                                            nx, ny = vx / dist_xy, vy / dist_xy
                                        else:
                                            nx, ny = 0.0, -1.0
                                        pen = clear_dist - dist_xy
                                        Jn = nx * Jd_full[0] + ny * Jd_full[1]
                                        H[:28, :28] += 2400.0 * np.outer(Jn, Jn)
                                        g[:28] += -2400.0 * pen * Jn
                        elif f == 1 and has_black and tgt_z < 0.010:
                            dsid = rig.distal_site_ids[0]
                            d_cur = self.d_ik.site_xpos[dsid].copy()
                            if (
                                f not in white_note_set
                                and span_semitones >= 10
                                and any(ff in (4, 5) and ff in white_note_set for ff in active_set)
                                and d_cur[1] > -0.132
                            ):
                                min_t_dz = 0.0155
                                if d_cur[2] < min_t_dz:
                                    mujoco.mj_jacSite(self.model, self.d_ik, self._jacp, None, dsid)
                                    Jdz = self._jacp[2:3, rig.dof_idx]
                                    H[:28, :28] += 3600.0 * (Jdz.T @ Jdz)
                                    g[:28] += 3600.0 * Jdz.T @ np.array([d_cur[2] - (min_t_dz + 0.002)])
                            elif f in white_note_set and span_semitones >= 12:
                                min_tw_dz = 0.0085
                                if d_cur[2] < min_tw_dz:
                                    mujoco.mj_jacSite(self.model, self.d_ik, self._jacp, None, dsid)
                                    Jdz = self._jacp[2:3, rig.dof_idx]
                                    H[:28, :28] += 3600.0 * (Jdz.T @ Jdz)
                                    g[:28] += 3600.0 * Jdz.T @ np.array([d_cur[2] - (min_tw_dz + 0.002)])
                else:
                    # Suspended inactive finger: raise BOTH tip and distal joint safely clear above +12 mm black keys.
                    min_tip_z = 0.032
                    if p_cur[2] < min_tip_z:
                        clear_err = max(clear_err, float(min_tip_z - p_cur[2]))
                        Jz = J[2:3, :]
                        H[:28, :28] += 3200.0 * (Jz.T @ Jz)
                        g[:28] += 3200.0 * Jz.T @ np.array([p_cur[2] - (min_tip_z + 0.003)])
                    dsid = rig.distal_site_ids[f - 1]
                    d_cur = self.d_ik.site_xpos[dsid].copy()
                    min_dist_z = 0.030
                    if d_cur[2] < min_dist_z:
                        clear_err = max(clear_err, float(min_dist_z - d_cur[2]))
                        mujoco.mj_jacSite(self.model, self.d_ik, self._jacp, None, dsid)
                        Jdz = self._jacp[2:3, rig.dof_idx]
                        H[:28, :28] += 3200.0 * (Jdz.T @ Jdz)
                        g[:28] += 3200.0 * Jdz.T @ np.array([d_cur[2] - (min_dist_z + 0.003)])

            # Inter-finger proximity repulsion preventing adjacent phalanx collisions (< 18 mm center distance).
            for fa in range(1, 5):
                fb = fa + 1
                diff = tip_pts[fa - 1] - tip_pts[fb - 1]
                dist = float(np.linalg.norm(diff))
                if dist < 0.018 and dist > 1e-6:
                    nvec = diff / dist
                    pen = 0.018 - dist
                    mujoco.mj_jacSite(self.model, self.d_ik, self._jacp, None, rig.tip_site_ids[fa - 1])
                    Ja = self._jacp[:, rig.dof_idx].copy()
                    mujoco.mj_jacSite(self.model, self.d_ik, self._jacp, None, rig.tip_site_ids[fb - 1])
                    Jb = self._jacp[:, rig.dof_idx].copy()
                    Jn = nvec @ (Ja - Jb)
                    H[:28, :28] += 1800.0 * np.outer(Jn, Jn)
                    g[:28] += -1800.0 * pen * Jn

            if finger_regions is None and max_err < 0.00025 and clear_err < 0.002 and it >= 5:
                break

            H += 1e-4 * np.eye(n_vars)
            P = sparse.csc_matrix(np.triu(H))
            l_bound = np.empty(n_vars, dtype=float)
            u_bound = np.empty(n_vars, dtype=float)
            step_lim = np.full(28, 0.25, dtype=float)
            step_lim[0:3] = 0.040
            l_bound[:28] = np.maximum(-step_lim, rig.q_lo - q_cur)
            u_bound[:28] = np.minimum(step_lim, rig.q_hi - q_cur)
            # Keep wrist elevated above keybed edge (>= 40 mm) directly via OSQP box bound
            # (oscillation-free, unlike switching penalty heuristics) unless an explicit lower wrist lock is requested.
            if q_anchor is None and (lock_wrist is None or float(lock_wrist[2]) >= 0.040):
                dq_wz_lo = 0.040 - float(q_cur[2])
                if dq_wz_lo > l_bound[2]:
                    l_bound[2] = min(float(u_bound[2]), dq_wz_lo)

            if finger_regions is not None:
                for f in region_fingers:
                    reg = finger_regions[f]
                    idx_c = region_col[f]
                    cf = c_cur[f]
                    l_bound[idx_c] = max(-0.025, reg.x_min - float(cf[0]))
                    u_bound[idx_c] = min(0.025, reg.x_max - float(cf[0]))
                    l_bound[idx_c + 1] = max(-0.025, reg.y_min - float(cf[1]))
                    u_bound[idx_c + 1] = min(0.025, reg.y_max - float(cf[1]))

            # Enforce anatomical monotonic abduction order (f2 <= f3 <= f4 <= f5 in ulnar direction)
            # directly via inactive-finger OSQP box bounds: zero SQP oscillation, zero pull on active fingers.
            if len(notes) >= 2 and not same_key_bridge and (
                q_anchor is None or (3 in active_set and 4 not in active_set)
            ):
                min_from_radial: dict[int, float] = {}
                running_min_abd: float | None = float(q_cur[12]) if 2 in active_set else None
                for f_idx in (3, 4, 5):
                    idx_f = 12 + (f_idx - 2) * 4
                    if f_idx in active_set:
                        running_min_abd = float(q_cur[idx_f])
                    elif running_min_abd is not None:
                        if q_anchor is not None and f_idx < 4:
                            running_min_abd = float(q_cur[idx_f])
                            continue
                        min_from_radial[f_idx] = running_min_abd

                max_from_ulnar: dict[int, float] = {}
                if q_anchor is None:
                    running_max_abd: float | None = float(q_cur[24]) if 5 in active_set else None
                    for f_idx in (4, 3, 2):
                        idx_f = 12 + (f_idx - 2) * 4
                        if f_idx in active_set:
                            running_max_abd = float(q_cur[idx_f])
                        elif running_max_abd is not None:
                            max_from_ulnar[f_idx] = running_max_abd

                for f_idx in (2, 3, 4, 5):
                    if f_idx in active_set:
                        continue
                    idx_f = 12 + (f_idx - 2) * 4
                    has_lo = f_idx in min_from_radial
                    has_hi = f_idx in max_from_ulnar
                    if not has_lo and not has_hi:
                        continue
                    if has_lo and has_hi:
                        lo_ref = min_from_radial[f_idx]
                        hi_ref = max_from_ulnar[f_idx]
                        if hi_ref >= lo_ref:
                            pad = min(0.02, 0.25 * (hi_ref - lo_ref))
                            req_lo = max(float(rig.q_lo[idx_f]), lo_ref + pad)
                            req_hi = min(float(rig.q_hi[idx_f]), hi_ref - pad)
                        else:
                            mid_ref = float(np.clip(0.5 * (lo_ref + hi_ref), rig.q_lo[idx_f], rig.q_hi[idx_f]))
                            req_lo = mid_ref
                            req_hi = mid_ref
                    elif has_lo:
                        lo_ref = min_from_radial[f_idx]
                        margin = 0.03 if lo_ref < float(rig.q_hi[idx_f]) - 0.04 else 0.0
                        req_lo = min(float(rig.q_hi[idx_f]), lo_ref + margin)
                        req_hi = float(rig.q_hi[idx_f])
                    else:
                        hi_ref = max_from_ulnar[f_idx]
                        req_lo = float(rig.q_lo[idx_f])
                        req_hi = max(float(rig.q_lo[idx_f]), hi_ref - 0.02)

                    dq_lo = req_lo - float(q_cur[idx_f])
                    dq_hi = req_hi - float(q_cur[idx_f])
                    if dq_lo > l_bound[idx_f]:
                        l_bound[idx_f] = min(float(u_bound[idx_f]), dq_lo)
                    if dq_hi < u_bound[idx_f]:
                        u_bound[idx_f] = max(float(l_bound[idx_f]), dq_hi)

            prob = osqp.OSQP(**_OSQP_KWARGS)
            prob.setup(
                P=P,
                q=g,
                A=A_mat,
                l=l_bound,
                u=u_bound,
                verbose=False,
                eps_abs=1e-5,
                eps_rel=1e-5,
                max_iter=150,
            )
            res = prob.solve(**_OSQP_SOLVE_KWARGS)
            if res.x is None or not np.all(np.isfinite(res.x)):
                break
            dq = res.x[:28]
            dc = res.x[28:]
            q_cur = np.clip(q_cur + dq, rig.q_lo, rig.q_hi)
            if finger_regions is not None:
                for f in region_fingers:
                    reg = finger_regions[f]
                    idx_c = region_col[f] - 28
                    cf = c_cur[f]
                    cf[0] = float(np.clip(cf[0] + dc[idx_c], reg.x_min, reg.x_max))
                    cf[1] = float(np.clip(cf[1] + dc[idx_c + 1], reg.y_min, reg.y_max))
            dq_norm = float(np.linalg.norm(dq))
            dc_norm = float(np.linalg.norm(dc)) if dc.size > 0 else 0.0
            if dq_norm < 2e-4 and dc_norm < 1e-4 and clear_err < 0.002 and (finger_regions is None or it >= 4):
                break

        chosen_xy = {f: (float(pt[0]), float(pt[1])) for f, pt in c_cur.items()}
        return q_cur, chosen_xy

    def solve_ik(
        self,
        hand: Hand,
        notes: list[tuple[int, int]],
        finger_targets: Mapping[int, np.ndarray],
        *,
        q_init: np.ndarray | None = None,
        has_black: bool = False,
        lock_wrist: np.ndarray | None = None,
        lock_wrist_xy_weight: float = 80.0,
        lock_wrist_z_weight: float = 22.0,
        wrist_prior: np.ndarray | None = None,
        max_iters: int = 24,
        tip_weights: Mapping[int, float] | None = None,
        wrist_prior_xy_weight: float = 10.0,
        q_anchor: np.ndarray | None = None,
        q_anchor_weights: np.ndarray | None = None,
        ulnar_flex: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Solve fixed-target IK returning joint configuration qpos."""
        q_opt, _ = self._solve_ik_core(
            hand,
            notes,
            finger_targets,
            finger_regions=None,
            q_init=q_init,
            has_black=has_black,
            lock_wrist=lock_wrist,
            lock_wrist_xy_weight=lock_wrist_xy_weight,
            lock_wrist_z_weight=lock_wrist_z_weight,
            wrist_prior=wrist_prior,
            max_iters=max_iters,
            tip_weights=tip_weights,
            wrist_prior_xy_weight=wrist_prior_xy_weight,
            q_anchor=q_anchor,
            q_anchor_weights=q_anchor_weights,
            ulnar_flex=ulnar_flex,
        )
        return q_opt

    def solve_ik_with_regions(
        self,
        hand: Hand,
        notes: list[tuple[int, int]],
        finger_regions: Mapping[int, KeySurfaceRegion],
        *,
        q_init: np.ndarray | None = None,
        has_black: bool = False,
        lock_wrist: np.ndarray | None = None,
        lock_wrist_xy_weight: float = 80.0,
        lock_wrist_z_weight: float = 22.0,
        wrist_prior: np.ndarray | None = None,
        max_iters: int = 28,
        tip_weights: Mapping[int, float] | None = None,
        wrist_prior_xy_weight: float = 10.0,
        q_anchor: np.ndarray | None = None,
        q_anchor_weights: np.ndarray | None = None,
        ulnar_flex: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, dict[int, tuple[float, float]]]:
        """Jointly optimize hand qpos and key-surface contact points (c_x, c_y) within feasible boxes."""
        return self._solve_ik_core(
            hand,
            notes,
            None,
            finger_regions=finger_regions,
            q_init=q_init,
            has_black=has_black,
            lock_wrist=lock_wrist,
            lock_wrist_xy_weight=lock_wrist_xy_weight,
            lock_wrist_z_weight=lock_wrist_z_weight,
            wrist_prior=wrist_prior,
            max_iters=max_iters,
            tip_weights=tip_weights,
            wrist_prior_xy_weight=wrist_prior_xy_weight,
            q_anchor=q_anchor,
            q_anchor_weights=q_anchor_weights,
            ulnar_flex=ulnar_flex,
        )

    def build_stage_targets(
        self,
        notes: list[tuple[int, int]],
        regions: Mapping[int, KeySurfaceRegion],
        chosen_xy: Mapping[int, tuple[float, float]],
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
        """Build (hover, ready, contact, press) 3D targets at frozen contact points with lever-arm Z scaling."""
        has_black = any(regions[f].is_black for f, _ in notes)
        has_white = any(not regions[f].is_black for f, _ in notes)
        span_semitones = (max(m for _, m in notes) - min(m for _, m in notes)) if len(notes) > 1 else 0

        hover_tgts: dict[int, np.ndarray] = {}
        ready_tgts: dict[int, np.ndarray] = {}
        contact_tgts: dict[int, np.ndarray] = {}
        press_tgts: dict[int, np.ndarray] = {}
        for f, _ in notes:
            reg = regions[f]
            x_m, y_m = chosen_xy[f]
            r_m = reg.pad_radius_m
            z_top = reg.z_top
            lever_ratio = reg.lever_ratio(y_m)
            z_contact = reg.contact_z(y_m)

            if reg.is_black:
                base_od = 0.0058 if (len(notes) >= 3 or (len(notes) == 2 and has_white)) else 0.0052
            else:
                if len(notes) >= 4:
                    base_od = 0.0062
                elif len(notes) >= 3 and has_black:
                    base_od = 0.0062
                elif len(notes) == 2 and has_black:
                    base_od = 0.0064
                elif len(notes) >= 3:
                    base_od = 0.0052
                else:
                    base_od = 0.0046
            if f in (4, 5) and span_semitones >= 7 and len(notes) >= 3:
                base_od *= 1.15
            # Compensate shorter key lever arms cleanly so return-spring torque stays consistent across Y depth.
            overdrive = min(0.0105, base_od / lever_ratio)

            hover_z = max(z_top + r_m + 0.010, 0.020 + r_m)
            hover_tgts[f] = np.array([x_m, y_m, hover_z], dtype=float)
            ready_tgts[f] = np.array([x_m, y_m, z_top + r_m + 0.0008], dtype=float)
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
        """Build nominal (hover, ready, contact, press, has_black) 3D fingertip targets at preferred key centers."""
        regions, has_black = self.build_key_regions(
            hand,
            notes,
            finger_x_offsets=finger_x_offsets,
            finger_y_offsets=finger_y_offsets,
        )
        pref_xy = {f: (reg.x_pref, reg.y_pref) for f, reg in regions.items()}
        hover_tgts, ready_tgts, contact_tgts, press_tgts = self.build_stage_targets(notes, regions, pref_xy)
        return hover_tgts, ready_tgts, contact_tgts, press_tgts, has_black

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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (q_hover, q_ready, q_contact, q_press) for a set of (finger, midi) notes."""
        ulnar_norm = normalize_ulnar_flex(ulnar_flex)
        ulnar_bucket = (
            (round(ulnar_norm[0], 2), round(ulnar_norm[1], 2)) if ulnar_norm is not None else None
        )
        prior_bucket = (
            tuple(round(float(v), 2) for v in wrist_prior) if wrist_prior is not None else None
        )
        offset_key = (
            tuple(sorted((int(k), round(float(v) * 10000)) for k, v in finger_x_offsets.items()))
            if finger_x_offsets
            else (),
            tuple(sorted((int(k), round(float(v) * 10000)) for k, v in finger_y_offsets.items()))
            if finger_y_offsets
            else (),
        )
        key = (hand, tuple(sorted(notes)), prior_bucket, round(wrist_prior_xy_weight, 1), offset_key, ulnar_bucket)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        regions, has_black = self.build_key_regions(
            hand,
            notes,
            finger_x_offsets=finger_x_offsets,
            finger_y_offsets=finger_y_offsets,
        )
        span_semitones = (max(m for _, m in notes) - min(m for _, m in notes)) if len(notes) > 1 else 0
        tw: dict[int, float] | None = None
        if span_semitones >= 7:
            outer_fs = [f for f, _ in notes if f in (4, 5)]
            if outer_fs:
                tw = {max(outer_fs): 1.6}
                if span_semitones >= 12 and has_black and any(f == 1 and not is_black_key(m) for f, m in notes):
                    tw[1] = 2.0
            elif has_black and any(not is_black_key(m) and f >= 2 for f, m in notes):
                tw = {f: (1.7 if f == 3 else 1.5) for f, m in notes if f >= 2 and not is_black_key(m)}

        # Stage 1: Jointly optimize posture and key-surface contact points (c_x, c_y) for q_contact.
        q_contact, chosen_xy = self.solve_ik_with_regions(
            hand,
            notes,
            regions,
            has_black=has_black,
            wrist_prior=wrist_prior,
            wrist_prior_xy_weight=wrist_prior_xy_weight,
            tip_weights=tw,
            ulnar_flex=ulnar_norm,
        )
        # Stage 1b (Two-Zone White Key L-Shape): If a white finger on a mixed black+white chord hit the
        # rear ceiling (y_max) of its front wide pad AND its upper rear_geom corridor geometrically fits
        # the finger pad with clear margin (C/E/F/B/C8), evaluate the upper-corridor candidate and adopt
        # it when it relieves backward finger tuck/wrist twist cleanly.
        same_key_bridge = len({m for _, m in notes}) < len(notes)
        if (
            has_black
            and not same_key_bridge
            and finger_x_offsets is None
            and finger_y_offsets is None
            and any(not is_black_key(m) for _, m in notes)
        ):
            upper_candidates: dict[int, KeySurfaceRegion] = {}
            for f, midi in notes:
                reg = regions[f]
                if not reg.is_black and chosen_xy[f][1] >= reg.y_max - 0.0015:
                    kg = self.rig_index.key_geoms[midi - HAND_SIM_MIN_MIDI]
                    u_reg = _build_upper_corridor_region(kg, f)
                    if u_reg is not None:
                        upper_candidates[f] = u_reg
            if upper_candidates:
                upper_regions = dict(regions)
                upper_regions.update(upper_candidates)
                q_contact_u, chosen_xy_u = self.solve_ik_with_regions(
                    hand,
                    notes,
                    upper_regions,
                    has_black=has_black,
                    wrist_prior=wrist_prior,
                    wrist_prior_xy_weight=wrist_prior_xy_weight,
                    tip_weights=tw,
                    ulnar_flex=ulnar_norm,
                )
                rig = self.rig_index.hands[hand]
                self.d_ik.qpos[rig.qpos_idx] = q_contact_u
                mujoco.mj_kinematics(self.model, self.d_ik)
                max_err_u = max(
                    (
                        float(
                            np.linalg.norm(
                                self.d_ik.site_xpos[rig.tip_site_ids[f - 1]]
                                - np.array(
                                    [
                                        chosen_xy_u[f][0],
                                        chosen_xy_u[f][1],
                                        upper_regions[f].contact_z(chosen_xy_u[f][1]),
                                    ],
                                    dtype=float,
                                )
                            )
                        )
                        for f in upper_regions
                    ),
                    default=0.0,
                )
                stepped_in = any(
                    chosen_xy_u[f][1] >= regions[f].y_max + 0.008 for f in upper_candidates
                )
                # Exact 3D distal-capsule containment check: both tip and distal joint X endpoints plus pad
                # radius must strictly clear the corridor's left and right neighbor walls (rejecting diagonally
                # splayed octave reaches whose projected capsule width exceeds the narrow upper white strip).
                corridor_clear = True
                for f_u, u_reg in upper_candidates.items():
                    kg_u = self.rig_index.key_geoms[u_reg.midi - HAND_SIM_MIN_MIDI]
                    tip_x = float(self.d_ik.site_xpos[rig.tip_site_ids[f_u - 1]][0])
                    dis_x = float(self.d_ik.site_xpos[rig.distal_site_ids[f_u - 1]][0])
                    if (
                        min(tip_x, dis_x) - u_reg.pad_radius_m < kg_u.rear_left_wall_m + 0.0003
                        or max(tip_x, dis_x) + u_reg.pad_radius_m > kg_u.rear_right_wall_m - 0.0003
                    ):
                        corridor_clear = False
                        break

                def _posture_strain(q_pose: np.ndarray) -> float:
                    # Prefer lower wrist yaw/roll and relaxed non-tucked PIP/DIP flexion on corridor fingers.
                    strain = 1.5 * (float(q_pose[5]) ** 2) + 0.8 * (float(q_pose[3]) ** 2)
                    for f_u in upper_candidates:
                        b = 12 + (f_u - 2) * 4
                        strain += 0.35 * (float(q_pose[b]) ** 2) + 0.20 * (float(q_pose[b + 2]) ** 2)
                    return strain

                if (
                    stepped_in
                    and corridor_clear
                    and max_err_u < 0.0030
                    and float(q_contact_u[2]) >= 0.042
                    and _posture_strain(q_contact_u) <= _posture_strain(q_contact) + 0.005
                ):
                    regions = upper_regions
                    q_contact = q_contact_u
                    chosen_xy = chosen_xy_u
        # Stage 2: Freeze chosen_xy for vertical drop alignment across hover -> ready -> contact -> press.
        hover_tgts, ready_tgts, _, press_tgts = self.build_stage_targets(notes, regions, chosen_xy)

        wrist_contact = q_contact[0:3].copy()
        q_press = self.solve_ik(
            hand,
            notes,
            press_tgts,
            q_init=q_contact,
            has_black=has_black,
            lock_wrist=wrist_contact,
            lock_wrist_xy_weight=120.0,
            lock_wrist_z_weight=4.0 if (has_black and len(notes) == 2) else 22.0,
            tip_weights=tw,
            ulnar_flex=ulnar_norm,
        )
        if wrist_prior is not None:
            rig = self.rig_index.hands[hand]
            self.d_ik.qpos[rig.qpos_idx] = q_press
            mujoco.mj_kinematics(self.model, self.d_ik)
            max_z_short = max(
                (
                    float(self.d_ik.site_xpos[rig.tip_site_ids[f - 1]][2] - press_tgts[f][2])
                    for f in press_tgts
                ),
                default=0.0,
            )
            max_3d_err = max(
                (
                    float(np.linalg.norm(self.d_ik.site_xpos[rig.tip_site_ids[f - 1]] - press_tgts[f]))
                    for f in press_tgts
                ),
                default=0.0,
            )
            if max_z_short > 0.004 or max_3d_err > 0.008:
                fb_pack = self.get_posture_pack(
                    hand,
                    notes,
                    wrist_prior=None,
                    wrist_prior_xy_weight=0.0,
                    finger_x_offsets=finger_x_offsets,
                    finger_y_offsets=finger_y_offsets,
                    ulnar_flex=ulnar_norm,
                )
                self.d_ik.qpos[rig.qpos_idx] = fb_pack[3]
                mujoco.mj_kinematics(self.model, self.d_ik)
                # Measure unconstrained fallback residual against its own chosen contact surface.
                fb_err = 0.0
                for f, reg in regions.items():
                    tip_fb = self.d_ik.site_xpos[rig.tip_site_ids[f - 1]]
                    dx_box = max(reg.x_min - float(tip_fb[0]), 0.0, float(tip_fb[0]) - reg.x_max)
                    dy_box = max(reg.y_min - float(tip_fb[1]), 0.0, float(tip_fb[1]) - reg.y_max)
                    z_short = max(0.0, float(tip_fb[2]) - reg.contact_z(float(np.clip(tip_fb[1], reg.y_min, reg.y_max))))
                    fb_err = max(fb_err, math.hypot(dx_box, dy_box, z_short))
                if fb_err + 0.001 < max_3d_err:
                    self._cache[key] = fb_pack
                    return fb_pack

        wrist_shifted = float(np.linalg.norm(q_press[0:2] - wrist_contact[0:2])) > 0.005
        wrist_anchor = wrist_contact.copy()
        if wrist_shifted:
            wrist_anchor[0:2] = q_press[0:2]
        q_ready = self.solve_ik(
            hand,
            notes,
            ready_tgts,
            q_init=q_press if wrist_shifted else q_contact,
            has_black=has_black,
            lock_wrist=wrist_anchor + np.array([0.0, 0.0, 0.002]),
            lock_wrist_xy_weight=800.0,
            ulnar_flex=ulnar_norm,
        )
        if has_black and (abs(float(q_press[5])) > 0.25 or abs(float(q_press[3])) > 0.22 or wrist_shifted):
            q_hover_prior = q_ready.copy()
            q_hover_prior[0:3] = wrist_anchor + np.array([0.0, 0.0, 0.008])
            q_hover_prior[3] = q_press[3]
            q_hover_prior[5] = q_press[5]
            w_hover_anchor = np.full(28, 0.014, dtype=float)
            w_hover_anchor[0:3] = [800.0, 800.0, 22.0]
            w_hover_anchor[3:10] = [4.0, 0.14, 16.0, 0.015, 0.015, 0.006, 0.012]
            for base in (12, 16, 20, 24):
                w_hover_anchor[base] = 0.06
            q_hover = self.solve_ik(
                hand,
                notes,
                hover_tgts,
                q_init=q_ready,
                has_black=has_black,
                q_anchor=q_hover_prior,
                q_anchor_weights=w_hover_anchor,
                ulnar_flex=ulnar_norm,
            )
        elif has_black and (abs(float(q_press[5])) > 0.13 or abs(float(q_press[3])) > 0.14):
            q_hover_prior = q_ready.copy()
            q_hover_prior[0:3] = wrist_anchor + np.array([0.0, 0.0, 0.008])
            q_hover_prior[5] = q_press[5]
            w_hover_anchor = np.full(28, 0.014, dtype=float)
            w_hover_anchor[0:3] = [800.0, 800.0, 22.0]
            w_hover_anchor[3:10] = [0.35, 0.14, 14.0, 0.015, 0.015, 0.006, 0.012]
            for base in (12, 16, 20, 24):
                w_hover_anchor[base] = 0.06
            q_hover = self.solve_ik(
                hand,
                notes,
                hover_tgts,
                q_init=q_ready,
                has_black=has_black,
                q_anchor=q_hover_prior,
                q_anchor_weights=w_hover_anchor,
                ulnar_flex=ulnar_norm,
            )
        else:
            q_hover = self.solve_ik(
                hand,
                notes,
                hover_tgts,
                q_init=q_ready,
                has_black=has_black,
                lock_wrist=wrist_anchor + np.array([0.0, 0.0, 0.008]),
                lock_wrist_xy_weight=800.0,
                ulnar_flex=ulnar_norm,
            )
        result = (q_hover, q_ready, q_contact, q_press)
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
        """Return (q_hover, q_ready, q_press) for a set of (finger, midi) notes."""
        q_hover, q_ready, _, q_press = self.get_posture_pack(
            hand,
            notes,
            wrist_prior=wrist_prior,
            wrist_prior_xy_weight=wrist_prior_xy_weight,
            ulnar_flex=ulnar_flex,
        )
        return q_hover, q_ready, q_press

    def solve_held_transition(
        self,
        hand: Hand,
        held_notes: list[tuple[int, int]],
        all_target_notes: list[tuple[int, int]],
        q_from: np.ndarray,
        q_to: np.ndarray,
        alpha: float = 0.5,
        ulnar_flex: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Compute intermediate posture pinning held fingertip(s) while entering fingers align over destination XY."""
        _ = alpha
        regions, has_black = self.build_key_regions(hand, all_target_notes)
        from_xy = {f: (x, y) for f, x, y in self.measure_tip_xy(hand, q_from, held_notes)}
        to_xy = {f: (x, y) for f, x, y in self.measure_tip_xy(hand, q_to, all_target_notes)}
        chosen_xy: dict[int, tuple[float, float]] = {}
        held_fingers = {f for f, _ in held_notes}
        for f, _ in all_target_notes:
            reg = regions[f]
            if f in held_fingers and f in from_xy:
                fx, fy = from_xy[f]
                tx, ty = to_xy.get(f, (fx, fy))
                x_m = float(np.clip(0.5 * (fx + tx), reg.x_min, reg.x_max))
                y_m = float(np.clip(0.5 * (fy + ty), reg.y_min, reg.y_max))
            elif f in to_xy:
                tx, ty = to_xy[f]
                x_m = float(np.clip(tx, reg.x_min, reg.x_max))
                y_m = float(np.clip(ty, reg.y_min, reg.y_max))
            else:
                x_m, y_m = reg.x_pref, reg.y_pref
            chosen_xy[f] = (x_m, y_m)

        hover_tgts, _, _, press_tgts = self.build_stage_targets(all_target_notes, regions, chosen_xy)
        mid_tgts: dict[int, np.ndarray] = {}
        tip_weights: dict[int, float] = {}
        for f, _ in held_notes:
            mid_tgts[f] = press_tgts[f] + np.array([0.0, 0.0, -0.0006])
            tip_weights[f] = 3.2
        for f, _ in all_target_notes:
            if f not in held_fingers:
                mid_tgts[f] = np.array(
                    [hover_tgts[f][0], hover_tgts[f][1], max(float(hover_tgts[f][2]) - 0.002, 0.024)],
                    dtype=float,
                )
                tip_weights[f] = 2.4

        w_anchor = np.full(28, 0.014, dtype=float)
        w_anchor[0:8] = 1200.0
        for f in range(1, 6):
            sl = slice(8, 12) if f == 1 else slice(12 + (f - 2) * 4, 16 + (f - 2) * 4)
            if f in held_fingers:
                w_anchor[sl] = 0.40
            else:
                w_anchor[sl.start] = 0.08
                w_anchor[sl.start + 1] = 0.005
                w_anchor[sl.start + 2 : sl.stop] = 0.20

        return self.solve_ik(
            hand,
            all_target_notes,
            mid_tgts,
            q_init=q_to.copy(),
            has_black=has_black,
            max_iters=20,
            tip_weights=tip_weights,
            q_anchor=q_to,
            q_anchor_weights=w_anchor,
            ulnar_flex=ulnar_flex,
        )

    def solve_substitution_bridge(
        self,
        hand: Hand,
        notes_during_bridge: list[tuple[int, int]],
        sub_midi: int,
        f_out: int,
        f_in: int,
        q_from: np.ndarray,
        q_to: np.ndarray,
        finger_x_offsets: Mapping[int, float] | None = None,
        finger_y_offsets: Mapping[int, float] | None = None,
        ulnar_flex: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Solve simultaneous dual-pad bridge posture for silent finger substitution on the same key."""
        _ = sub_midi
        _, _, _, press_tgts, has_black = self.build_targets(
            hand,
            notes_during_bridge,
            finger_x_offsets=finger_x_offsets,
            finger_y_offsets=finger_y_offsets,
        )
        bridge_tgts = dict(press_tgts)
        bridge_tgts[f_out] = press_tgts[f_out] + np.array([0.0, 0.0, -0.0014], dtype=float)
        bridge_tgts[f_in] = press_tgts[f_in] + np.array([0.0, 0.0, -0.0012], dtype=float)
        q_seed = 0.5 * (q_from + q_to)
        tip_weights = {f: (2.4 if f in (f_out, f_in) else 1.5) for f, _ in notes_during_bridge}
        return self.solve_ik(
            hand,
            notes_during_bridge,
            bridge_tgts,
            q_init=q_seed,
            has_black=has_black,
            wrist_prior=q_seed[0:3].copy(),
            wrist_prior_xy_weight=14.0,
            max_iters=22,
            tip_weights=tip_weights,
            ulnar_flex=ulnar_flex,
        )


def apply_hand_impedance_control(
    data: mujoco.MjData,
    rig: HandRigIndices,
    q_des: np.ndarray,
    qd_des: np.ndarray,
) -> None:
    """Drive MuJoCo actuators with gravity/Coriolis compensation plus critically damped PD impedance."""
    q_cur = data.qpos[rig.qpos_idx]
    qd_cur = data.qvel[rig.dof_idx]
    data.ctrl[rig.act_idx] = (
        data.qfrc_bias[rig.dof_idx]
        + rig.kp * (q_des - q_cur)
        + rig.kd * (qd_des - qd_cur)
    )
