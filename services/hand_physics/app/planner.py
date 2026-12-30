"""Unified L4 dual-hand motion planner: coupled 56-DoF dual-hand separation, C2 minimum-jerk collocation spline QP, and 2ms 3D projected CBF anti-scrape filter."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
import math
from typing import Sequence

import mujoco
import numpy as np

from .controller import (
    _FINGER_REST_X_OFFSET_M,
    _OSQP_COLLOC_SETTINGS,
    HandIKSolver,
    PianoRigIndex,
    _assemble_eye_ineq_csc,
    _block_diag_triu_to_csc,
    _solve_osqp_direct,
    apply_hand_impedance_control,
    compute_key_press_feedforward,
    make_resting_qpos,
    normalize_ulnar_flex,
)
from .protocol import (
    HAND_SIM_MIN_MIDI,
    M_HAND_PAD_RADIUS_MM,
    Hand,
    HandSimUlnarProfile,
    KeyContactInput,
    is_black_key,
    key_x_mm,
)

_ZEROS_28 = np.zeros(28, dtype=float)

# Diagonal inverse-weight vector W^{-1} for 2ms low-rank projected CBF (finger joints only during holds).
_CBF_W_INV_28 = np.array(
    [0.0]*8 + [0.35, 1.00, 0.35, 0.15] + [0.45, 1.00, 0.35, 0.15]*4, dtype=float
)

# Diagonal jerk weights for M-knot collocation spline QP (meters^2 vs radians^2 scaling).
_JERK_W_28 = np.array(
    [180.0, 180.0, 140.0, 2.5, 2.5, 3.0, 1.0, 1.0, 1.2, 1.2, 1.0, 0.8] + [1.4, 1.2, 1.0, 0.8]*4, dtype=float
)


@dataclass(frozen=True)
class HandSegment:
    """Piecewise-constant key-contact interval and its solved IK posture targets."""

    start_sec: float
    end_sec: float
    notes: tuple[tuple[int, int], ...]
    unordered_arpeggio: bool
    q_hover: np.ndarray
    q_ready: np.ndarray
    q_contact: np.ndarray
    q_press: np.ndarray
    held_mid: np.ndarray | None = None
    contact_ids: frozenset[int] = frozenset()
    held_from_prev: frozenset[tuple[int, int]] = frozenset()
    sub_bridge_from_prev: np.ndarray | None = None
    sub_out_fingers: frozenset[int] = frozenset()
    sub_in_fingers: frozenset[int] = frozenset()
    target_tip_xy: tuple[tuple[int, float, float], ...] = ()


@dataclass(frozen=True)
class CollocationTransition:
    """C2 clamped cubic spline through M collision-cleared collocation waypoints."""

    t_start: float
    t_end: float
    knots_t: tuple[float, ...]
    knots_q: tuple[np.ndarray, ...]
    knots_v: tuple[np.ndarray, ...]
    is_held_transition: bool = False
    is_substitution: bool = False
    is_cross_flight: bool = False
    is_gap_flight: bool = False

    def eval(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate exact C2 (q, qd) at time t inside [t_start, t_end] in <2us."""
        if t <= self.t_start:
            return self.knots_q[0], _ZEROS_28
        if t >= self.t_end:
            return self.knots_q[-1], _ZEROS_28
        n_seg = len(self.knots_t) - 1
        k = 0
        while k + 1 < n_seg and t >= self.knots_t[k + 1]:
            k += 1
        t0, t1 = self.knots_t[k], self.knots_t[k + 1]
        h = max(1e-5, t1 - t0)
        u = max(0.0, min(1.0, (t - t0) / h))
        u2 = u * u
        u3 = u2 * u
        h00 = 2.0 * u3 - 3.0 * u2 + 1.0
        h10 = u3 - 2.0 * u2 + u
        h01 = -2.0 * u3 + 3.0 * u2
        h11 = u3 - u2
        dh00 = (6.0 * u2 - 6.0 * u) / h
        dh10 = 3.0 * u2 - 4.0 * u + 1.0
        dh01 = (-6.0 * u2 + 6.0 * u) / h
        dh11 = 3.0 * u2 - 2.0 * u

        q0, q1 = self.knots_q[k], self.knots_q[k + 1]
        v0, v1 = self.knots_v[k], self.knots_v[k + 1]
        q = h00 * q0 + (h10 * h) * v0 + h01 * q1 + (h11 * h) * v1
        qd = dh00 * q0 + dh10 * v0 + dh01 * q1 + dh11 * v1
        return q, qd


def _build_c2_clamped_tangents(
    knots_t: tuple[float, ...],
    knots_q: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, ...]:
    """Solve the exact tridiagonal C2 continuity system for clamped cubic spline tangents (v_0 = v_n = 0)."""
    n = len(knots_q)
    tangents: list[np.ndarray] = [np.zeros(28, dtype=float) for _ in range(n)]
    if n <= 2:
        return tuple(tangents)
    m = n - 2
    h = [max(1e-5, knots_t[i + 1] - knots_t[i]) for i in range(n - 1)]
    A = np.zeros((m, m), dtype=float)
    rhs = np.zeros((m, 28), dtype=float)
    for row in range(m):
        i = row + 1
        inv_hl, inv_hr = 1.0 / h[i - 1], 1.0 / h[i]
        A[row, row] = 2.0 * (inv_hl + inv_hr)
        if row > 0:
            A[row, row - 1] = inv_hl
        if row + 1 < m:
            A[row, row + 1] = inv_hr
        rhs[row] = 3.0 * (
            (knots_q[i] - knots_q[i - 1]) * (inv_hl * inv_hl)
            + (knots_q[i + 1] - knots_q[i]) * (inv_hr * inv_hr)
        )
    v_int = np.linalg.solve(A, rhs)
    # Softly cap extreme cubic overshoot on very unequal knot intervals while preserving C2 smoothness on regular knots.
    for row in range(m):
        i = row + 1
        s_l = (knots_q[i] - knots_q[i - 1]) / h[i - 1]
        s_r = (knots_q[i + 1] - knots_q[i]) / h[i]
        lim = 3.0 * np.maximum(np.abs(s_l), np.abs(s_r)) + 0.05
        tangents[i] = np.clip(v_int[row], -lim, lim)
    return tuple(tangents)


class DualHandMotionPlanner:
    """Unified L4 trajectory planner: coupled 56-DoF dual-hand SQP, C2 collocation spline QP, and 2ms 3D CBF."""

    PRE_ATTACK_SEC: float = 0.032
    PRESS_RAMP_SEC: float = 0.012
    RELEASE_LIFT_SEC: float = 0.045
    REST_RETURN_SEC: float = 0.160
    COLD_DESCEND_SEC: float = 0.010

    def __init__(
        self,
        rig_index: PianoRigIndex,
        ik_solver: HandIKSolver,
        contacts: Sequence[KeyContactInput],
        *,
        cold_start_sec: float | None = None,
        ulnar_profile: HandSimUlnarProfile | None = None,
        sim_window: tuple[float, float] | None = None,
    ) -> None:
        self.rig_index = rig_index
        self.ik_solver = ik_solver
        self.contacts = list(contacts)
        self.cold_start_sec = cold_start_sec
        self._sim_window = sim_window
        self.ulnar_flex_by_hand: dict[Hand, tuple[float, float] | None] = {
            "LH": normalize_ulnar_flex((ulnar_profile.LH.flex34, ulnar_profile.LH.flex45))
            if ulnar_profile is not None else None,
            "RH": normalize_ulnar_flex((ulnar_profile.RH.flex34, ulnar_profile.RH.flex45))
            if ulnar_profile is not None else None,
        }
        self._jacp_cbf = np.zeros((3, ik_solver.model.nv), dtype=float)
        self._fromto_cbf = np.zeros(6, dtype=float)
        self._ff_cache: dict[Hand, tuple[float, tuple[tuple[int, int], ...], np.ndarray | None, np.ndarray | None]] = {
            "LH": (-1e9, (), None, None),
            "RH": (-1e9, (), None, None),
        }
        self._cbf_seg_cache: dict[Hand, tuple[int, set[int], tuple[tuple[int, KeyGeometry, float, float, bool, float, float, bool] | None, ...]]] = {}
        self._key_geom_list = rig_index.key_geoms
        self._key_xs = np.array([kg.center_x_m for kg in self._key_geom_list], dtype=float)
        self._key_xs_list: list[float] = [float(kg.center_x_m) for kg in self._key_geom_list]
        self._key_cbf_tuples: tuple[tuple[int, bool, float, float, float, float, float, tuple[int, ...], tuple[int, ...], tuple[int, ...]], ...] = tuple(
            (
                kg.midi, kg.is_black, kg.center_x_m,
                kg.x_min_m, kg.x_max_m, kg.y_min_m, kg.y_max_m,
                kg.geom_ids,
                kg.geom_ids[:1] if (not kg.is_black and len(kg.geom_ids) == 2) else kg.geom_ids,
                kg.geom_ids[1:] if (not kg.is_black and len(kg.geom_ids) == 2) else kg.geom_ids,
            )
            for kg in self._key_geom_list
        )
        self._k_qpos_list: list[int] = rig_index.key_qpos_adr.tolist()
        self._k_lev_list: list[float] = rig_index.key_lever_mm.tolist()
        self._wx_qidx: dict[Hand, int] = {h: int(rig_index.hands[h].qpos_idx[0]) for h in ("LH", "RH")}
        self._wz_qidx: dict[Hand, int] = {h: int(rig_index.hands[h].qpos_idx[2]) for h in ("LH", "RH")}
        self._r_z_by_f: tuple[float, ...] = tuple(M_HAND_PAD_RADIUS_MM[f] / 1000.0 for f in range(1, 6))
        self._r_lat_by_f: tuple[float, ...] = tuple(
            (M_HAND_PAD_RADIUS_MM[f] / 1000.0) * (0.84 if f >= 2 else 1.0) for f in range(1, 6)
        )
        self._cbf_gids_by_hand: dict[Hand, tuple[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]], ...]] = {
            h_k: tuple(
                (
                    tuple(rig_index.hands[h_k].dp_geom_ids[f_i])[:1],
                    tuple(rig_index.hands[h_k].dp_geom_ids[f_i]),
                    tuple(rig_index.hands[h_k].dp_geom_ids[f_i])
                    + ((rig_index.hands[h_k].mp_geom_ids[f_i],) if rig_index.hands[h_k].mp_geom_ids[f_i] >= 0 else ()),
                )
                for f_i in range(5)
            )
            for h_k in ("LH", "RH")
        }

        self.segments: dict[Hand, list[HandSegment]] = {h: self._build_hand_segments(h) for h in ("LH", "RH")}
        self._apply_interhand_separation()
        self._seg_starts: dict[Hand, list[float]] = {h: [s.start_sec for s in self.segments[h]] for h in ("LH", "RH")}
        self._seg_leap_dist: dict[Hand, list[float]] = {
            h: [
                0.0 if i == 0 else float(math.hypot(float(sh[i].q_press[0] - sh[i - 1].q_press[0]), float(sh[i].q_press[1] - sh[i - 1].q_press[1])))
                for i in range(len(sh))
            ]
            for h, sh in self.segments.items()
        }
        self._transitions: dict[Hand, list[CollocationTransition]] = {h: self._build_hand_transitions(h) for h in ("LH", "RH")}
        self._trans_starts: dict[Hand, list[float]] = {h: [tr.t_start for tr in self._transitions[h]] for h in ("LH", "RH")}
        self.rest_qpos: dict[Hand, np.ndarray] = self._build_rest_postures()

    @staticmethod
    def _smoothstep(a: float) -> tuple[float, float]:
        u = max(0.0, min(1.0, a))
        return u * u * (3.0 - 2.0 * u), 6.0 * u * (1.0 - u)

    @staticmethod
    def _finger_slice(finger: int) -> slice:
        if finger == 1:
            return slice(8, 12)
        b = 12 + (finger - 2) * 4
        return slice(b, b + 4)

    def _build_rest_postures(self) -> dict[Hand, np.ndarray]:
        out: dict[Hand, np.ndarray] = {}
        for hand in ("LH", "RH"):
            rig = self.rig_index.hands[hand]
            other: Hand = "RH" if hand == "LH" else "LH"
            tx_override: float | None = None
            if not self.segments[hand] and self.segments[other]:
                other_xs = [float(s.q_press[0]) for s in self.segments[other]]
                if hand == "LH":
                    min_other = min(other_xs)
                    if abs(float(rig.ref_qpos[0]) - min_other) < 0.20:
                        tx_override = max(0.08, min_other - 0.24)
                else:
                    max_other = max(other_xs)
                    if abs(float(rig.ref_qpos[0]) - max_other) < 0.20:
                        tx_override = min(1.12, max_other + 0.24)
            out[hand] = make_resting_qpos(rig, tx_override)
        return out

    @staticmethod
    def _is_contiguous_held(
        prev_contacts: list[tuple[int, KeyContactInput]],
        cur_contacts: list[tuple[int, KeyContactInput]],
    ) -> frozenset[tuple[int, int]]:
        prev_ids = {idx for idx, _ in prev_contacts}
        return frozenset((int(c.finger), int(c.midi)) for idx, c in cur_contacts if idx in prev_ids)

    @staticmethod
    def _detect_substitutions(
        prev_contacts: list[tuple[int, KeyContactInput]],
        cur_contacts: list[tuple[int, KeyContactInput]],
    ) -> list[tuple[int, int, int]]:
        pairs: list[tuple[int, int, int]] = []
        for _, c_in in cur_contacts:
            if not c_in.silentSubstitution:
                continue
            for _, c_out in prev_contacts:
                if (
                    int(c_out.midi) == int(c_in.midi)
                    and int(c_out.finger) != int(c_in.finger)
                    and abs(float(c_out.endSec) - float(c_in.startSec)) < 1e-5
                ):
                    pairs.append((int(c_out.finger), int(c_in.finger), int(c_in.midi)))
                    break
        return pairs

    def _build_hand_segments(self, hand: Hand) -> list[HandSegment]:
        indexed_contacts = [(idx, c) for idx, c in enumerate(self.contacts) if c.hand == hand]
        if not indexed_contacts:
            return []

        events = sorted(
            {float(c.startSec) for _, c in indexed_contacts} | {float(c.endSec) for _, c in indexed_contacts}
        )
        raw_intervals: list[
            tuple[float, float, tuple[tuple[int, int], ...], bool, list[tuple[int, KeyContactInput]]]
        ] = []
        for idx in range(len(events) - 1):
            t_a, t_b = events[idx], events[idx + 1]
            if t_b - t_a <= 1e-7:
                continue
            t_mid = 0.5 * (t_a + t_b)
            active = [(cid, c) for cid, c in indexed_contacts if c.startSec <= t_mid < c.endSec]
            if not active:
                continue
            unordered = any(bool(c.ambiguousArpeggio) for _, c in active)
            by_finger: dict[int, int] = {}
            for _, c in sorted(
                active,
                key=lambda item: (
                    float(item[1].startSec),
                    -1 if item[1].arpeggioOrder is None else int(item[1].arpeggioOrder),
                    int(item[1].finger),
                ),
            ):
                if not c.ambiguousArpeggio:
                    by_finger[int(c.finger)] = int(c.midi)
            notes = tuple(sorted(by_finger.items()))
            if not notes:
                continue
            raw_intervals.append((t_a, t_b, notes, unordered, active))

        if not raw_intervals:
            return []

        rig = self.rig_index.hands[hand]
        sign = 1.0 if hand == "LH" else -1.0
        est_wrists: list[np.ndarray] = []
        for _, _, notes, _, _ in raw_intervals:
            xs = [key_x_mm(m) / 1000.0 - sign * _FINGER_REST_X_OFFSET_M[f] for f, m in notes]
            wy = 0.215 if any(is_black_key(m) for _, m in notes) else 0.240
            est_wrists.append(np.array([float(np.mean(xs)), wy, 0.056], dtype=float))

        # Dual-pad separation offsets for silent finger substitution pairs
        interval_x_offsets: list[dict[int, float]] = [{} for _ in raw_intervals]
        interval_y_offsets: list[dict[int, float]] = [{} for _ in raw_intervals]
        sub_pairs_by_idx: dict[int, list[tuple[int, int, int]]] = {}
        for i in range(1, len(raw_intervals)):
            t_prev_end = raw_intervals[i - 1][1]
            t_a = raw_intervals[i][0]
            if abs(t_prev_end - t_a) >= 1e-5:
                continue
            subs = self._detect_substitutions(raw_intervals[i - 1][4], raw_intervals[i][4])
            if subs:
                sub_pairs_by_idx[i] = subs
                for f_out, f_in, sub_midi in subs:
                    if is_black_key(sub_midi):
                        sep_y = 0.0095
                        if f_out < f_in:
                            interval_y_offsets[i - 1][f_out] = sep_y
                            interval_y_offsets[i][f_in] = -sep_y
                        else:
                            interval_y_offsets[i - 1][f_out] = -sep_y
                            interval_y_offsets[i][f_in] = sep_y
                    else:
                        sep_x = 0.0068
                        out_dir = 1.0 if ((hand == "LH" and f_out < f_in) or (hand == "RH" and f_out > f_in)) else -1.0
                        interval_x_offsets[i - 1][f_out] = out_dir * sep_x
                        interval_x_offsets[i][f_in] = -out_dir * sep_x

        segments: list[HandSegment] = []
        ulnar_flex = self.ulnar_flex_by_hand[hand]

        # When planning a bounded streaming window, retain ALL raw_intervals in est_wrists (full 0.500s lookahead)
        # while solving full IK only for intervals reachable during [win_lo, win_hi] and their active transition neighbors.
        keep_mask: list[bool] | None = None
        if self._sim_window is not None:
            win_lo, win_hi = self._sim_window
            n_raw = len(raw_intervals)
            keep_mask = [
                (t_b >= win_lo - 0.05 and t_a <= win_hi + 0.05)
                for t_a, t_b, _, _, _ in raw_intervals
            ]
            # Include ONLY immediate prev/next transition neighbors of in-window intervals (never cascade!).
            for i_k, is_in in enumerate(list(keep_mask)):
                if is_in:
                    if i_k > 0 and raw_intervals[i_k][0] - raw_intervals[i_k - 1][1] <= 0.35 and raw_intervals[i_k][0] <= win_hi + 0.08:
                        keep_mask[i_k - 1] = True
                    if i_k + 1 < n_raw and raw_intervals[i_k + 1][0] - raw_intervals[i_k][1] <= 0.35 and raw_intervals[i_k][1] <= win_hi + 0.08:
                        keep_mask[i_k + 1] = True
            # Propagate backward along contiguous held/substitution chains so prev_tip_map is always exact.
            for i_k in range(n_raw - 1, 0, -1):
                if keep_mask[i_k] and abs(raw_intervals[i_k - 1][1] - raw_intervals[i_k][0]) < 1e-5:
                    if i_k in sub_pairs_by_idx or self._is_contiguous_held(raw_intervals[i_k - 1][4], raw_intervals[i_k][4]):
                        keep_mask[i_k - 1] = True

        for i, (t_a, t_b, notes, unordered, active_items) in enumerate(raw_intervals):
            if keep_mask is not None and not keep_mask[i]:
                continue
            held_from_prev: frozenset[tuple[int, int]] = frozenset()
            if i > 0 and abs(raw_intervals[i - 1][1] - t_a) < 1e-5 and segments:
                held_from_prev = self._is_contiguous_held(raw_intervals[i - 1][4], active_items)

            cluster = [est_wrists[i]]
            has_held_neighbor = bool(held_from_prev)
            if held_from_prev:
                w = 3 if len(raw_intervals[i - 1][2]) > len(notes) else 1
                cluster.extend([est_wrists[i - 1]] * w)
            if i + 1 < len(raw_intervals) and abs(t_b - raw_intervals[i + 1][0]) < 1e-5:
                if self._is_contiguous_held(active_items, raw_intervals[i + 1][4]):
                    has_held_neighbor = True
                    w = 3 if len(raw_intervals[i + 1][2]) > len(notes) else 1
                    cluster.extend([est_wrists[i + 1]] * w)
            if not has_held_neighbor:
                for step_d in (-1, 1):
                    j = i + step_d
                    while 0 <= j < len(raw_intervals):
                        a_j, b_j = (j, j + 1) if step_d < 0 else (j - 1, j)
                        if raw_intervals[b_j][0] - raw_intervals[a_j][1] > 0.35:
                            break
                        if abs(est_wrists[j][0] - est_wrists[i][0]) > 0.018:
                            break
                        cluster.append(est_wrists[j])
                        j += step_d

            wrist_prior = np.clip(np.mean(cluster, axis=0), rig.q_lo[0:3], rig.q_hi[0:3]) if len(cluster) > 1 else None
            prior_w = 10.0
            if has_held_neighbor and wrist_prior is not None:
                prior_w = 45.0 if abs(float(wrist_prior[0] - est_wrists[i][0])) <= 0.025 else 15.0

            seg_x_off = dict(interval_x_offsets[i])
            seg_y_off = dict(interval_y_offsets[i])
            if held_from_prev and i > 0:
                prev_tip_map = {f: (px, py) for f, px, py in segments[-1].target_tip_xy}
                for fh, mh in held_from_prev:
                    if fh in prev_tip_map and fh not in seg_y_off and fh not in (1, 5):
                        _, py = prev_tip_map[fh]
                        kg_h = self.rig_index.key_geoms[mh - HAND_SIM_MIN_MIDI]
                        base_y = -0.096 if kg_h.is_black else -0.138
                        seg_y_off[fh] = base_y - py

            q_hover, q_ready, q_contact, q_press = self.ik_solver.get_posture_pack(
                hand, list(notes), wrist_prior=wrist_prior, wrist_prior_xy_weight=prior_w,
                finger_x_offsets=seg_x_off or None,
                finger_y_offsets=seg_y_off or None,
                ulnar_flex=ulnar_flex,
            )
            if float(q_hover[2]) < float(q_press[2]) + 0.012:
                q_hover = q_hover.copy()
                q_hover[2] = min(float(rig.q_hi[2]), float(q_press[2]) + 0.016)
                q_ready = 0.5 * (q_hover + q_press)

            held_mid: np.ndarray | None = None
            sub_bridge_q: np.ndarray | None = None
            sub_out_fs: set[int] = set()
            sub_in_fs: set[int] = set()

            if i in sub_pairs_by_idx and i > 0:
                subs = sub_pairs_by_idx[i]
                f_out, f_in, sub_midi = subs[0]
                sub_out_fs = {fo for fo, _, _ in subs}
                sub_in_fs = {fi for _, fi, _ in subs}
                bridge_notes = list(notes)
                existing_fs = {f for f, _ in bridge_notes}
                for fo, _, sm in subs:
                    if fo not in existing_fs:
                        bridge_notes.append((fo, sm))
                bridge_x_off = dict(interval_x_offsets[i])
                bridge_y_off = dict(interval_y_offsets[i])
                for fo, _, _ in subs:
                    if fo in interval_x_offsets[i - 1]:
                        bridge_x_off[fo] = interval_x_offsets[i - 1][fo]
                    if fo in interval_y_offsets[i - 1]:
                        bridge_y_off[fo] = interval_y_offsets[i - 1][fo]
                sub_bridge_q = self.ik_solver.solve_substitution_bridge(
                    hand, bridge_notes, sub_midi, f_out, f_in, segments[-1].q_press, q_press,
                    finger_x_offsets=bridge_x_off or None, finger_y_offsets=bridge_y_off or None,
                    ulnar_flex=ulnar_flex,
                )
            elif held_from_prev and i > 0:
                held_mid = self.ik_solver.solve_held_transition(
                    hand, list(held_from_prev), list(notes), segments[-1].q_press, q_press, ulnar_flex=ulnar_flex
                )

            segments.append(
                HandSegment(
                    start_sec=t_a, end_sec=t_b, notes=notes, unordered_arpeggio=unordered,
                    q_hover=q_hover, q_ready=q_ready, q_contact=q_contact, q_press=q_press,
                    held_mid=held_mid, contact_ids=frozenset(cid for cid, _ in active_items),
                    held_from_prev=held_from_prev, sub_bridge_from_prev=sub_bridge_q,
                    sub_out_fingers=frozenset(sub_out_fs), sub_in_fingers=frozenset(sub_in_fs),
                    target_tip_xy=self.ik_solver.measure_tip_xy(hand, q_press, list(notes)),
                )
            )
        return segments

    @staticmethod
    def _tuck_inactive_thumb(seg: HandSegment) -> HandSegment:
        if any(f == 1 for f, _ in seg.notes):
            return seg
        out = []
        for q in (seg.q_hover, seg.q_ready, seg.q_contact, seg.q_press):
            qc = q.copy()
            qc[8] = min(float(qc[8]), -0.45)
            qc[9] = min(float(qc[9]), -0.35)
            out.append(qc)
        return replace(seg, q_hover=out[0], q_ready=out[1], q_contact=out[2], q_press=out[3])

    @classmethod
    def _high_clear_pose(
        cls, rig, base_q: np.ndarray, *, z_target: float = 0.145, shift_x: float = 0.0,
    ) -> np.ndarray:
        q = base_q.copy()
        q[0] = float(np.clip(float(q[0]) + shift_x, rig.q_lo[0], rig.q_hi[0]))
        q[2] = min(float(rig.q_hi[2]), max(float(q[2]), z_target))
        q[4] = min(float(q[4]), 0.10)
        q[8] = min(float(q[8]), -0.32)
        q[9] = min(float(q[9]), -0.30)
        for f in (2, 3, 4, 5):
            sl = cls._finger_slice(f)
            q[sl.start + 1] = min(float(q[sl.start + 1]), -0.20)
            q[sl.start + 2] = max(float(q[sl.start + 2]), 0.45)
            q[sl.start + 3] = max(float(q[sl.start + 3]), 0.25)
        return np.clip(q, rig.q_lo, rig.q_hi)

    def _min_interhand_distance(self, q_lh: np.ndarray, q_rh: np.ndarray) -> float:
        rig_l, rig_r = self.rig_index.hands["LH"], self.rig_index.hands["RH"]
        d = self.ik_solver.d_ik
        d.qpos[rig_l.qpos_idx] = q_lh
        d.qpos[rig_r.qpos_idx] = q_rh
        mujoco.mj_kinematics(self.ik_solver.model, d)
        min_d = 0.05
        for gl in rig_l.all_geom_ids:
            pl = d.geom_xpos[gl]
            for gr in rig_r.all_geom_ids:
                pr = d.geom_xpos[gr]
                if abs(float(pl[0] - pr[0])) > 0.07 or abs(float(pl[1] - pr[1])) > 0.09 or abs(float(pl[2] - pr[2])) > 0.06:
                    continue
                dist = float(mujoco.mj_geomDistance(self.ik_solver.model, d, gl, gr, 0.05, self._fromto_cbf))
                if dist < min_d:
                    min_d = dist
        return min_d

    def _apply_interhand_separation(self) -> None:
        """Resolve crossed and close dual-hand passages via coupled 56-DoF dual-hand manifold SQP."""
        self._cross_over_segs: dict[Hand, set[int]] = {"LH": set(), "RH": set()}
        self._cross_under_segs: dict[Hand, set[int]] = {"LH": set(), "RH": set()}
        self._cross_retreat_segs: dict[Hand, set[int]] = {"LH": set(), "RH": set()}
        self._cross_handoff_enter_segs: dict[Hand, set[int]] = {"LH": set(), "RH": set()}
        self._cross_flight_gaps: dict[Hand, set[int]] = {"LH": set(), "RH": set()}

        lh_segs, rh_segs = self.segments["LH"], self.segments["RH"]
        if not lh_segs or not rh_segs:
            return

        over_lh: set[int] = set()
        under_rh: set[int] = set()
        over_rh: set[int] = set()
        under_lh: set[int] = set()
        close_pairs: list[tuple[int, int]] = []
        overlap_map: dict[tuple[Hand, int], list[int]] = {}

        # 1. Identify overlapping LH/RH segments within 18cm lateral proximity (crossed vs close side-by-side).
        for idx_l, sl in enumerate(lh_segs):
            lh_mean_x = float(np.mean([key_x_mm(m) / 1000.0 for _, m in sl.notes]))
            for idx_r, sr in enumerate(rh_segs):
                if sl.end_sec <= sr.start_sec + 1e-6 or sr.end_sec <= sl.start_sec + 1e-6:
                    continue
                rh_mean_x = float(np.mean([key_x_mm(m) / 1000.0 for _, m in sr.notes]))
                wrist_gap = float(sr.q_press[0] - sl.q_press[0])
                if lh_mean_x >= rh_mean_x - 0.005 or wrist_gap < 0.030:
                    if lh_mean_x >= rh_mean_x:
                        over_lh.add(idx_l)
                        under_rh.add(idx_r)
                        overlap_map.setdefault(("LH", idx_l), []).append(idx_r)
                    else:
                        over_rh.add(idx_r)
                        under_lh.add(idx_l)
                        overlap_map.setdefault(("RH", idx_r), []).append(idx_l)
                elif abs(wrist_gap) < 0.180:
                    close_pairs.append((idx_l, idx_r))

        # 2. Adjacent cross-over arrivals/departures within 60ms.
        for idx_l, sl in enumerate(lh_segs):
            lh_mean_x = float(np.mean([key_x_mm(m) / 1000.0 for _, m in sl.notes]))
            for idx_r, sr in enumerate(rh_segs):
                gap_lr = max(sr.start_sec - sl.end_sec, sl.start_sec - sr.end_sec)
                if -1e-6 <= gap_lr <= 0.060 and lh_mean_x > float(np.mean([key_x_mm(m) / 1000.0 for _, m in sr.notes])) + 0.015:
                    over_lh.add(idx_l)
                    under_rh.add(idx_r)
                    overlap_map.setdefault(("LH", idx_l), []).append(idx_r)

        # 3. Mark high-arc flights entering/leaving crossed segments FIRST, then resolve role flips so a hand
        # about to cross over the other hand stays consistently OVER rather than flipping under->over through it!
        for hand, other, over_set, under_set in (("LH", "RH", set(over_lh), under_rh), ("RH", "LH", set(over_rh), under_lh)):
            segs_h, segs_o = self.segments[hand], self.segments[other]
            for i in range(len(segs_h) - 1):
                if i in over_set or (i + 1) in over_set:
                    self._cross_flight_gaps[hand].add(i)
                    t0, t1 = segs_h[i].end_sec, segs_h[i + 1].start_sec
                    for j, oseg in enumerate(segs_o):
                        if oseg.end_sec > t0 - 0.03 and oseg.start_sec < t1 + 0.03:
                            under_set.add(j)

        for demoted_r in list(over_rh & under_rh):
            sr = rh_segs[demoted_r]
            for idx_l, sl in enumerate(lh_segs):
                if sl.end_sec > sr.start_sec + 1e-6 and sr.end_sec > sl.start_sec + 1e-6 and idx_l in under_lh:
                    under_lh.discard(idx_l)
                    over_lh.add(idx_l)
                    overlap_map.setdefault(("LH", idx_l), []).append(demoted_r)
        over_rh -= under_rh

        # 4. Same-key or near-key handoffs (retreat departing hand promptly).
        over_by_hand: dict[Hand, set[int]] = {"LH": over_lh, "RH": over_rh}
        for hand, other in (("LH", "RH"), ("RH", "LH")):
            segs_h, segs_o = self.segments[hand], self.segments[other]
            for i, seg in enumerate(segs_h):
                if i in over_by_hand[hand]:
                    continue
                seg_midis = {m for _, m in seg.notes}
                seg_x = float(seg.q_press[0])
                for j, oseg in enumerate(segs_o):
                    if j in over_by_hand[other]:
                        continue
                    if abs(oseg.start_sec - seg.end_sec) <= 0.035:
                        if (seg_midis & {m for _, m in oseg.notes}) or abs(float(oseg.q_press[0]) - seg_x) < 0.085:
                            self._cross_retreat_segs[hand].add(i)
                            self._cross_handoff_enter_segs[other].add(j)
                            (under_rh if other == "RH" else under_lh).add(j)

        # 5. Coupled 56-DoF Dual-Hand Manifold SQP for every crossed over/under cluster!
        # No hardcoded z_pref=0.095/0.072 or has_black_o: gentle opposing Z symmetry breaking (+18mm / -12mm
        # soft priors) guides the bilateral mj_geomDistance(LH, RH) >= 8mm barrier into the clean over/under basin
        # while BOTH hands preserve full W_tip key-bottom contact.
        solved_under: dict[Hand, set[int]] = {"LH": set(), "RH": set()}
        for over_h, under_h, over_set in (("LH", "RH", over_lh), ("RH", "LH", over_rh)):
            segs_o, segs_u = self.segments[over_h], self.segments[under_h]
            rig_o, rig_u = self.rig_index.hands[over_h], self.rig_index.hands[under_h]
            for idx_o in sorted(over_set):
                so = segs_o[idx_o]
                partners = overlap_map.get((over_h, idx_o), [])
                if not partners:
                    continue
                so_x = float(np.mean([key_x_mm(m) / 1000.0 for _, m in so.notes]))
                best_p = min(partners, key=lambda j: abs(float(np.mean([key_x_mm(m) / 1000.0 for _, m in segs_u[j].notes])) - so_x))
                su = segs_u[best_p]

                o_prior = so.q_press[0:3].copy()
                o_prior[1] = max(float(rig_o.q_lo[1]), min(float(o_prior[1]), 0.195))
                u_prior = su.q_press[0:3].copy()
                u_prior[1] = min(float(rig_u.q_hi[1]), max(float(u_prior[1]), 0.242))

                z_o_prior = (0.094, 180.0)
                z_u_prior = (0.048, 280.0)
                if over_h == "LH":
                    lh_pack, rh_pack = self.ik_solver.get_dual_hand_posture_pack(
                        list(so.notes), list(su.notes),
                        lh_wrist_prior=o_prior, rh_wrist_prior=u_prior,
                        lh_z_prior=z_o_prior, rh_z_prior=z_u_prior,
                        lh_ulnar_flex=self.ulnar_flex_by_hand["LH"], rh_ulnar_flex=self.ulnar_flex_by_hand["RH"],
                        interhand_min_dist_m=0.008,
                    )
                    o_pack, u_pack = lh_pack, rh_pack
                else:
                    lh_pack, rh_pack = self.ik_solver.get_dual_hand_posture_pack(
                        list(su.notes), list(so.notes),
                        lh_wrist_prior=u_prior, rh_wrist_prior=o_prior,
                        lh_z_prior=z_u_prior, rh_z_prior=z_o_prior,
                        lh_ulnar_flex=self.ulnar_flex_by_hand["LH"], rh_ulnar_flex=self.ulnar_flex_by_hand["RH"],
                        interhand_min_dist_m=0.008,
                    )
                    u_pack, o_pack = lh_pack, rh_pack

                # Update under-hand partner with compact hover so it stays clear under over-hand dorsum
                qh_u = u_pack[0].copy()
                qh_u[2] = min(float(rig_u.q_hi[2]), max(float(u_pack[3][2]) + 0.012, min(float(qh_u[2]), 0.062)))
                segs_u[best_p] = self._tuck_inactive_thumb(
                    replace(su, q_hover=qh_u, q_ready=u_pack[1], q_contact=u_pack[2], q_press=u_pack[3],
                            target_tip_xy=self.ik_solver.measure_tip_xy(under_h, u_pack[3], list(su.notes)))
                )
                solved_under[under_h].add(best_p)
                self._cross_under_segs[under_h].add(best_p)

                # Solve any remaining overlapping under-hand partners against the over-hand posture
                qh_o_cur, qr_o_cur, qc_o_cur, qp_o_cur = o_pack
                for j_p in partners:
                    if j_p == best_p:
                        continue
                    sj = segs_u[j_p]
                    uj_prior = sj.q_press[0:3].copy()
                    uj_prior[1] = min(float(rig_u.q_hi[1]), max(float(uj_prior[1]), 0.242))
                    if self._min_interhand_distance(
                        qp_o_cur if over_h == "LH" else sj.q_press,
                        sj.q_press if over_h == "LH" else qp_o_cur,
                    ) < 0.008:
                        uj_pack = self.ik_solver.get_posture_pack(
                            under_h, list(sj.notes), wrist_prior=uj_prior, wrist_prior_xy_weight=10.0,
                            ulnar_flex=self.ulnar_flex_by_hand[under_h], other_hand_qpos=qp_o_cur,
                            interhand_min_dist_m=0.008, wrist_z_prior=(0.052, 180.0),
                        )
                        qh_uj = uj_pack[0].copy()
                        qh_uj[2] = min(float(rig_u.q_hi[2]), max(float(uj_pack[3][2]) + 0.012, min(float(qh_uj[2]), 0.062)))
                        segs_u[j_p] = self._tuck_inactive_thumb(
                            replace(sj, q_hover=qh_uj, q_ready=uj_pack[1], q_contact=uj_pack[2], q_press=uj_pack[3],
                                    target_tip_xy=self.ik_solver.measure_tip_xy(under_h, uj_pack[3], list(sj.notes)))
                        )
                        solved_under[under_h].add(j_p)
                        self._cross_under_segs[under_h].add(j_p)

                qh_o = self._high_clear_pose(rig_o, qp_o_cur, z_target=max(float(qp_o_cur[2]) + 0.018, 0.114))
                segs_o[idx_o] = self._tuck_inactive_thumb(
                    replace(so, q_hover=qh_o, q_ready=qr_o_cur, q_contact=qc_o_cur, q_press=qp_o_cur,
                            target_tip_xy=self.ik_solver.measure_tip_xy(over_h, qp_o_cur, list(so.notes)))
                )
                self._cross_over_segs[over_h].add(idx_o)

        # Solve any remaining flight-under segments that didn't directly overlap an over-hand press
        for under_h, under_set in (("RH", under_rh - over_rh), ("LH", under_lh - over_lh)):
            segs_u, rig_u = self.segments[under_h], self.rig_index.hands[under_h]
            for idx_u in sorted(under_set - solved_under[under_h]):
                su = segs_u[idx_u]
                u_prior = su.q_press[0:3].copy()
                u_prior[1] = min(float(rig_u.q_hi[1]), max(float(u_prior[1]), 0.242))
                qh, qr, qc, qp = self.ik_solver.get_posture_pack(
                    under_h, list(su.notes), wrist_prior=u_prior, wrist_prior_xy_weight=12.0,
                    ulnar_flex=self.ulnar_flex_by_hand[under_h], wrist_z_prior=(0.052, 180.0),
                )
                qh_u = qh.copy()
                qh_u[2] = min(float(rig_u.q_hi[2]), max(float(qp[2]) + 0.012, min(float(qh_u[2]), 0.062)))
                segs_u[idx_u] = self._tuck_inactive_thumb(
                    replace(su, q_hover=qh_u, q_ready=qr, q_contact=qc, q_press=qp,
                            target_tip_xy=self.ik_solver.measure_tip_xy(under_h, qp, list(su.notes)))
                )
                self._cross_under_segs[under_h].add(idx_u)

        # 6. Close side-by-side pairs (< 18cm): trigger coupled 56-DoF dual-hand SQP ONLY if mj_geomDistance < 8mm.
        for idx_l, idx_r in close_pairs:
            if idx_l in over_lh or idx_r in over_rh:
                continue
            sl = self._tuck_inactive_thumb(lh_segs[idx_l])
            sr = self._tuck_inactive_thumb(rh_segs[idx_r])
            lh_segs[idx_l], rh_segs[idx_r] = sl, sr
            if self._min_interhand_distance(sl.q_press, sr.q_press) >= 0.008:
                continue
            lh_pack, rh_pack = self.ik_solver.get_dual_hand_posture_pack(
                list(sl.notes), list(sr.notes),
                lh_wrist_prior=sl.q_press[0:3].copy(), rh_wrist_prior=sr.q_press[0:3].copy(),
                lh_q_init=sl.q_press, rh_q_init=sr.q_press,
                lh_ulnar_flex=self.ulnar_flex_by_hand["LH"], rh_ulnar_flex=self.ulnar_flex_by_hand["RH"],
                interhand_min_dist_m=0.008,
            )
            lh_segs[idx_l] = self._tuck_inactive_thumb(
                replace(sl, q_hover=lh_pack[0], q_ready=lh_pack[1], q_contact=lh_pack[2], q_press=lh_pack[3],
                        target_tip_xy=self.ik_solver.measure_tip_xy("LH", lh_pack[3], list(sl.notes)))
            )
            rh_segs[idx_r] = self._tuck_inactive_thumb(
                replace(sr, q_hover=rh_pack[0], q_ready=rh_pack[1], q_contact=rh_pack[2], q_press=rh_pack[3],
                        target_tip_xy=self.ik_solver.measure_tip_xy("RH", rh_pack[3], list(sr.notes)))
            )

    def _active_other_qpos_at(self, hand: Hand, t: float) -> np.ndarray | None:
        other: Hand = "RH" if hand == "LH" else "LH"
        for oseg in self.segments[other]:
            if oseg.start_sec - 0.04 <= t <= oseg.end_sec + 0.04:
                return oseg.q_press
        return None

    def _solve_collocation_waypoints(
        self, hand: Hand, prev_seg: HandSegment, next_seg: HandSegment, knots_q_init: list[np.ndarray], *,
        is_repeat: bool, is_cross_flight: bool, opp_qpos: np.ndarray | None, is_under_tr: bool = False,
    ) -> list[np.ndarray]:
        """Optimize M interior collocation waypoints with minimum-jerk objective + full clearance barriers."""
        M = len(knots_q_init)
        if M == 0:
            return []
        rig = self.rig_index.hands[hand]
        other_rig = self.rig_index.hands["RH" if hand == "LH" else "LH"]
        model = self.ik_solver.model
        d_fk = self.ik_solver.d_ik

        q_start, q_end = prev_seg.q_press, next_seg.q_press
        prev_map, next_map = dict(prev_seg.notes), dict(next_seg.notes)
        held_set = {f for f, _ in next_seg.held_from_prev}
        departing_fs = {f for f in prev_map if f not in held_set}
        entering_fs = {f for f in next_map if f not in held_set}
        all_midis = set(prev_map.values()) | set(next_map.values())
        all_xs = [key_x_mm(m) / 1000.0 for m in all_midis]
        x_lo, x_hi = min(all_xs) - 0.045, max(all_xs) + 0.045
        crossed_blacks = [kg for kg in self._key_geom_list if kg.is_black and x_lo <= kg.center_x_m <= x_hi]

        held_targets: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if held_set:
            d_fk.qpos[rig.qpos_idx] = q_start
            mujoco.mj_kinematics(model, d_fk)
            p_s = {f: d_fk.site_xpos[rig.tip_site_ids[f - 1]].copy() for f in held_set}
            d_fk.qpos[rig.qpos_idx] = q_end
            mujoco.mj_kinematics(model, d_fk)
            p_e = {f: d_fk.site_xpos[rig.tip_site_ids[f - 1]].copy() for f in held_set}
            held_targets = {f: (p_s[f], p_e[f]) for f in held_set}

        knots = [np.clip(q.copy(), rig.q_lo, rig.q_hi) for q in knots_q_init]
        n_q = M * 28
        jacp = self._jacp_cbf

        # Constant minimum-jerk Hessian over M interior knots (clamped phantom endpoints q_{-1}=q_0, q_{M+2}=q_{M+1})
        H_jerk = np.zeros((n_q, n_q), dtype=float)
        g_const = np.zeros(n_q, dtype=float)
        w_seed = 0.12 * _JERK_W_28
        for m in range(0, M + 2):
            const_vec = np.zeros(28, dtype=float)
            var_terms: list[tuple[int, float]] = []
            for k_idx, coeff in ((m - 1, 1.0), (m, -2.0), (m + 1, 1.0)):
                if k_idx <= 0:
                    const_vec += coeff * q_start
                elif k_idx >= M + 1:
                    const_vec += coeff * q_end
                else:
                    var_terms.append((k_idx - 1, coeff))
            for bi, ci in var_terms:
                si = slice(bi * 28, (bi + 1) * 28)
                g_const[si] += (ci * _JERK_W_28) * const_vec
                for bj, cj in var_terms:
                    sj = slice(bj * 28, (bj + 1) * 28)
                    H_jerk[si, sj] += np.diag((ci * cj) * _JERK_W_28)
        for bi in range(M):
            si = slice(bi * 28, (bi + 1) * 28)
            H_jerk[si, si] += np.diag(w_seed)
            g_const[si] -= w_seed * knots_q_init[bi]

        sign_h = 1.0 if hand == "RH" else -1.0
        dy_fwd_col = float(prev_seg.q_press[1] - next_seg.q_press[1])
        f1_to_black = (
            (not is_under_tr)
            and (1 in next_map)
            and is_black_key(next_map[1])
            and (1 not in prev_map or not is_black_key(prev_map[1]))
        )
        prev_y_by_f = {f: py for f, _, py in prev_seg.target_tip_xy}
        has_canyon_depart = (not held_set) and (not is_under_tr) and (not is_repeat) and any(
            fd >= 2 and (not is_black_key(prev_map[fd])) and (prev_y_by_f.get(fd, -0.15) > -0.120 or dy_fwd_col > 0.008)
            for fd in departing_fs
        )
        z_gate_pad = (
            0.050
            if (
                (not is_under_tr)
                and (not is_repeat)
                and abs(float(next_seg.q_press[0] - prev_seg.q_press[0])) <= 0.14
                and (opp_qpos is None or abs(float(opp_qpos[0]) - float(next_seg.q_press[0])) > 0.18)
            )
            else 0.003
        )
        # Always run minimum-jerk SQP on iter 0 (no early skip before optimization!)
        for sqp_it in range(2):
            ineq_rows: list[tuple[list[int], list[float], float, float]] = []
            H_extra = np.zeros((n_q, n_q), dtype=float)
            g_extra = np.zeros(n_q, dtype=float)
            max_viol = 0.0

            for bi in range(M):
                q_m = knots[bi]
                off = bi * 28
                d_fk.qpos[rig.qpos_idx] = q_m
                if opp_qpos is not None:
                    d_fk.qpos[other_rig.qpos_idx] = opp_qpos
                mujoco.mj_kinematics(model, d_fk)
                mujoco.mj_comPos(model, d_fk)
                frac = float(bi + 1) / float(M + 1)
                tip_pts = [d_fk.site_xpos[rig.tip_site_ids[f - 1]].copy() for f in range(1, 6)]

                # (1) Held-note pinning
                for fh in held_set:
                    p_s, p_e = held_targets[fh]
                    p_tgt = (1.0 - frac) * p_s + frac * p_e + np.array([0.0, 0.0, -0.0028], dtype=float)
                    err = tip_pts[fh - 1] - p_tgt
                    max_viol = max(max_viol, float(np.linalg.norm(err)))
                    mujoco.mj_jacSite(model, d_fk, jacp, None, rig.tip_site_ids[fh - 1])
                    J = jacp[:, rig.dof_idx]
                    W_h = np.diag([5500.0, 3000.0, 12500.0])
                    H_extra[off : off + 28, off : off + 28] += J.T @ W_h @ J
                    g_extra[off : off + 28] += J.T @ (W_h @ err)

                # (2) Departing & same-key repeat lift clearance (clear +12mm black-key ridge cleanly)
                if bi == 0:
                    for fd in departing_fs:
                        kg_d = self._key_geom_list[prev_map[fd] - HAND_SIM_MIN_MIDI]
                        r_z = M_HAND_PAD_RADIUS_MM[fd] / 1000.0
                        if fd == 1:
                            min_dep_z = 0.0245 if (f1_to_black and not held_set) else 0.0140
                        else:
                            min_dep_z = 0.0250 if not held_set else 0.0180
                        z_req = max(min_dep_z, kg_d.z_top_m + r_z + (0.0110 if is_repeat else (0.0055 if fd == 1 else 0.0085)))
                        z_cur = float(tip_pts[fd - 1][2])
                        if z_cur < z_req + z_gate_pad:
                            max_viol = max(max_viol, max(0.0, z_req - z_cur))
                            mujoco.mj_jacSite(model, d_fk, jacp, None, rig.tip_site_ids[fd - 1])
                            Jz = jacp[2, rig.dof_idx]
                            cols = [off + j for j in range(28) if abs(float(Jz[j])) > 1e-8]
                            if cols:
                                ineq_rows.append((cols, [float(Jz[c - off]) for c in cols], z_req - z_cur, np.inf))

                # (3) Entering fingers remain above key tops before plunge + idle fingers stay clear (> 29.5mm -> IDLE_STAB -> 0)
                for f_chk in range(1, 6):
                    if f_chk in held_set:
                        continue
                    is_ent = f_chk in entering_fs
                    if is_ent and bi == M - 1 and not (M == 1 and is_repeat):
                        continue
                    if is_ent:
                        kg_e = self._key_geom_list[next_map[f_chk] - HAND_SIM_MIN_MIDI]
                        r_z = M_HAND_PAD_RADIUS_MM[f_chk] / 1000.0
                        z_req = kg_e.z_top_m + r_z + (0.0085 if is_repeat else (0.0065 if kg_e.is_black else 0.0045))
                    else:
                        z_req = 0.0295
                    z_cur = float(tip_pts[f_chk - 1][2])
                    if z_cur < z_req + z_gate_pad:
                        max_viol = max(max_viol, max(0.0, z_req - z_cur))
                        mujoco.mj_jacSite(model, d_fk, jacp, None, rig.tip_site_ids[f_chk - 1])
                        Jz = jacp[2, rig.dof_idx]
                        cols = [off + j for j in range(28) if abs(float(Jz[j])) > 1e-8]
                        if cols:
                            ineq_rows.append((cols, [float(Jz[c - off]) for c in cols], z_req - z_cur, np.inf))

                # (4) Black-key ridge crossing clearance on dp_col, dp_shaft, and mp_col (>= 4.0mm)
                for f_chk in range(1, 6):
                    if f_chk in held_set:
                        continue
                    p_tip = tip_pts[f_chk - 1]
                    if float(p_tip[2]) > 0.032 or float(p_tip[1]) < -0.132:
                        continue
                    f_gids = list(rig.dp_geom_ids[f_chk - 1])
                    if rig.mp_geom_ids[f_chk - 1] >= 0:
                        f_gids.append(rig.mp_geom_ids[f_chk - 1])
                    for kg_b in crossed_blacks:
                        if abs(float(p_tip[0]) - kg_b.center_x_m) > 0.024:
                            continue
                        for fgid in f_gids:
                            dist, n_out, _, p2 = self.ik_solver._geom_distance_normal(kg_b.geom_ids[0], fgid, 0.015)
                            if dist < 0.009:
                                max_viol = max(max_viol, max(0.0, 0.0055 - dist))
                                mujoco.mj_jac(model, d_fk, jacp, None, p2, int(model.geom_bodyid[fgid]))
                                J_row = n_out @ jacp[:, rig.dof_idx]
                                cols = [off + j for j in range(28) if abs(float(J_row[j])) > 1e-8]
                                if cols:
                                    ineq_rows.append((cols, [float(J_row[c - off]) for c in cols], 0.0055 - dist, np.inf))

                # (5) Monotonic abduction & tip-X ordering across rays f2..f5 (FINGER_CROSS -> 0)
                for fa, fb in ((2, 3), (3, 4), (4, 5)):
                    ia, ib = 12 + (fa - 2) * 4, 12 + (fb - 2) * 4
                    d_abd = float(q_m[ib] - q_m[ia])
                    if d_abd < 0.02:
                        max_viol = max(max_viol, max(0.0, 0.0 - d_abd))
                        ineq_rows.append(([off + ib, off + ia], [1.0, -1.0], -d_abd, np.inf))
                    gap_x = sign_h * float(tip_pts[fb - 1][0] - tip_pts[fa - 1][0])
                    if gap_x < 0.014:
                        max_viol = max(max_viol, max(0.0, 0.008 - gap_x))
                        mujoco.mj_jacSite(model, d_fk, jacp, None, rig.tip_site_ids[fa - 1])
                        ja_x = jacp[0, rig.dof_idx].copy()
                        mujoco.mj_jacSite(model, d_fk, jacp, None, rig.tip_site_ids[fb - 1])
                        j_diff = sign_h * (jacp[0, rig.dof_idx] - ja_x)
                        cols = [off + j for j in range(28) if abs(float(j_diff[j])) > 1e-8]
                        if cols:
                            ineq_rows.append((cols, [float(j_diff[c - off]) for c in cols], 0.008 - gap_x, np.inf))

                # (6) Opposite-hand collision clearance during crossed flights
                if is_cross_flight and opp_qpos is not None:
                    my_g = rig.palm_geom_ids + tuple(rig.dp_geom_ids[f - 1][0] for f in range(1, 6))
                    oth_g = other_rig.palm_geom_ids + tuple(other_rig.dp_geom_ids[f - 1][0] for f in range(1, 6))
                    for g_my in my_g:
                        p_my = d_fk.geom_xpos[g_my]
                        for g_oth in oth_g:
                            p_oth = d_fk.geom_xpos[g_oth]
                            if abs(float(p_my[0] - p_oth[0])) > 0.065 or abs(float(p_my[1] - p_oth[1])) > 0.085:
                                continue
                            dist, n_out, _, p2 = self.ik_solver._geom_distance_normal(g_oth, g_my, 0.025)
                            if dist < 0.018:
                                max_viol = max(max_viol, max(0.0, 0.012 - dist))
                                mujoco.mj_jac(model, d_fk, jacp, None, p2, int(model.geom_bodyid[g_my]))
                                J_row = n_out @ jacp[:, rig.dof_idx]
                                cols = [off + j for j in range(28) if abs(float(J_row[j])) > 1e-8]
                                if cols:
                                    ineq_rows.append((cols, [float(J_row[c - off]) for c in cols], 0.012 - dist, np.inf))

            if sqp_it > 0 and max_viol < 0.0008:
                break

            q_flat = np.concatenate(knots)
            n_slacks = len(ineq_rows)
            n_vars = n_q + n_slacks
            H_q = H_jerk + H_extra
            g_tot = np.empty(n_vars, dtype=float)
            g_tot[:n_q] = (H_jerk @ q_flat + g_const) + g_extra
            if n_slacks > 0:
                g_tot[n_q:] = 800.0
            P_col = _block_diag_triu_to_csc(H_q, np.full(n_slacks, 80000.0, dtype=float), reg_eps=1e-4)

            l_var = np.empty(n_vars, dtype=float)
            u_var = np.empty(n_vars, dtype=float)
            step_lim = np.full(28, 0.35, dtype=float)
            step_lim[0:3] = 0.060
            for bi in range(M):
                off = bi * 28
                l_var[off : off + 28] = np.maximum(-step_lim, rig.q_lo - knots[bi])
                u_var[off : off + 28] = np.minimum(step_lim, rig.q_hi - knots[bi])
                if is_cross_flight:
                    z_floor = 0.132 - float(knots[bi][2])
                    if z_floor > l_var[off + 2]:
                        l_var[off + 2] = min(float(u_var[off + 2]), z_floor)
                    # Lift straight up before swinging across other hand, and arrive over target before descending!
                    if M >= 3 and bi == 0:
                        x_ref = float(prev_seg.q_hover[0])
                        l_var[off] = max(float(l_var[off]), (x_ref - 0.020) - float(knots[bi][0]))
                        u_var[off] = min(float(u_var[off]), (x_ref + 0.020) - float(knots[bi][0]))
                    elif M >= 3 and bi == M - 1:
                        x_ref = float(next_seg.q_hover[0])
                        l_var[off] = max(float(l_var[off]), (x_ref - 0.020) - float(knots[bi][0]))
                        u_var[off] = min(float(u_var[off]), (x_ref + 0.020) - float(knots[bi][0]))
                elif has_canyon_depart and M >= 2 and bi == 0:
                    dx_tr = abs(float(next_seg.q_press[0] - prev_seg.q_press[0]))
                    if dx_tr > 0.018:
                        x_p = float(prev_seg.q_press[0])
                        x_lim = min(0.010, 0.22 * dx_tr)
                        l_var[off] = max(float(l_var[off]), (x_p - x_lim) - float(knots[bi][0]))
                        u_var[off] = min(float(u_var[off]), (x_p + x_lim) - float(knots[bi][0]))
                for f_d in (2, 3, 4, 5):
                    idip = 12 + (f_d - 2) * 4 + 3
                    lo_dip = -float(knots[bi][idip])
                    if lo_dip > l_var[off + idip]:
                        l_var[off + idip] = min(float(u_var[off + idip]), lo_dip)
            l_var[n_q:], u_var[n_q:] = 0.0, 0.50

            n_rows = n_vars + n_slacks
            c_rows: list[list[int]] = [[j] for j in range(n_vars)]
            c_vals: list[list[float]] = [[1.0] for _ in range(n_vars)]
            l_all = np.empty(n_rows, dtype=float)
            u_all = np.empty(n_rows, dtype=float)
            l_all[:n_vars], u_all[:n_vars] = l_var, u_var
            for r_off, (r_cols, r_vals, r_lb, r_ub) in enumerate(ineq_rows):
                ri = n_vars + r_off
                for c_j, v_j in zip(r_cols, r_vals):
                    c_rows[c_j].append(ri)
                    c_vals[c_j].append(v_j)
                c_rows[n_q + r_off].append(ri)
                c_vals[n_q + r_off].append(1.0)
                l_all[ri], u_all[ri] = r_lb, r_ub

            x_col = _solve_osqp_direct(
                P_col, g_tot, _assemble_eye_ineq_csc(n_vars, n_rows, c_rows, c_vals),
                l_all, u_all, _OSQP_COLLOC_SETTINGS,
            )
            if x_col is None:
                break
            dq = x_col[:n_q]
            for bi in range(M):
                knots[bi] = np.clip(knots[bi] + dq[bi * 28 : (bi + 1) * 28], rig.q_lo, rig.q_hi)
            if float(np.linalg.norm(dq)) < 1e-3:
                break

        return knots

    def _build_hand_transitions(self, hand: Hand) -> list[CollocationTransition]:
        """Precompute unified C2 collocation spline transitions (branch-free, zero premature non-repeat pre-lift)."""
        segs = self.segments[hand]
        if len(segs) < 2:
            return []
        rig = self.rig_index.hands[hand]
        transitions: list[CollocationTransition] = []

        for i in range(len(segs) - 1):
            prev_seg, next_seg = segs[i], segs[i + 1]
            if self._sim_window is not None:
                if next_seg.start_sec + 0.08 < self._sim_window[0] or prev_seg.end_sec - 0.12 > self._sim_window[1]:
                    continue
            gap = next_seg.start_sec - prev_seg.end_sec
            if gap > 0.35:
                continue

            prev_dur = prev_seg.end_sec - prev_seg.start_sec
            next_dur = next_seg.end_sec - next_seg.start_sec
            prev_end_limit = transitions[-1].t_end if transitions else (prev_seg.start_sec + 0.008)

            # Case 1: Silent finger substitution (start at prev_seg.end_sec - 30ms so departing finger holds full force
            # right up to the handoff window, then plateau both pads cleanly through start_sec + 22ms!)
            if next_seg.sub_bridge_from_prev is not None and abs(gap) < 1e-5:
                t_start = max(prev_end_limit, prev_seg.end_sec - min(0.030, 0.45 * prev_dur))
                t_end = min(next_seg.end_sec - 0.008, next_seg.start_sec + min(0.044, 0.48 * next_dur))
                t_b0 = next_seg.start_sec
                t_b1 = min(t_end - 0.010, next_seg.start_sec + 0.022)
                if t_start < t_b0 < t_b1 < t_end:
                    q_approach = next_seg.sub_bridge_from_prev.copy()
                    for f_in in next_seg.sub_in_fingers:
                        sl_in = self._finger_slice(f_in)
                        if f_in >= 2:
                            # Lift MCP (-0.36) and open PIP (-0.50) so entering phalanges clear departing finger cleanly
                            # while keeping tip forward over its own target spot.
                            q_approach[sl_in.start + 1] = max(float(rig.q_lo[sl_in.start + 1]), float(q_approach[sl_in.start + 1]) - 0.36)
                            q_approach[sl_in.start + 2] = max(float(rig.q_lo[sl_in.start + 2]), float(q_approach[sl_in.start + 2]) - 0.50)
                        else:
                            q_approach[sl_in] = next_seg.q_hover[sl_in]
                    q_br = next_seg.sub_bridge_from_prev
                    kt = (t_start, t_start + 0.45 * (t_b0 - t_start), t_b0, t_b1, t_end)
                    kq = (prev_seg.q_press, q_approach, q_br, q_br, next_seg.q_press)
                    transitions.append(
                        CollocationTransition(
                            t_start=t_start, t_end=t_end, knots_t=kt, knots_q=kq,
                            knots_v=_build_c2_clamped_tangents(kt, kq), is_substitution=True,
                        )
                    )
                continue

            held_midis = {m for _, m in next_seg.held_from_prev}
            prev_midis = {m for _, m in prev_seg.notes}
            next_midis = {m for _, m in next_seg.notes}
            repeat_midis = (prev_midis & next_midis) - held_midis
            is_repeat = bool(repeat_midis) and gap < 0.030
            is_cross_flight = (
                i in self._cross_over_segs[hand]
                or (i + 1) in self._cross_over_segs[hand]
                or i in self._cross_flight_gaps[hand]
            )
            wrist_shift = float(np.linalg.norm(next_seg.q_press[0:2] - prev_seg.q_press[0:2]))

            # Case 2: Held-note continuity transition (ramp capped <= 24ms so entering notes settle < 40ms!)
            if next_seg.held_from_prev and abs(gap) < 1e-5:
                prev_fs, cur_fs = {f for f, _ in prev_seg.notes}, {f for f, _ in next_seg.notes}
                held_fs = {f for f, _ in next_seg.held_from_prev}
                departing, entering = prev_fs - cur_fs, cur_fs - held_fs
                t_pre = min(0.020, 0.28 * prev_dur) if is_repeat else 0.0
                t_start = max(prev_end_limit, prev_seg.end_sec - t_pre)
                ramp = min(0.024, 0.50 * next_dur)
                t_end = min(next_seg.end_sec - 0.004, next_seg.start_sec + max(0.012, ramp))
                if t_end <= t_start + 0.004:
                    continue
                q1 = prev_seg.q_press.copy()
                for fd in departing:
                    sl = self._finger_slice(fd)
                    q1[sl] = next_seg.q_hover[sl]
                    if fd >= 2:
                        q1[sl.start] = prev_seg.q_press[sl.start]
                        q1[sl.start + 1] = min(float(q1[sl.start + 1]), -0.32)
                if is_repeat:
                    for fr, mr in prev_seg.notes:
                        if mr in repeat_midis:
                            sl = self._finger_slice(fr)
                            q1[sl] = prev_seg.q_hover[sl]
                            if fr >= 2:
                                q1[sl.start + 1] = min(float(q1[sl.start + 1]), -0.32)
                q2 = next_seg.held_mid.copy() if next_seg.held_mid is not None else 0.5 * (prev_seg.q_press + next_seg.q_press)
                for fe in entering:
                    q2[self._finger_slice(fe)] = next_seg.q_ready[self._finger_slice(fe)]
                for fd in departing:
                    q2[self._finger_slice(fd)] = next_seg.q_hover[self._finger_slice(fd)]

                seeds = [q2] if (t_end - t_start) < 0.020 else [q1, q2]
                solved = self._solve_collocation_waypoints(
                    hand, prev_seg, next_seg, seeds, is_repeat=is_repeat, is_cross_flight=False, opp_qpos=None
                )
                n_int = len(solved)
                kt = tuple(t_start + (t_end - t_start) * (k / float(n_int + 1)) for k in range(n_int + 2))
                kq = (prev_seg.q_press, *solved, next_seg.q_press)
                transitions.append(
                    CollocationTransition(
                        t_start=t_start, t_end=t_end, knots_t=kt, knots_q=kq,
                        knots_v=_build_c2_clamped_tangents(kt, kq), is_held_transition=True,
                    )
                )
                continue

            # Case 3: Unified C2 collocation spline (branch-free: no has_black branching, no non-repeat t_pre!)
            opp_qpos = self._active_other_qpos_at(hand, 0.5 * (prev_seg.end_sec + next_seg.start_sec))
            is_under_tr = (i in self._cross_under_segs[hand]) or ((i + 1) in self._cross_under_segs[hand])
            if is_cross_flight:
                t_pre_cf = min(0.075, 0.24 * prev_dur) if (gap <= 1e-5 and wrist_shift > 0.080 and prev_dur > 0.18) else 0.0
                t_start = max(prev_end_limit, prev_seg.end_sec - t_pre_cf)
                t_end = min(next_seg.end_sec - 0.006, next_seg.start_sec + min(0.020 if gap > 1e-5 else 0.024, 0.45 * next_dur))
                q_hi0 = self._high_clear_pose(rig, prev_seg.q_hover, z_target=0.156)
                q_hi1 = self._high_clear_pose(rig, next_seg.q_hover, z_target=0.150)
                q_mid = 0.5 * (q_hi0 + q_hi1)
                q_mid[2] = min(float(rig.q_hi[2]), max(float(q_mid[2]) + 0.006, 0.160))
                seeds = [q_hi0, q_mid, q_hi1]
            elif is_repeat:
                # Rebound cleanly without releasing earlier than 15ms before nominal endSec; brief post-onset rebound
                # finishes well inside ATTACK_TRANSIENT_SEC (40ms).
                t_pre = min(0.015, 0.25 * prev_dur) if gap < 0.012 else 0.0
                t_post = min(0.45 * next_dur, 0.032 if gap < 0.012 else 0.018)
                t_start = max(prev_end_limit, prev_seg.end_sec - t_pre)
                t_end = min(next_seg.end_sec - 0.004, next_seg.start_sec + t_post)
                q_h0 = prev_seg.q_hover.copy()
                q_h0[2] = min(float(rig.q_hi[2]), max(float(q_h0[2]), float(prev_seg.q_press[2]) + 0.036, float(next_seg.q_press[2]) + 0.034))
                for f_r in range(2, 6):
                    sl = self._finger_slice(f_r)
                    q_h0[sl.start + 1] = min(float(q_h0[sl.start + 1]), -0.42)
                q_h1 = next_seg.q_hover.copy() if wrist_shift > 0.020 else next_seg.q_ready.copy()
                seeds = [q_h0] if (next_dur < 0.045 or (t_end - t_start) < 0.024) else [q_h0, q_h1]
            elif gap > 1e-5:
                t_start = max(prev_end_limit, prev_seg.end_sec)
                t_end = min(next_seg.end_sec - 0.004, next_seg.start_sec + min(0.014, 0.35 * next_dur))
                q_h0, q_h1 = prev_seg.q_hover.copy(), next_seg.q_hover.copy()
                if wrist_shift > 0.045 or gap > 0.055:
                    q_m = 0.5 * (q_h0 + q_h1)
                    q_m[2] = min(float(rig.q_hi[2]), max(float(q_h0[2]), float(q_h1[2])) + 0.005)
                    seeds = [q_h0, q_m, q_h1]
                else:
                    seeds = [q_h0, next_seg.q_ready.copy()]
            else:
                # Contiguous non-held, non-repeat move: ZERO premature pre-lift on normal moves;
                # only wide leaps (> 90mm, or > 70mm flat-wrist octaves) after holds (>= 0.25s) take a <= 30ms flight lead.
                t_pre_leap = (
                    min(0.030, 0.12 * prev_dur)
                    if (prev_dur >= 0.245 and (wrist_shift > 0.090 or (wrist_shift > 0.070 and float(next_seg.q_press[2]) < 0.052)))
                    else 0.0
                )
                t_start = max(prev_end_limit, prev_seg.end_sec - t_pre_leap)
                dz_up = max(0.0, float(next_seg.q_press[2] - prev_seg.q_press[2]))
                dy_fwd = max(0.0, float(prev_seg.q_press[1] - next_seg.q_press[1]))
                prev_fs_c3 = {f for f, _ in prev_seg.notes}
                next_fs_c3 = {f for f, _ in next_seg.notes}
                # Account for large newly-entering finger abduction shifts (e.g. F2 entering black key 87 from idle).
                max_enter_dx = 0.0
                if (not is_under_tr) and (next_fs_c3 - prev_fs_c3):
                    prev_xy_m = {f: px for f, px, _ in prev_seg.target_tip_xy}
                    for fe, me in next_seg.notes:
                        if fe not in prev_xy_m:
                            d_f = abs(key_x_mm(me) / 1000.0 - float(prev_seg.q_press[0]))
                            if d_f > 0.020:
                                max_enter_dx = max(max_enter_dx, min(0.045, d_f))
                eff_shift = math.hypot(max(wrist_shift, 0.50 * max_enter_dx), 1.8 * dz_up)
                is_handoff_in = (i + 1) in self._cross_handoff_enter_segs[hand]
                prev_has_canyon = (
                    (opp_qpos is None or abs(float(opp_qpos[0]) - float(next_seg.q_press[0])) > 0.18)
                    and any(
                        f >= 2 and (not is_black_key(dict(prev_seg.notes)[f])) and py > -0.120
                        for f, _, py in prev_seg.target_tip_xy
                    )
                )
                if is_handoff_in:
                    t_post = min(0.022, 0.45 * next_dur)
                elif (dy_fwd > 0.010 or prev_has_canyon) and wrist_shift < 0.070 and not is_under_tr:
                    # Lift departing canyon/forward-lunge fingers cleanly out of keywell before lateral sweep!
                    t_post = min(0.024, 0.45 * next_dur)
                else:
                    t_post_cap = 0.008 if is_under_tr else (0.022 if eff_shift >= 0.055 else (0.018 if eff_shift > 0.035 else 0.016))
                    t_post = min(t_post_cap, 0.45 * next_dur, max(0.014 if (dy_fwd > 0.004 and not is_under_tr) else 0.010, 0.009 + 0.11 * eff_shift))
                t_end = min(next_seg.end_sec - 0.004, next_seg.start_sec + t_post)
                if t_end <= t_start + 0.004:
                    continue
                f1_w_to_b = (
                    (not is_under_tr)
                    and any(f == 1 and is_black_key(m) for f, m in next_seg.notes)
                    and (dy_fwd > 0.006 or any(f == 1 and not is_black_key(m) for f, m in prev_seg.notes))
                )
                z_cap = max(float(prev_seg.q_hover[2]), float(next_seg.q_hover[2]), float(prev_seg.q_press[2]) + (0.028 if dy_fwd > 0.010 else 0.024))
                if f1_w_to_b:
                    z_cap = max(z_cap, 0.072)
                if wrist_shift > 0.075 and not is_under_tr:
                    z_cap = max(z_cap, 0.080)
                if is_under_tr:
                    z_cap = min(z_cap, max(float(prev_seg.q_press[2]), float(next_seg.q_press[2]), 0.050) + 0.006)
                elif opp_qpos is not None and abs(float(opp_qpos[0]) - float(next_seg.q_press[0])) < 0.130:
                    z_cap = min(z_cap, max(float(prev_seg.q_press[2]), float(next_seg.q_press[2])) + 0.012)
                q_h0 = prev_seg.q_hover.copy()
                # Lift departing fingers straight out of the keybed BEFORE shifting wrist_y forward toward black keys!
                q_h0[0:2] = prev_seg.q_press[0:2]
                q_h0[2] = min(float(rig.q_hi[2]), z_cap, max(float(q_h0[2]), float(next_seg.q_hover[2]), float(prev_seg.q_press[2]) + (0.026 if dy_fwd > 0.010 else 0.0), 0.078 if (wrist_shift > 0.075 and not is_under_tr) else 0.0, 0.068 if f1_w_to_b else 0.0))
                if f1_w_to_b:
                    q_h0[8:12] = next_seg.q_hover[8:12]
                idle_both = set(range(2, 6)) - prev_fs_c3 - next_fs_c3
                idle_next = set(range(2, 6)) - next_fs_c3
                if not is_under_tr:
                    for f_mv in range(2, 6):
                        sl_mv = self._finger_slice(f_mv)
                        q_h0[sl_mv.start + 1] = min(float(q_h0[sl_mv.start + 1]), -0.44 if f_mv in idle_next else -0.34)
                retract_back_c3 = (
                    (not is_under_tr)
                    and (opp_qpos is None or abs(float(opp_qpos[0]) - float(next_seg.q_press[0])) > 0.18)
                    and float(next_seg.q_press[1] - prev_seg.q_press[1]) > 0.012
                    and all(py < -0.120 for _, _, py in next_seg.target_tip_xy)
                )
                q_h1 = next_seg.q_hover.copy() if retract_back_c3 else next_seg.q_ready.copy()
                for f_id in (idle_both if is_under_tr else idle_next):
                    sl_id = self._finger_slice(f_id)
                    q_h1[sl_id] = next_seg.q_hover[sl_id]
                if wrist_shift > 0.075:
                    q_apex = 0.5 * (q_h0 + next_seg.q_hover)
                    q_apex[2] = min(float(rig.q_hi[2]), max(float(prev_seg.q_press[2]), float(next_seg.q_press[2])) + 0.022 if float(next_seg.q_press[2]) >= 0.052 else max(z_cap + 0.004, 0.084))
                    for f_mv in range(2, 6):
                        sl_mv = self._finger_slice(f_mv)
                        q_apex[sl_mv.start + 1] = min(float(q_apex[sl_mv.start + 1]), -0.34)
                    seeds = [q_h0, q_apex, q_h1]
                else:
                    seeds = [q_h0, q_h1]

            if t_end <= t_start + 0.004:
                continue

            solved = self._solve_collocation_waypoints(
                hand, prev_seg, next_seg, seeds, is_repeat=is_repeat,
                is_cross_flight=is_cross_flight, opp_qpos=opp_qpos if is_cross_flight else None, is_under_tr=is_under_tr,
            )
            n_int = len(solved)
            if n_int == 3:
                if gap > 0.035 and not is_cross_flight:
                    pre_settle = 0.022 if gap >= 0.055 else 0.008
                    t_arr = max(t_start + 0.62 * (next_seg.start_sec - t_start), next_seg.start_sec - pre_settle)
                    kt = (t_start, t_start + 0.16 * (t_arr - t_start), 0.5 * (t_start + t_arr), t_arr, t_end)
                elif is_cross_flight and (t_end - t_start) > 0.12:
                    t1_cf = min(t_start + 0.028, t_start + 0.16 * (t_end - t_start))
                    t3_cf = max(t1_cf + 0.020, next_seg.start_sec - 0.006)
                    kt = (t_start, t1_cf, 0.5 * (t1_cf + t3_cf), t3_cf, t_end)
                else:
                    dt_tot = t_end - t_start
                    kt = tuple(t_start + f_u * dt_tot for f_u in (0.0, 0.16, 0.46, 0.74, 1.0))
            elif n_int == 2:
                dt_tot = t_end - t_start
                f1_u = 0.42 if (float(prev_seg.q_press[1] - next_seg.q_press[1]) > 0.010 and not is_under_tr) else 0.25
                kt = (t_start, t_start + f1_u * dt_tot, t_start + 0.68 * dt_tot, t_end)
            else:
                dt_tot = t_end - t_start
                kt = (t_start, t_start + 0.50 * dt_tot, t_end)
            kq = (prev_seg.q_press, *solved, next_seg.q_press)
            transitions.append(
                CollocationTransition(
                    t_start=t_start, t_end=t_end, knots_t=kt, knots_q=kq,
                    knots_v=_build_c2_clamped_tangents(kt, kq),
                    is_cross_flight=is_cross_flight, is_gap_flight=(gap > 0.035),
                )
            )
        return transitions

    def initial_qpos(self, hand: Hand, t0: float) -> np.ndarray:
        """Return safe above-keys initial posture at `t0` (never spawning penetrating a key)."""
        segs = self.segments[hand]
        if not segs:
            return self.rest_qpos[hand].copy()
        q: np.ndarray | None = None
        for seg in segs:
            if seg.end_sec > t0 + 1e-6:
                q = seg.q_hover.copy() if seg.start_sec - t0 <= 0.45 else self.rest_qpos[hand].copy()
                break
        if q is None:
            return self.rest_qpos[hand].copy()
        other: Hand = "RH" if hand == "LH" else "LH"
        seg0 = segs[0]
        if self.segments[other]:
            for oseg in self.segments[other]:
                if oseg.start_sec < seg0.start_sec - 0.05 and oseg.end_sec > t0:
                    if abs(float(q[0]) - float(oseg.q_press[0])) < 0.140:
                        rig_h = self.rig_index.hands[hand]
                        shift = 0.13 if hand == "RH" else -0.13
                        z_tgt = 0.095 if 0 in self._cross_under_segs[hand] else 0.140
                        return self._high_clear_pose(rig_h, q, z_target=z_tgt, shift_x=shift)
        return q

    def _active_transition_at(self, hand: Hand, t: float) -> CollocationTransition | None:
        trs = self._transitions[hand]
        if not trs:
            return None
        idx = bisect_right(self._trans_starts[hand], t) - 1
        if idx >= 0 and trs[idx].t_start <= t <= trs[idx].t_end:
            return trs[idx]
        return None

    def target_at(
        self,
        hand: Hand,
        t: float,
        *,
        idx: int = -2,
        tr: CollocationTransition | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return desired `(q_des, qd_des)` at time `t` from unified C2 collocation splines & holds."""
        segs = self.segments[hand]
        q_rest = self.rest_qpos[hand]
        if not segs:
            return q_rest, _ZEROS_28

        if idx == -2:
            tr = self._active_transition_at(hand, t)
        if tr is not None:
            return tr.eval(t)

        # 1. Before first segment
        first = segs[0]
        if t < first.start_sec:
            # If the other hand is currently playing near our first segment's zone, hold parked safely aside
            # until the final approach window (PRE_ATTACK_SEC) so we never collide with the active hand early!
            other_h: Hand = "RH" if hand == "LH" else "LH"
            opp_now = self._active_other_qpos_at(hand, t)
            if opp_now is not None and abs(float(opp_now[0]) - float(first.q_press[0])) < 0.145:
                dt_rem_o = first.start_sec - t
                q_park = self.initial_qpos(hand, t)
                # On same-key handoff entry, stay parked slightly longer so departing hand clears first.
                is_handoff = 0 in self._cross_handoff_enter_segs[hand]
                lead_o = 0.022 if is_handoff else 0.048
                if dt_rem_o > lead_o:
                    return q_park, _ZEROS_28
                q_hi_app = first.q_hover.copy()
                q_hi_app[2] = max(float(q_hi_app[2]), float(q_park[2]))
                if is_handoff:
                    a, da = self._smoothstep((lead_o - dt_rem_o) / lead_o)
                    return (1.0 - a) * q_park + a * q_hi_app, (da / lead_o) * (q_hi_app - q_park)
                if dt_rem_o > 0.022:
                    a, da = self._smoothstep((0.048 - dt_rem_o) / 0.026)
                    return (1.0 - a) * q_park + a * q_hi_app, (da / 0.026) * (q_hi_app - q_park)
                a, da = self._smoothstep((0.022 - dt_rem_o) / 0.022)
                return (1.0 - a) * q_hi_app + a * first.q_ready, (da / 0.022) * (first.q_ready - q_hi_app)
            cold_t0 = self.cold_start_sec
            if cold_t0 is not None and first.start_sec - cold_t0 <= 0.45:
                t_desc = first.start_sec - self.COLD_DESCEND_SEC
                if t <= t_desc:
                    return first.q_hover, _ZEROS_28
                a, da = self._smoothstep((t - t_desc) / self.COLD_DESCEND_SEC)
                return (1.0 - a) * first.q_hover + a * first.q_ready, (da / self.COLD_DESCEND_SEC) * (first.q_ready - first.q_hover)
            dt_rem = first.start_sec - t
            if dt_rem > 0.35:
                return q_rest, _ZEROS_28
            if dt_rem > self.PRE_ATTACK_SEC:
                a, da = self._smoothstep((0.35 - dt_rem) / (0.35 - self.PRE_ATTACK_SEC))
                return (1.0 - a) * q_rest + a * first.q_hover, (da / (0.35 - self.PRE_ATTACK_SEC)) * (first.q_hover - q_rest)
            a, da = self._smoothstep((self.PRE_ATTACK_SEC - dt_rem) / self.PRE_ATTACK_SEC)
            return (1.0 - a) * first.q_hover + a * first.q_ready, (da / self.PRE_ATTACK_SEC) * (first.q_ready - first.q_hover)

        # 2. Inside active segment or post-segment gap
        if idx == -2:
            idx = bisect_right(self._seg_starts[hand], t) - 1
        if idx >= 0:
            seg = segs[idx]
            if seg.start_sec <= t < seg.end_sec:
                if idx == 0 or seg.start_sec - segs[idx - 1].end_sec > 0.35:
                    ramp = min(self.PRESS_RAMP_SEC, 0.35 * (seg.end_sec - seg.start_sec))
                    if ramp > 1e-4 and (t - seg.start_sec) < ramp:
                        q_entry = seg.q_hover if idx in self._cross_handoff_enter_segs[hand] else seg.q_ready
                        a, da = self._smoothstep((t - seg.start_sec) / ramp)
                        return (1.0 - a) * q_entry + a * seg.q_press, (da / ramp) * (seg.q_press - q_entry)
                return seg.q_press, _ZEROS_28

            # Gap after seg (or after last segment)
            if idx + 1 < len(segs):
                nxt = segs[idx + 1]
                gap = nxt.start_sec - seg.end_sec
                if gap > 0.35:
                    dt_after = t - seg.end_sec
                    dt_before = nxt.start_sec - t
                    if dt_after < self.RELEASE_LIFT_SEC:
                        a, da = self._smoothstep(dt_after / self.RELEASE_LIFT_SEC)
                        return (1.0 - a) * seg.q_press + a * seg.q_hover, (da / self.RELEASE_LIFT_SEC) * (seg.q_hover - seg.q_press)
                    if dt_before <= self.PRE_ATTACK_SEC:
                        a, da = self._smoothstep((self.PRE_ATTACK_SEC - dt_before) / self.PRE_ATTACK_SEC)
                        return (1.0 - a) * nxt.q_hover + a * nxt.q_ready, (da / self.PRE_ATTACK_SEC) * (nxt.q_ready - nxt.q_hover)
                    mid_span = max(0.05, gap - self.RELEASE_LIFT_SEC - self.PRE_ATTACK_SEC)
                    a, da = self._smoothstep((dt_after - self.RELEASE_LIFT_SEC) / mid_span)
                    q_mid_h = 0.5 * (seg.q_hover + nxt.q_hover)
                    q_mid_h[2] = min(float(self.rig_index.hands[hand].q_hi[2]), max(float(seg.q_hover[2]), float(nxt.q_hover[2])) + 0.012)
                    if a < 0.5:
                        a1, d1 = self._smoothstep(2.0 * a)
                        return (1.0 - a1) * seg.q_hover + a1 * q_mid_h, (2.0 * d1 / mid_span) * (q_mid_h - seg.q_hover)
                    a2, d2 = self._smoothstep(2.0 * (a - 0.5))
                    return (1.0 - a2) * q_mid_h + a2 * nxt.q_hover, (2.0 * d2 / mid_span) * (nxt.q_hover - q_mid_h)
                return nxt.q_hover, _ZEROS_28

            # After final segment (or prompt lateral retreat on same-key handoff)
            dt_end = t - seg.end_sec
            if idx in self._cross_retreat_segs[hand]:
                rig_h = self.rig_index.hands[hand]
                q_ret = self._high_clear_pose(rig_h, seg.q_hover, z_target=0.125, shift_x=(-0.13 if hand == "LH" else 0.13))
                ret_dur = 0.032
                if dt_end < ret_dur:
                    a, da = self._smoothstep(dt_end / ret_dur)
                    return (1.0 - a) * seg.q_press + a * q_ret, (da / ret_dur) * (q_ret - seg.q_press)
                if dt_end < ret_dur + self.REST_RETURN_SEC:
                    a, da = self._smoothstep((dt_end - ret_dur) / self.REST_RETURN_SEC)
                    return (1.0 - a) * q_ret + a * q_rest, (da / self.REST_RETURN_SEC) * (q_rest - q_ret)
                return q_rest, _ZEROS_28
            if dt_end < self.RELEASE_LIFT_SEC:
                a, da = self._smoothstep(dt_end / self.RELEASE_LIFT_SEC)
                return (1.0 - a) * seg.q_press + a * seg.q_hover, (da / self.RELEASE_LIFT_SEC) * (seg.q_hover - seg.q_press)
            if dt_end < self.RELEASE_LIFT_SEC + self.REST_RETURN_SEC:
                a, da = self._smoothstep((dt_end - self.RELEASE_LIFT_SEC) / self.REST_RETURN_SEC)
                return (1.0 - a) * seg.q_hover + a * q_rest, (da / self.REST_RETURN_SEC) * (q_rest - seg.q_hover)
        return q_rest, _ZEROS_28

    def _apply_cbf_anti_scrape(
        self, data: mujoco.MjData, hand: Hand, t: float, q_des: np.ndarray, qd_des: np.ndarray,
        idx: int = -2, tr: CollocationTransition | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """2ms 3D mj_geomDistance low-rank projected CBF safety filter blocking non-target key scrapes."""
        segs = self.segments[hand]
        if not segs:
            return q_des, qd_des
        rig = self.rig_index.hands[hand]
        tip_sids = rig.tip_site_ids
        site_xpos = data.site_xpos
        # Fast-path exit when all 5 fingertips are well above the black-key + CBF trigger envelope (> 33mm).
        if (
            site_xpos[tip_sids[0], 2] > 0.033
            and site_xpos[tip_sids[1], 2] > 0.033
            and site_xpos[tip_sids[2], 2] > 0.033
            and site_xpos[tip_sids[3], 2] > 0.033
            and site_xpos[tip_sids[4], 2] > 0.033
        ):
            return q_des, qd_des
        model = self.ik_solver.model

        # Collect strictly allowed midis: active notes + 45ms release grace + <= 3ms imminent onset (never 35ms early!).
        if idx == -2:
            tr = self._active_transition_at(hand, t)
            idx = bisect_right(self._seg_starts[hand], t) - 1

        seg_steady = (
            idx >= 0
            and tr is None
            and segs[idx].start_sec + 0.045 <= t < segs[idx].end_sec - 0.005
            and (idx == 0 or (t - segs[idx - 1].end_sec) >= 0.045)
            and (idx + 1 >= len(segs) or (segs[idx + 1].start_sec - t) > 0.005)
        )
        key_geoms = self._key_geom_list
        cached_cbf = self._cbf_seg_cache.get(hand) if seg_steady else None
        if cached_cbf is not None and cached_cbf[0] == idx:
            allowed_midis, target_info_by_f = cached_cbf[1], cached_cbf[2]
        else:
            allowed_midis = set()
            t_info_list: list[tuple[int, KeyGeometry, float, float, bool, float, float, bool] | None] = [None, None, None, None, None]
            if idx >= 0:
                seg = segs[idx]
                if seg.start_sec <= t < seg.end_sec:
                    is_sub_tr = tr is not None and tr.is_substitution
                    is_held_tr = tr is not None and tr.is_held_transition
                    for (f_s, m_s), (_, px_s, py_s) in zip(seg.notes, seg.target_tip_xy):
                        allowed_midis.add(m_s)
                        tkg_s = key_geoms[m_s - HAND_SIM_MIN_MIDI]
                        is_blk_s = tkg_s.is_black
                        is_uw_s = (not is_blk_s) and py_s > -0.118 and f_s >= 2
                        tol_x_s = (0.0095 if f_s == 1 else 0.0056) if is_blk_s else (0.0065 if is_uw_s else (0.0135 if f_s == 1 else 0.0105))
                        trav_s = (0.0140 if f_s == 1 else 0.0100) if is_blk_s else (0.0070 if is_uw_s else 0.0160)
                        cand_s = (tr is None) or is_sub_tr or (is_held_tr and (f_s, m_s) in seg.held_from_prev)
                        t_info_list[f_s - 1] = (m_s, tkg_s, px_s, py_s, is_uw_s, tol_x_s, trav_s, cand_s)
                elif t - seg.end_sec < 0.045:
                    for _, m_s in seg.notes:
                        allowed_midis.add(m_s)
                if idx > 0 and (t - segs[idx - 1].end_sec) < 0.045:
                    for _, m_s in segs[idx - 1].notes:
                        allowed_midis.add(m_s)
            if idx + 1 < len(segs) and (segs[idx + 1].start_sec - t) <= 0.003:
                for (f_n, m_n), (_, px_n, py_n) in zip(segs[idx + 1].notes, segs[idx + 1].target_tip_xy):
                    allowed_midis.add(m_n)
                    if t_info_list[f_n - 1] is None:
                        tkg_n = key_geoms[m_n - HAND_SIM_MIN_MIDI]
                        is_blk_n = tkg_n.is_black
                        is_uw_n = (not is_blk_n) and py_n > -0.118 and f_n >= 2
                        tol_x_n = (0.0095 if f_n == 1 else 0.0056) if is_blk_n else (0.0065 if is_uw_n else (0.0135 if f_n == 1 else 0.0105))
                        trav_n = (0.0140 if f_n == 1 else 0.0100) if is_blk_n else (0.0070 if is_uw_n else 0.0160)
                        t_info_list[f_n - 1] = (m_n, tkg_n, px_n, py_n, is_uw_n, tol_x_n, trav_n, False)
            target_info_by_f = tuple(t_info_list)
            if seg_steady:
                self._cbf_seg_cache[hand] = (idx, allowed_midis, target_info_by_f)

        # Scan all 5 fingers using exact 3D mj_geomDistance on dp_col, dp_shaft, mp_col.
        # Determine on_target_press GEOMETRICALLY from actual fingertip position vs target key/corridor, not just tr is None!
        active_rows: list[tuple[int, np.ndarray, np.ndarray, float, float]] = []
        key_xs_list = self._key_xs_list
        ft = self._fromto_cbf
        r_z_by_f = self._r_z_by_f
        r_lat_by_f = self._r_lat_by_f
        gids_by_f = self._cbf_gids_by_hand[hand]

        opp_hand: Hand = "RH" if hand == "LH" else "LH"
        qpos_arr = data.qpos
        opp_x = float(qpos_arr[self._wx_qidx[opp_hand]])
        opp_z = float(qpos_arr[self._wz_qidx[opp_hand]])
        my_x = float(qpos_arr[self._wx_qidx[hand]])
        my_z = float(qpos_arr[self._wz_qidx[hand]])
        opp_dx_abs = abs(opp_x - my_x)
        opp_overhead = opp_dx_abs < 0.22 and opp_z > my_z + 0.005
        under_set = self._cross_under_segs[hand]
        idx_is_under = idx in under_set
        is_under_cbf = opp_overhead or idx_is_under or ((idx + 1) in under_set)
        idle_d_trig = 0.0075 if is_under_cbf else 0.0095
        idle_margin = 0.0050 if is_under_cbf else 0.0065
        is_sub_now = tr is not None and tr.is_substitution

        k_qpos_cbf = self._k_qpos_list
        k_lev_cbf = self._k_lev_list
        key_cbf_tuples = self._key_cbf_tuples
        any_on_target_press = False

        for fi in range(5):
            f = fi + 1
            sid_f = tip_sids[fi]
            tx = float(site_xpos[sid_f, 0])
            ty = float(site_xpos[sid_f, 1])
            tz = float(site_xpos[sid_f, 2])
            r_z = r_z_by_f[fi]
            info = target_info_by_f[fi]
            if info is None:
                is_idle_f, tgt_midi_f, tgt_kg, tgt_is_black = True, None, None, False
                on_target_press = is_traversing_f = retracting_from_blacks = False
                ref_x_tr, d_trig = tx, idle_d_trig
            else:
                tgt_midi_f, tgt_kg, px_f, py_f, is_upper_w, tol_x, trav_thresh, cand_press = info
                is_idle_f = False
                tgt_is_black = tgt_kg.is_black
                retracting_from_blacks = (not tgt_is_black) and py_f < -0.120 and ty > -0.115
                ref_x_tr = px_f if is_upper_w else tgt_kg.center_x_m
                if cand_press:
                    if is_sub_now:
                        on_target_press = True
                    elif retracting_from_blacks:
                        on_target_press = False
                    elif abs(tx - ref_x_tr) <= tol_x and ((not tgt_is_black) or ty >= tgt_kg.y_min_m - 0.008):
                        on_target_press = True
                    else:
                        k_i = tgt_midi_f - HAND_SIM_MIN_MIDI
                        kd_val = float(qpos_arr[k_qpos_cbf[k_i]]) * k_lev_cbf[k_i]
                        on_target_press = kd_val >= 3.0 and ((not tgt_is_black) or abs(tx - ref_x_tr) <= 0.0082)
                else:
                    on_target_press = False
                if on_target_press:
                    any_on_target_press = True
                is_traversing_f = (
                    (not on_target_press)
                    and (not idx_is_under)
                    and (retracting_from_blacks or abs(tx - ref_x_tr) > trav_thresh)
                )
                d_trig = 0.0080 if retracting_from_blacks else (0.0060 if is_traversing_f else 0.0020)
            if tz > 0.014 + r_z + d_trig:
                continue
            r_lat = r_lat_by_f[fi]
            k_lo = bisect_left(key_xs_list, tx - 0.022)
            k_hi = bisect_left(key_xs_list, tx + 0.022)

            f_gids_pad, f_gids_dp, f_gids_dp_mp = gids_by_f[fi]
            f_gids_all = f_gids_dp_mp if tz < 0.025 else f_gids_dp
            pad_gid_f = f_gids_pad[0]

            wall_z_thr = 0.0135 if (idx >= 0 and (t - segs[idx].start_sec) >= 0.065) else 0.0090
            best_dist = d_trig
            best_hit: tuple[int, np.ndarray, np.ndarray, float, float] | None = None
            for ki in range(k_lo, k_hi):
                km, k_is_b, k_cx, k_xmin, k_xmax, k_ymin, k_ymax, kg_all, kg_front, kg_rear = key_cbf_tuples[ki]
                is_self_black_wall = (
                    km == tgt_midi_f and k_is_b and f >= 2 and (not on_target_press)
                    and tz < wall_z_thr and (abs(tx - k_cx) > 0.0056 or tz < 0.0060)
                )
                if km in allowed_midis and not is_self_black_wall:
                    continue
                if (not is_idle_f) and tgt_is_black and (not k_is_b) and tgt_midi_f is not None:
                    if on_target_press or (abs(km - tgt_midi_f) == 1 and tz >= 0.000):
                        continue
                x_pad_k = 0.005 if k_is_b else 0.003
                if (
                    ty < k_ymin - r_z - 0.004 or ty > k_ymax + r_z + 0.004
                    or tx < k_xmin - r_lat - x_pad_k or tx > k_xmax + r_lat + x_pad_k
                ):
                    continue

                if is_self_black_wall:
                    local_d_trig = 0.0045
                elif is_idle_f:
                    local_d_trig = idle_d_trig
                elif is_traversing_f:
                    local_d_trig = (0.0080 if retracting_from_blacks else 0.0060) if k_is_b else 0.0045
                else:
                    local_d_trig = 0.0020 if k_is_b else 0.0010
                # Exact Z prefilter: white key top is 0mm -> skip mj_geomDistance when cleanly above.
                if (not k_is_b) and tz > r_z + local_d_trig + 0.003:
                    continue
                check_gids = f_gids_all if (is_self_black_wall or is_idle_f or is_traversing_f or k_is_b) else f_gids_pad
                kg_gids = kg_front if ((not k_is_b) and ty < -0.130) else (kg_rear if ((not k_is_b) and ty > -0.104) else kg_all)
                for kgid in kg_gids:
                    for fgid in check_gids:
                        if k_is_b and f >= 2 and ty < -0.137 and fgid == pad_gid_f:
                            continue
                        dist = float(mujoco.mj_geomDistance(model, data, kgid, fgid, local_d_trig + 0.0015, ft))
                        if dist < local_d_trig and (is_self_black_wall or dist < best_dist):
                            vx, vy, vz = float(ft[3] - ft[0]), float(ft[4] - ft[1]), float(ft[5] - ft[2])
                            nv = math.sqrt(vx * vx + vy * vy + vz * vz)
                            if nv > 1e-7:
                                inv = (1.0 / nv) if dist >= 0.0 else (-1.0 / nv)
                                n_out = np.array([vx * inv, vy * inv, vz * inv], dtype=float)
                            else:
                                n_out = np.array([0.0, 0.0, 1.0], dtype=float)
                            if is_self_black_wall:
                                n_out = np.array([0.25 if k_cx > tx else -0.25, 0.0, 0.968], dtype=float)
                                margin_m = 0.0042 if f == 1 else 0.0140
                                best_dist = -1e9
                            elif is_traversing_f:
                                # Traversing/gliding active finger: lift upward (+Z) and NEVER push opposite to target X or +Y!
                                if tgt_kg is not None and float(n_out[0]) * (ref_x_tr - tx) < 0.0:
                                    n_out[0] = 0.0
                                if retracting_from_blacks:
                                    n_out[1] = min(float(n_out[1]), -0.50)
                                if float(n_out[2]) < 0.55:
                                    n_out[2] = max(float(n_out[2]), 0.85)
                                nh_tr = float(np.linalg.norm(n_out))
                                if nh_tr > 1e-6:
                                    n_out /= nh_tr
                                margin_m = ((0.0065 if retracting_from_blacks else 0.0040) if k_is_b else 0.0030)
                            elif on_target_press:
                                # On-target pressing finger: NEVER horizontally steer a black-key finger off its 10.6mm crown!
                                if not tgt_is_black:
                                    if not k_is_b and tgt_kg is not None:
                                        n_out = np.array([1.0 if tgt_kg.center_x_m >= tx else -1.0, 0.0, 0.0], dtype=float)
                                    elif k_is_b and tgt_midi_f is not None and abs(km - tgt_midi_f) == 1 and abs(float(n_out[0])) > 0.35:
                                        n_out[2] = 0.0
                                        nh = float(np.linalg.norm(n_out))
                                        if nh > 1e-6:
                                            n_out /= nh
                                margin_m = 0.0005 if k_is_b else 0.0004
                            elif not is_idle_f:
                                # Descending onto own target key (within 8.5/15mm): gentle neighbor protection, never push -Z!
                                if not tgt_is_black and not k_is_b and tgt_kg is not None:
                                    n_out = np.array([1.0 if tgt_kg.center_x_m >= tx else -1.0, 0.0, 0.0], dtype=float)
                                elif float(n_out[2]) < 0.0:
                                    n_out[2] = 0.70
                                    nh_d = float(np.linalg.norm(n_out))
                                    if nh_d > 1e-6:
                                        n_out /= nh_d
                                margin_m = 0.0005 if k_is_b else 0.0004
                            else:
                                # Idle/departing finger: escape upward (+Z) in open space so fingers never hammer into keybed!
                                if (not is_under_cbf) and opp_dx_abs >= 0.22 and float(n_out[2]) < 0.70:
                                    n_out[2] = 0.90
                                    nh_i = float(np.linalg.norm(n_out))
                                    if nh_i > 1e-6:
                                        n_out /= nh_i
                                margin_m = idle_margin
                            if not is_self_black_wall:
                                best_dist = dist
                            best_hit = (int(model.geom_bodyid[fgid]), ft[3:6].copy(), n_out, dist, margin_m)
            if best_hit is not None:
                active_rows.append(best_hit)
                if len(active_rows) >= 5:
                    break

        if not active_rows:
            return q_des, qd_des

        w_inv = _CBF_W_INV_28
        if (not any_on_target_press) and (not is_under_cbf):
            w_inv = _CBF_W_INV_28.copy()
            w_inv[2] = 0.0015 if opp_dx_abs < 0.22 else 0.004

        k = len(active_rows)
        J_A = np.empty((k, 28), dtype=float)
        d_A = np.empty(k, dtype=float)
        d_margin = np.empty(k, dtype=float)
        jacp = self._jacp_cbf
        for r_i, (bid, p2, n_out, d_val, dm_val) in enumerate(active_rows):
            mujoco.mj_jac(model, data, jacp, None, p2, bid)
            J_A[r_i] = n_out @ jacp[:, rig.dof_slice]
            d_A[r_i] = d_val
            d_margin[r_i] = dm_val

        JW = J_A * w_inv[None, :]
        G = JW @ J_A.T + 1e-4 * np.eye(k)
        q_cur = data.qpos[rig.qpos_slice]

        alpha_cbf = 85.0
        v_viol = np.maximum(0.0, -alpha_cbf * (d_A - 0.5 * d_margin) - (J_A @ qd_des))
        d_cmd = d_A + 0.25 * (J_A @ (q_des - q_cur))
        pos_viol = np.maximum(0.0, d_margin - d_cmd)
        q_out, qd_out = q_des, qd_des
        if float(np.max(v_viol)) > 1e-5:
            qd_out = qd_des + JW.T @ np.linalg.solve(G, v_viol)
        if float(np.max(pos_viol)) > 1e-5:
            open_space = (not is_under_cbf) and opp_dx_abs >= 0.22
            has_wall = open_space and any(dm_val >= 0.0120 for _, _, _, _, dm_val in active_rows)
            has_retract = open_space and any(dm_val >= 0.0062 for _, _, _, _, dm_val in active_rows)
            step_lim = 0.70 if has_wall else (0.35 if (has_retract or not any_on_target_press) else 0.14)
            dq_lift = np.clip(JW.T @ np.linalg.solve(G, pos_viol), -step_lim, step_lim)
            q_out = np.clip(q_des + dq_lift, rig.q_lo, rig.q_hi)
        return q_out, qd_out

    def apply_controls(self, data: mujoco.MjData, t: float) -> None:
        """Apply impedance/PD + critically-braked leap tracking + 2ms 3D CBF + key-spring feedforward."""
        model = self.ik_solver.model
        for hand in ("LH", "RH"):
            rig = self.rig_index.hands[hand]
            segs = self.segments[hand]
            tr = self._active_transition_at(hand, t) if segs else None
            idx = (bisect_right(self._seg_starts[hand], t) - 1) if segs else -1
            q_des, qd_des = self.target_at(hand, t, idx=idx, tr=tr)

            # 1. Clean critically-braked lateral velocity servo for large leaps (> 65mm) & post-flight glide-in
            if (
                tr is not None
                and not tr.is_held_transition
                and not tr.is_substitution
                and (not tr.is_gap_flight or tr.is_cross_flight)
                and len(tr.knots_t) >= 4
                and (t >= tr.knots_t[1] or (not tr.is_cross_flight and t >= tr.t_start + 0.004 and float(np.linalg.norm(tr.knots_q[-1][0:2] - tr.knots_q[0][0:2])) > 0.14))
            ):
                q_tgt_xy = tr.knots_q[-1][0:2]
                tr_leap = float(np.linalg.norm(q_tgt_xy - tr.knots_q[0][0:2]))
                if tr_leap > 0.065:
                    q_cur = data.qpos[rig.qpos_slice]
                    e_xy = q_tgt_xy - q_cur[0:2]
                    xy_err = float(math.hypot(float(e_xy[0]), float(e_xy[1])))
                    if xy_err > 0.010:
                        q_des, qd_des = q_des.copy(), qd_des.copy()
                        u_xy = e_xy / xy_err
                        qd_cur = data.qvel[rig.dof_slice]
                        v_toward = float(qd_cur[0] * u_xy[0] + qd_cur[1] * u_xy[1])
                        a_brk = 105.0 if tr.is_cross_flight else (158.0 if tr_leap > 0.14 else 132.0)
                        v_prof = min(6.2 if tr.is_cross_flight else (8.6 if tr_leap > 0.14 else (7.0 if xy_err > 0.12 else 6.2)), math.sqrt(2.0 * a_brk * max(0.0, xy_err - 0.004)))
                        v_cmd = max(0.0, v_prof - 0.35) if v_toward > v_prof + 0.05 else v_prof
                        lead_xy = min(0.030, 0.44 * xy_err) if (xy_err > 0.045 and not tr.is_cross_flight) else min(0.022, 0.35 * xy_err)
                        q_des[0:2] = q_cur[0:2] + (u_xy * lead_xy if (xy_err > 0.014 and v_toward < v_prof - 0.05) else 0.0)
                        qd_des[0:2] = u_xy * v_cmd
                        # Never let a cross-flight plunge diagonally into a black-key side bevel or the other hand's dorsum!
                        if tr.is_cross_flight and xy_err > 0.016:
                            z_safe_cf = float(tr.knots_q[-2][2])
                            if float(q_des[2]) < z_safe_cf:
                                q_des[2] = z_safe_cf
                                qd_des[2] = max(0.0, float(qd_des[2]))
                    elif tr.is_cross_flight:
                        # Already aligned over target XY: hold over q_tgt_xy instead of letting spline knot pull backward!
                        q_des, qd_des = q_des.copy(), qd_des.copy()
                        q_des[0:2] = q_tgt_xy
                        qd_des[0:2] = 0.0

            if (
                idx > 0
                and segs[idx].start_sec <= t < segs[idx].end_sec
                and (t - segs[idx].start_sec) < 0.130
                and not segs[idx].held_from_prev
                and segs[idx].sub_bridge_from_prev is None
                and (tr is None or not tr.is_cross_flight)
            ):
                seg = segs[idx]
                q_cur = data.qpos[rig.qpos_slice]
                qd_cur = data.qvel[rig.dof_slice]
                e_xy = seg.q_press[0:2] - q_cur[0:2]
                xy_err = float(math.hypot(float(e_xy[0]), float(e_xy[1])))
                u_xy = e_xy / max(xy_err, 1e-6)
                v_toward = float(qd_cur[0] * u_xy[0] + qd_cur[1] * u_xy[1])
                v_xy = float(math.hypot(float(qd_cur[0]), float(qd_cur[1])))
                leap_dist = self._seg_leap_dist[hand][idx]
                prev_dur_i = float(segs[idx - 1].end_sec - segs[idx - 1].start_sec)
                is_under_cur = idx in self._cross_under_segs[hand]
                is_flat_octave = float(seg.q_press[2]) < 0.052 and leap_dist > 0.07
                is_mid_wide_leap = 0.14 < leap_dist < 0.22 and prev_dur_i >= 0.245
                xy_gate = 0.018 if (is_under_cur or is_mid_wide_leap) else (0.012 if is_flat_octave else (0.014 if leap_dist > 0.08 else 0.012))
                will_overshoot = (
                    (not is_under_cur) and (not is_mid_wide_leap) and leap_dist > 0.115 and xy_err <= 0.015 and v_toward > 2.45
                )
                opp_h_c: Hand = "RH" if hand == "LH" else "LH"
                retract_y = (
                    float(e_xy[1]) > 0.008 and (not is_under_cur)
                    and abs(float(data.qpos[self._wx_qidx[opp_h_c]]) - float(q_cur[0])) > 0.18
                    and all(py < -0.120 for _, _, py in seg.target_tip_xy)
                )
                z_hov_eff = min(float(seg.q_hover[2]), float(seg.q_press[2]) + 0.022)
                if is_flat_octave and not is_under_cur:
                    z_hov_eff = max(z_hov_eff, 0.082)
                elif leap_dist > 0.08 and not is_under_cur:
                    z_hov_eff = max(z_hov_eff, 0.078)
                if leap_dist > 0.020 and (xy_err > xy_gate or will_overshoot or retract_y) and float(q_des[2]) < z_hov_eff - 0.002:
                    q_des, qd_des = q_des.copy(), qd_des.copy()
                    if will_overshoot:
                        q_des[0:2] = q_cur[0:2]
                        qd_des[0:2] = 0.0
                    elif xy_err > xy_gate or retract_y:
                        a_brk = 162.0 if is_mid_wide_leap else (152.0 if is_under_cur else (142.0 if leap_dist > 0.14 else 132.0))
                        v_prof = min(8.6 if is_mid_wide_leap else (8.0 if leap_dist > 0.14 else (7.2 if is_under_cur else (6.8 if leap_dist > 0.10 else 6.2))), math.sqrt(2.0 * a_brk * max(0.0, xy_err - 0.004)))
                        v_cmd = max(0.0, v_prof - 0.35) if v_toward > v_prof + 0.05 else v_prof
                        lead_xy = min(0.030, 0.44 * xy_err) if xy_err > 0.045 else min(0.022, 0.35 * xy_err)
                        q_des[0:2] = q_cur[0:2] + (u_xy * lead_xy if (xy_err > 0.014 and v_toward < v_prof - 0.05) else 0.0)
                        qd_des[0:2] = u_xy * v_cmd
                    else:
                        q_des[0:2] = seg.q_press[0:2]
                        qd_des[0:2] = 0.0
                    # Glide smoothly down ONLY to q_ready (+8mm above keys!) while braking/aligning so pads never clip
                    # intermediate neighbor keys, then plunge rapidly once aligned and braked over the target key!
                    glide_r = 0.024 if is_flat_octave else (0.076 if is_mid_wide_leap else (0.044 if leap_dist > 0.12 else (0.036 if leap_dist > 0.08 else 0.028)))
                    q_pre_hover = seg.q_hover.copy()
                    # Only pre-align wrist orientation during flight when target pose is not strongly tilted/rolled
                    # (tilted octaves with |forearm_roll| >= 0.12 or cmc5 >= 0.30 stay level in q_hover until glide-in!).
                    if is_under_cur or (abs(float(seg.q_press[3])) < 0.12 and float(seg.q_press[7]) < 0.30):
                        q_pre_hover[3:8] = seg.q_press[3:8]
                    q_pre_hover[8:12] = seg.q_ready[8:12]
                    for f_a in range(2, 6):
                        q_pre_hover[12 + (f_a - 2) * 4] = seg.q_press[12 + (f_a - 2) * 4]
                    if xy_err < glide_r and not retract_y and not will_overshoot:
                        fg = max(0.0, min(1.0, (xy_err - xy_gate) / max(0.006, glide_r - xy_gate)))
                        z_tgt_low = (float(seg.q_press[2]) - 0.004) if (is_mid_wide_leap and xy_err < 0.045) else (float(seg.q_contact[2]) if is_under_cur else (float(seg.q_ready[2]) + 0.002))
                        z_gl = (1.0 - fg) * z_tgt_low + fg * z_hov_eff
                        q_des[2] = z_gl
                        q_des[3:28] = (1.0 - fg) * seg.q_ready[3:28] + fg * q_pre_hover[3:28]
                        qd_des[2] = max(-3.10, -math.sqrt(2.0 * 185.0 * max(0.0, float(q_cur[2]) - z_gl)))
                    else:
                        q_des[2] = max(z_hov_eff, 0.074) if retract_y else z_hov_eff
                        q_des[3:28] = q_pre_hover[3:28]
                        qd_des[2] = 0.0
                    e_jnt = q_des[3:28] - q_cur[3:28]
                    qd_des[3:28] = np.where(np.abs(e_jnt) > 0.025, np.clip(e_jnt * 20.0, -16.0, 16.0), 0.0)
                elif xy_err <= xy_gate + 0.004 and (not will_overshoot) and (not retract_y) and tr is None and (t - seg.start_sec) < 0.120:
                    err_z = float(q_cur[2] - seg.q_press[2])
                    e_jnt = seg.q_press[3:28] - q_cur[3:28]
                    if err_z > 0.0015 or float(np.max(np.abs(e_jnt))) > 0.035:
                        q_des, qd_des = q_des.copy(), qd_des.copy()
                        if err_z > 0.0015:
                            qd_des[2] = min(float(qd_des[2]), max(-3.10, -math.sqrt(2.0 * 190.0 * err_z)))
                        qd_des[3:28] = np.where(np.abs(e_jnt) > 0.025, np.clip(e_jnt * 26.0, -20.0, 20.0), qd_des[3:28])

            # 2. Closed-loop 2ms 3D projected CBF anti-scrape filter (every 2ms substep, zero steady-hold skipping!)
            q_des, qd_des = self._apply_cbf_anti_scrape(data, hand, t, q_des, qd_des, idx=idx, tr=tr)

            # 3. L3 Jacobian-transpose key-spring feedforward torque (steady f_scale=1.25 + final plunge of tr!)
            tau_ff: np.ndarray | None = None
            if idx >= 0:
                seg = segs[idx]
                if seg.start_sec <= t < seg.end_sec:
                    if tr is None:
                        ff_notes, f_scale = seg.notes, 1.25
                    elif tr.is_held_transition:
                        # Pin ONLY held notes during the held-transition spline so entering fingers don't slam early and bounce the palm!
                        ff_notes, f_scale = seg.held_from_prev, 1.45
                    elif tr.is_substitution:
                        ff_notes, f_scale = seg.notes, 1.25
                    else:
                        # Final plunge phase only (last 35% of transition): never inject downward tau_ff during
                        # repeat rebound lift or mid-flight traversal!
                        if t >= tr.t_start + 0.65 * (tr.t_end - tr.t_start):
                            ff_notes, f_scale = seg.notes, 1.15
                        else:
                            ff_notes, f_scale = (), 0.0
                    if ff_notes:
                        q_cur_h = data.qpos[rig.qpos_slice]
                        t_prev_ff, notes_prev_ff, q_prev_ff, tau_prev = self._ff_cache[hand]
                        if (
                            tau_prev is not None
                            and q_prev_ff is not None
                            and notes_prev_ff == ff_notes
                            and 0.0 <= (t - t_prev_ff) < 0.014
                        ):
                            dq_ff = q_cur_h - q_prev_ff
                            cache_valid = dq_ff.max() <= 0.015 and dq_ff.min() >= -0.015
                        else:
                            cache_valid = False
                        if cache_valid:
                            tau_ff = tau_prev
                        else:
                            tau_ff = compute_key_press_feedforward(
                                model, data, rig, self.rig_index, ff_notes,
                                force_scale=f_scale, jacp_buf=self._jacp_cbf,
                            )
                            self._ff_cache[hand] = (t, ff_notes, q_cur_h.copy(), tau_ff)
                    else:
                        self._ff_cache[hand] = (-1e9, (), None, None)

            apply_hand_impedance_control(data, rig, q_des, qd_des, tau_ff=tau_ff)
