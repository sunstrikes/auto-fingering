"""Precompute the exact 28-DoF MuJoCo M-Hand 3D Biomechanical Physics Atlas.

Runs under `.venv-physics/bin/python` (which has `mujoco` + `osqp`) and saves a
compact `.npz` lookup table (~300 KB) consumed by `physics_prior.py` in pure
PyTorch/NumPy with zero runtime MuJoCo dependency.

Extracted tensors (all in unified Right-Hand frame, D4-symmetric):
  - `single_q`:          (5, 2, 28) exact 28-DoF IK posture for (f, is_black)
  - `single_wrist_rel`:  (5, 2, 4)  [wrist_x_rel_m, wrist_y_m, wrist_z_m, wrist_yaw_rad]
  - `single_effort`:     (5, 2, 3)  [tip_err_mm, joint_effort, wrist_rot_strain]
  - `pair_static`:       (5, 5, 2, 2, 37, 6) exact 3D simultaneous/held posture metrics
                         for ds = midi_b - midi_a in [-18..+18]:
                         [tip_err_mm, joint_effort, wrist_rot_strain, min_clearance_mm,
                          wrist_rel_x_m, wrist_y_m]
  - `pair_trans`:        (5, 5, 2, 2, 37, 6) exact 3D consecutive transition metrics
                         (warm-started & wrist-continuity-coupled from q_prev -> q_curr)
                         for ds = midi_curr - midi_prev in [-18..+18]:
                         [dq_work, wrist_dx_m, wrist_dy_m, wrist_drot,
                          curr_effort, continuity_tip_err_mm]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DS_MIN = -18
DS_MAX = 18
N_DS = DS_MAX - DS_MIN + 1  # 37
ULNAR_GRID = (0.0, 0.5, 1.0)

# Joint weights emphasizing wrist rotation (3..5), CMC arch (6..7), thumb CMC1 (8..11),
# and finger abduction/flexion (12..27), excluding free keyboard translation q[0].
_JOINT_W = np.array(
    [
        0.0, 4.0, 2.0,          # wrist tx (free), ty (depth effort), tz (height)
        3.5, 3.5, 3.5,          # wrist roll, pitch, yaw
        1.5, 1.5,               # cmc4, cmc5 palm arch
        1.2, 1.2, 0.8, 0.6,     # thumb cmc/mcp/ip
        1.6, 0.8, 0.6, 0.4,     # index abd/mcp/pip/dip
        1.6, 0.8, 0.6, 0.4,     # middle
        2.0, 0.9, 0.7, 0.5,     # ring (ulnar tendon coupling)
        2.0, 0.9, 0.7, 0.5,     # pinky
    ],
    dtype=np.float64,
)

# Canonical RH reference MIDI key pairs matching (blk_a, blk_b, ds)
# Search around C4..G5 (60..79) to find an exact (midi_a, midi_b) with
# is_black(midi_a)==blk_a, is_black(midi_b)==blk_b, and midi_b - midi_a == ds.
_BLACK_PC = {1, 3, 6, 8, 10}


def _is_black(m: int) -> int:
    return 1 if (m % 12) in _BLACK_PC else 0


def _find_canonical_pair(blk_a: int, blk_b: int, ds: int) -> tuple[int, int] | None:
    # Prefer anchors near D4=62 / E4=64 so the hand sits cleanly in middle register
    for base in (62, 64, 60, 65, 67, 69, 61, 63, 66, 68, 70, 59, 71, 72, 57, 74):
        if _is_black(base) != blk_a:
            continue
        other = base + ds
        if 36 <= other <= 96 and _is_black(other) == blk_b:
            return base, other
    return None


# Worker globals (initialized once per worker process)
_WORKER_MODEL = None
_WORKER_RIG = None
_WORKER_IK = None


def _init_worker() -> None:
    global _WORKER_MODEL, _WORKER_RIG, _WORKER_IK
    import mujoco
    from services.hand_physics.app.controller import HandIKSolver, PianoRigIndex

    xml_path = ROOT / "services" / "hand_physics" / "assets" / "piano_hands_m.xml"
    _WORKER_MODEL = mujoco.MjModel.from_xml_path(str(xml_path))
    _WORKER_RIG = PianoRigIndex.from_model(_WORKER_MODEL)
    _WORKER_IK = HandIKSolver(_WORKER_MODEL, _WORKER_RIG)


def _eval_pose_metrics(
    notes: list[tuple[int, int]],
    contact_tgts: dict[int, np.ndarray],
    q: np.ndarray,
    ulnar_flex: tuple[float, float] | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Return (tip_err_mm, joint_effort, wrist_rot_strain, min_clear_mm, wrist_x_m, wrist_y_m)."""
    import mujoco
    from services.hand_physics.app.controller import compute_ulnar_tendon_energy

    rig = _WORKER_RIG.hands["RH"]
    _WORKER_IK.d_ik.qpos[rig.qpos_idx] = q
    mujoco.mj_kinematics(_WORKER_MODEL, _WORKER_IK.d_ik)

    tip_err_mm = max(
        float(np.linalg.norm(_WORKER_IK.d_ik.site_xpos[rig.tip_site_ids[f - 1]] - contact_tgts[f]))
        for f, _ in notes
    ) * 1000.0
    dq = q - rig.ref_qpos
    active_fs = {f for f, _ in notes}
    tendon_e = compute_ulnar_tendon_energy(q, ulnar_flex, active_fingers=active_fs)
    joint_effort = float(np.sqrt(np.sum(_JOINT_W * (dq ** 2)) + 4.0 * tendon_e))
    wrist_rot = float(np.linalg.norm(dq[3:6]))

    tips = [_WORKER_IK.d_ik.site_xpos[rig.tip_site_ids[f - 1]] for f in range(1, 6)]
    min_clear_mm = 100.0
    for a in range(4):
        d_mm = float(np.linalg.norm(tips[a] - tips[a + 1])) * 1000.0
        if d_mm < min_clear_mm:
            min_clear_mm = d_mm
    return tip_err_mm, joint_effort, wrist_rot, min_clear_mm, float(q[0]), float(q[1])


def _eval_manifold_pose_metrics(
    notes: list[tuple[int, int]],
    regions: dict,
    chosen_xy: dict[int, tuple[float, float]],
    q: np.ndarray,
    ulnar_flex: tuple[float, float] | None = None,
) -> tuple[float, float, float, float, float, float]:
    """L1-L3 manifold metrics using K_bio (_biomechanical_energy) + ulnar tendon energy + mj_geomDistance."""
    import mujoco
    from services.hand_physics.app.controller import (
        build_biomechanical_precision_matrix,
        compute_ulnar_tendon_energy,
    )

    rig = _WORKER_RIG.hands["RH"]
    _WORKER_IK.d_ik.qpos[rig.qpos_idx] = q
    mujoco.mj_kinematics(_WORKER_MODEL, _WORKER_IK.d_ik)

    tip_err_sq_sum = 0.0
    tip_err_mm = 0.0
    for f, _ in notes:
        reg = regions[f]
        cx, cy = chosen_xy[f]
        err_vec = _WORKER_IK.d_ik.site_xpos[rig.tip_site_ids[f - 1]] - np.array([cx, cy, reg.contact_z(cy)])
        e_sq = float(err_vec @ err_vec)
        tip_err_sq_sum += e_sq
        tip_err_mm = max(tip_err_mm, float(np.sqrt(e_sq)) * 1000.0)

    active_fs = {f for f, _ in notes}
    _, q_arch = build_biomechanical_precision_matrix(active_fs, rig)
    e_full = _WORKER_IK._biomechanical_energy("RH", q, notes, regions, chosen_xy)
    e_bio_reg = max(0.0, float(e_full) - 2500.0 * tip_err_sq_sum)
    tendon_e = compute_ulnar_tendon_energy(q, ulnar_flex, active_fingers=active_fs)
    joint_effort = float(np.sqrt(max(0.0, 2.0 * e_bio_reg) + 4.0 * tendon_e))
    wrist_rot = float(np.linalg.norm(q[3:6] - q_arch[3:6]))

    ft = np.zeros(6, dtype=np.float64)
    min_clear_mm = 100.0
    for fa in range(1, 5):
        fb = fa + 1
        geoms_a = list(rig.dp_geom_ids[fa - 1])
        if rig.mp_geom_ids[fa - 1] >= 0:
            geoms_a.append(rig.mp_geom_ids[fa - 1])
        geoms_b = list(rig.dp_geom_ids[fb - 1])
        if rig.mp_geom_ids[fb - 1] >= 0:
            geoms_b.append(rig.mp_geom_ids[fb - 1])
        for ga in geoms_a:
            for gb in geoms_b:
                d_mm = float(mujoco.mj_geomDistance(_WORKER_MODEL, _WORKER_IK.d_ik, ga, gb, 0.10, ft)) * 1000.0
                if d_mm < min_clear_mm:
                    min_clear_mm = d_mm
    return tip_err_mm, joint_effort, wrist_rot, min_clear_mm, float(q[0]), float(q[1])


def _solve_static_chunk(
    args: tuple[list[tuple[int, int, int, int, int]], tuple[float, float] | None, bool]
) -> list[tuple[tuple[int, int, int, int, int], np.ndarray]]:
    from services.hand_physics.app.protocol import key_x_mm

    tasks, ulnar_flex, manifold_v2 = args
    results = []
    for fa, fb, ba, bb, ds in tasks:
        pair = _find_canonical_pair(ba, bb, ds)
        if pair is None:
            fallback = (
                np.array([25.0, 3.0, 1.0, 0.0, 0.0, 0.12], dtype=np.float32)
                if manifold_v2
                else np.array([25.0, 5.0, 1.0, 10.0, 0.0, 0.12], dtype=np.float32)
            )
            results.append(((fa, fb, ba, bb, ds), fallback))
            continue
        ma, mb = pair
        notes = [(fa, ma), (fb, mb)]
        if manifold_v2:
            regions, has_blk = _WORKER_IK.build_key_regions("RH", notes)
            q, chosen_xy = _WORKER_IK.solve_ik_with_regions(
                "RH", notes, regions, has_black=has_blk, max_iters=14, ulnar_flex=ulnar_flex
            )
            tip_err, jeff, wrot, min_clr, wx, wy = _eval_manifold_pose_metrics(
                notes, regions, chosen_xy, q, ulnar_flex=ulnar_flex
            )
        else:
            _, _, contact_tgts, _, has_blk = _WORKER_IK.build_targets("RH", notes)
            q = _WORKER_IK.solve_ik(
                "RH", notes, contact_tgts, has_black=has_blk, max_iters=12, ulnar_flex=ulnar_flex
            )
            tip_err, jeff, wrot, min_clr, wx, wy = _eval_pose_metrics(notes, contact_tgts, q, ulnar_flex=ulnar_flex)
        key_a_x_m = key_x_mm(ma) / 1000.0
        vec = np.array([tip_err, jeff, wrot, min_clr, wx - key_a_x_m, wy], dtype=np.float32)
        results.append(((fa, fb, ba, bb, ds), vec))
    return results


def _solve_trans_chunk(
    args: tuple[list[tuple[int, int, int, int, int]], np.ndarray, tuple[float, float] | None, bool]
) -> list[tuple[tuple[int, int, int, int, int], np.ndarray]]:
    from services.hand_physics.app.controller import (
        build_biomechanical_precision_matrix,
        compute_ulnar_tendon_energy,
    )
    from services.hand_physics.app.protocol import key_x_mm

    tasks, single_q, ulnar_flex, manifold_v2 = args
    rig = _WORKER_RIG.hands["RH"]
    results = []
    for fp, fc, bp, bc, ds in tasks:
        pair = _find_canonical_pair(bp, bc, ds)
        if pair is None:
            results.append(((fp, fc, bp, bc, ds), np.array([3.0, 0.15, 0.03, 0.5, 3.0, 20.0], dtype=np.float32)))
            continue
        mp, mc = pair
        # 1. Exact starting pose at key mp (shifted in wrist_tx to exact mp)
        ref_mp = 62 if bp == 0 else 61
        q_prev = single_q[fp - 1, bp].copy()
        q_prev[0] += (key_x_mm(mp) - key_x_mm(ref_mp)) / 1000.0

        # 2. Target pose at mc warm-started from q_prev with mild wrist continuity prior
        notes_c = [(fc, mc)]
        if manifold_v2:
            regions_c, has_blk_c = _WORKER_IK.build_key_regions("RH", notes_c)
            q_cont, xy_cont = _WORKER_IK.solve_ik_with_regions(
                "RH",
                notes_c,
                regions_c,
                q_init=q_prev,
                has_black=has_blk_c,
                wrist_prior=q_prev[0:3],
                wrist_prior_xy_weight=18.0,
                max_iters=8,
                ulnar_flex=ulnar_flex,
            )
            cont_tip_err, _, _, _, _, _ = _eval_manifold_pose_metrics(
                notes_c, regions_c, xy_cont, q_cont, ulnar_flex=ulnar_flex
            )
            q_curr, xy_curr = _WORKER_IK.solve_ik_with_regions(
                "RH",
                notes_c,
                regions_c,
                q_init=q_prev,
                has_black=has_blk_c,
                wrist_prior=q_prev[0:3],
                wrist_prior_xy_weight=2.0,
                max_iters=10,
                ulnar_flex=ulnar_flex,
            )
            _, curr_eff, _, _, _, _ = _eval_manifold_pose_metrics(
                notes_c, regions_c, xy_curr, q_curr, ulnar_flex=ulnar_flex
            )
            dq = q_curr - q_prev
            K_bio, _ = build_biomechanical_precision_matrix({fp, fc}, rig)
            dq_no_xy = dq.copy()
            dq_no_xy[0:2] = 0.0
            e_kin = float(dq_no_xy @ (K_bio @ dq_no_xy))
            e_wrist_xy = 2.5 * ((dq[0] * 10.0) ** 2) + 2.0 * ((dq[1] * 10.0) ** 2)
            trans_tendon = compute_ulnar_tendon_energy(q_curr, ulnar_flex, active_fingers={fp, fc})
            dq_work = float(np.sqrt(max(0.0, e_kin + e_wrist_xy) + 3.0 * trans_tendon))
        else:
            _, _, tgts_c, _, has_blk_c = _WORKER_IK.build_targets("RH", notes_c)
            # First measure continuity reach error with strong wrist prior (how far wrist MUST move)
            q_cont = _WORKER_IK.solve_ik(
                "RH",
                notes_c,
                tgts_c,
                q_init=q_prev,
                has_black=has_blk_c,
                wrist_prior=q_prev[0:3],
                wrist_prior_xy_weight=18.0,
                max_iters=8,
                ulnar_flex=ulnar_flex,
            )
            cont_tip_err, _, _, _, _, _ = _eval_pose_metrics(notes_c, tgts_c, q_cont, ulnar_flex=ulnar_flex)

            # Then solve natural optimal transition target pose (light wrist continuity prior)
            q_curr = _WORKER_IK.solve_ik(
                "RH",
                notes_c,
                tgts_c,
                q_init=q_prev,
                has_black=has_blk_c,
                wrist_prior=q_prev[0:3],
                wrist_prior_xy_weight=2.0,
                max_iters=10,
                ulnar_flex=ulnar_flex,
            )
            _, curr_eff, _, _, _, _ = _eval_pose_metrics(notes_c, tgts_c, q_curr, ulnar_flex=ulnar_flex)

            dq = q_curr - q_prev
            # Include lateral wrist translation work (scaled in decimeters -> radians equivalent)
            dq_w = dq.copy()
            dq_w[0] = dq[0] * 10.0  # 10cm shift ~ 1.0 unit
            w_vec = _JOINT_W.copy()
            w_vec[0] = 2.5
            trans_tendon = compute_ulnar_tendon_energy(q_curr, ulnar_flex, active_fingers={fp, fc})
            dq_work = float(np.sqrt(np.sum(w_vec * (dq_w ** 2)) + 3.0 * trans_tendon))
        wrist_dx = float(q_curr[0] - q_prev[0])
        wrist_dy = float(q_curr[1] - q_prev[1])
        wrist_drot = float(np.linalg.norm(dq[3:6]))

        vec = np.array([dq_work, wrist_dx, wrist_dy, wrist_drot, curr_eff, cont_tip_err], dtype=np.float32)
        results.append(((fp, fc, bp, bc, ds), vec))
    return results


def _bake_single_point(
    pool: ProcessPoolExecutor,
    n_workers: int,
    ulnar_flex: tuple[float, float] | None,
    *,
    ulnar_only_pairs: bool = False,
    base_tensors: dict[str, np.ndarray] | None = None,
    manifold_v2: bool = False,
) -> dict[str, np.ndarray]:
    """Bake all static & transition 3D MuJoCo tables for one `(flex34, flex45)` point."""
    from services.hand_physics.app.protocol import key_x_mm

    # 1. Single-finger postures (5 x 2)
    if base_tensors is not None:
        single_q = base_tensors["single_q"].astype(np.float64).copy()
        single_wrist_rel = base_tensors["single_wrist_rel"].astype(np.float32).copy()
        single_effort = base_tensors["single_effort"].astype(np.float32).copy()
        pair_static = base_tensors["pair_static"].astype(np.float32).copy()
        pair_trans = base_tensors["pair_trans"].astype(np.float32).copy()
    else:
        single_q = np.zeros((5, 2, 28), dtype=np.float64)
        single_wrist_rel = np.zeros((5, 2, 4), dtype=np.float32)
        single_effort = np.zeros((5, 2, 3), dtype=np.float32)
        pair_static = np.zeros((5, 5, 2, 2, N_DS, 6), dtype=np.float32)
        pair_static[..., 0] = 35.0
        pair_static[..., 1] = 3.0 if manifold_v2 else 6.0
        pair_static[..., 2] = 1.2
        pair_static[..., 3] = -2.0 if manifold_v2 else 5.0
        pair_trans = np.zeros((5, 5, 2, 2, N_DS, 6), dtype=np.float32)

    fingers_single = (3, 4, 5) if ulnar_only_pairs else (1, 2, 3, 4, 5)
    for f in fingers_single:
        for blk in (0, 1):
            midi = 62 if blk == 0 else 61
            notes = [(f, midi)]
            if manifold_v2:
                regions, has_blk = _WORKER_IK.build_key_regions("RH", notes)
                q, chosen_xy = _WORKER_IK.solve_ik_with_regions(
                    "RH", notes, regions, has_black=has_blk, max_iters=16, ulnar_flex=ulnar_flex
                )
                tip_err, jeff, wrot, _, wx, wy = _eval_manifold_pose_metrics(
                    notes, regions, chosen_xy, q, ulnar_flex=ulnar_flex
                )
            else:
                _, _, tgts, _, has_blk = _WORKER_IK.build_targets("RH", notes)
                q = _WORKER_IK.solve_ik("RH", notes, tgts, has_black=has_blk, max_iters=16, ulnar_flex=ulnar_flex)
                tip_err, jeff, wrot, _, wx, wy = _eval_pose_metrics(notes, tgts, q, ulnar_flex=ulnar_flex)
            key_x_m = key_x_mm(midi) / 1000.0
            single_q[f - 1, blk] = q
            single_wrist_rel[f - 1, blk] = [wx - key_x_m, wy, float(q[2]), float(q[5])]
            single_effort[f - 1, blk] = [tip_err, jeff, wrot]

    # 2. Static pair postures: fa < fb
    static_tasks = []
    for fa in range(1, 6):
        for fb in range(fa + 1, 6):
            if ulnar_only_pairs and fa < 3 and fb < 3:
                continue
            for ba in (0, 1):
                for bb in (0, 1):
                    for ds in range(-8, DS_MAX + 1):
                        static_tasks.append((fa, fb, ba, bb, ds))

    # 3. Transition postures
    trans_tasks = []
    for fp in range(1, 6):
        for fc in range(1, 6):
            if ulnar_only_pairs and fp < 3 and fc < 3:
                continue
            for bp in (0, 1):
                for bc in (0, 1):
                    for ds in range(DS_MIN, DS_MAX + 1):
                        trans_tasks.append((fp, fc, bp, bc, ds))

    chunk_sz = max(1, (len(static_tasks) + n_workers * 2 - 1) // (n_workers * 2))
    s_chunks = [
        (static_tasks[i : i + chunk_sz], ulnar_flex, manifold_v2)
        for i in range(0, len(static_tasks), chunk_sz)
    ]
    t_chunk_sz = max(1, (len(trans_tasks) + n_workers * 2 - 1) // (n_workers * 2))
    t_chunks = [
        (trans_tasks[i : i + t_chunk_sz], single_q, ulnar_flex, manifold_v2)
        for i in range(0, len(trans_tasks), t_chunk_sz)
    ]

    for res_list in pool.map(_solve_static_chunk, s_chunks):
        for (fa, fb, ba, bb, ds), vec in res_list:
            idx = ds - DS_MIN
            pair_static[fa - 1, fb - 1, ba, bb, idx] = vec
            neg_ds = -ds
            if DS_MIN <= neg_ds <= DS_MAX:
                sym_vec = vec.copy()
                sym_vec[4] = -vec[4]
                pair_static[fb - 1, fa - 1, bb, ba, neg_ds - DS_MIN] = sym_vec

    for res_list in pool.map(_solve_trans_chunk, t_chunks):
        for (fp, fc, bp, bc, ds), vec in res_list:
            pair_trans[fp - 1, fc - 1, bp, bc, ds - DS_MIN] = vec

    for f in range(5):
        for b in (0, 1):
            pair_static[f, f, b, b, 0 - DS_MIN] = [
                single_effort[f, b, 0],
                single_effort[f, b, 1],
                single_effort[f, b, 2],
                12.0 if manifold_v2 else 25.0,
                single_wrist_rel[f, b, 0],
                single_wrist_rel[f, b, 1],
            ]

    return {
        "single_q": single_q.astype(np.float32),
        "single_wrist_rel": single_wrist_rel,
        "single_effort": single_effort,
        "pair_static": pair_static,
        "pair_trans": pair_trans,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bake 3D MuJoCo M-Hand Physics Atlas (+ optional 3x3 ulnar grid).")
    parser.add_argument("--ulnar-grid", action="store_true", help="Bake 3x3 (flex34, flex45) delta atlas.")
    parser.add_argument("--rebuild-base", action="store_true", help="Rebuild standard (1.0, 1.0) base atlas.")
    parser.add_argument(
        "--manifold-v2",
        action="store_true",
        help="Use L1-L3 continuous manifold SQP + K_bio + mj_geomDistance, writing *_v2.npz without overwriting v1.",
    )
    parser.add_argument("--workers", type=int, default=0, help="Worker process count (0=auto).")
    args = parser.parse_args()

    t0 = time.perf_counter()
    _init_worker()
    n_workers = args.workers if args.workers > 0 else min(16, max(1, (os.cpu_count() or 4) // 2))
    base_name = "mujoco_physics_atlas_v2.npz" if args.manifold_v2 else "mujoco_physics_atlas.npz"
    ulnar_name = "mujoco_physics_atlas_ulnar_v2.npz" if args.manifold_v2 else "mujoco_physics_atlas_ulnar.npz"
    base_path = ROOT / "python" / "fingering_v2" / base_name
    atlas_fmt = "manifold_v2" if args.manifold_v2 else "fixed_v1"

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
        if args.rebuild_base or not base_path.exists() or not args.ulnar_grid:
            print(
                f"Baking standard (1.0, 1.0) MuJoCo 3D atlas ({atlas_fmt}) across {n_workers} workers...",
                flush=True,
            )
            base = _bake_single_point(
                pool, n_workers, None, ulnar_only_pairs=False, manifold_v2=args.manifold_v2
            )
            np.savez_compressed(
                base_path,
                atlas_format=np.array(atlas_fmt),
                ds_min=np.int32(DS_MIN),
                ds_max=np.int32(DS_MAX),
                single_q=base["single_q"],
                single_wrist_rel=base["single_wrist_rel"],
                single_effort=base["single_effort"],
                pair_static=base["pair_static"],
                pair_trans=base["pair_trans"],
            )
            sz_kb = base_path.stat().st_size / 1024.0
            print(f"Saved base atlas -> {base_path} ({sz_kb:.1f} KB) in {time.perf_counter() - t0:.1f}s", flush=True)
        else:
            raw_b = np.load(base_path)
            base = {k: raw_b[k] for k in ("single_q", "single_wrist_rel", "single_effort", "pair_static", "pair_trans")}
            print(f"Loaded existing base atlas from {base_path} as (1.0, 1.0) anchor.", flush=True)

        if args.ulnar_grid:
            g_n = len(ULNAR_GRID)
            se_delta = np.zeros((g_n, g_n, 5, 2, 3), dtype=np.float16)
            sw_delta = np.zeros((g_n, g_n, 5, 2, 4), dtype=np.float16)
            ps_delta = np.zeros((g_n, g_n, 5, 5, 2, 2, N_DS, 6), dtype=np.float16)
            pt_delta = np.zeros((g_n, g_n, 5, 5, 2, 2, N_DS, 6), dtype=np.float16)

            for i, f34 in enumerate(ULNAR_GRID):
                for j, f45 in enumerate(ULNAR_GRID):
                    if f34 >= 1.0 - 1e-6 and f45 >= 1.0 - 1e-6:
                        # Exact zero delta at standard anchor (1.0, 1.0)
                        continue
                    tg = time.perf_counter()
                    pt = _bake_single_point(
                        pool,
                        n_workers,
                        (f34, f45),
                        ulnar_only_pairs=True,
                        base_tensors=base,
                        manifold_v2=args.manifold_v2,
                    )
                    d_se = pt["single_effort"] - base["single_effort"]
                    d_sw = pt["single_wrist_rel"] - base["single_wrist_rel"]
                    d_ps = pt["pair_static"] - base["pair_static"]
                    d_pt = pt["pair_trans"] - base["pair_trans"]
                    # Zero out tiny numerical noise (< 1e-4) to maximize zlib delta compression
                    d_se[np.abs(d_se) < 1e-4] = 0.0
                    d_sw[np.abs(d_sw) < 1e-4] = 0.0
                    d_ps[np.abs(d_ps) < 1e-4] = 0.0
                    d_pt[np.abs(d_pt) < 1e-4] = 0.0
                    se_delta[i, j] = d_se.astype(np.float16)
                    sw_delta[i, j] = d_sw.astype(np.float16)
                    ps_delta[i, j] = d_ps.astype(np.float16)
                    pt_delta[i, j] = d_pt.astype(np.float16)
                    # Quick sanity stats on RH 3-4 M3 (ds=+4, w-w)
                    ds4 = 4 - DS_MIN
                    m3_tip_d = float(ps_delta[i, j, 2, 3, 0, 0, ds4, 0])
                    m3_eff_d = float(ps_delta[i, j, 2, 3, 0, 0, ds4, 1])
                    print(
                        f"  Grid ({f34:.1f}, {f45:.1f}) baked in {time.perf_counter() - tg:.1f}s | "
                        f"3-4 M3 delta: tip_err={m3_tip_d:+.2f}mm, effort={m3_eff_d:+.2f}",
                        flush=True,
                    )

            ulnar_path = ROOT / "python" / "fingering_v2" / ulnar_name
            np.savez_compressed(
                ulnar_path,
                atlas_format=np.array(atlas_fmt),
                ds_min=np.int32(DS_MIN),
                ds_max=np.int32(DS_MAX),
                flex34_grid=np.asarray(ULNAR_GRID, dtype=np.float32),
                flex45_grid=np.asarray(ULNAR_GRID, dtype=np.float32),
                single_effort_delta=se_delta,
                single_wrist_rel_delta=sw_delta,
                pair_static_delta=ps_delta,
                pair_trans_delta=pt_delta,
            )
            u_kb = ulnar_path.stat().st_size / 1024.0
            print(
                f"Saved 3x3 Ulnar MuJoCo Atlas -> {ulnar_path} ({u_kb:.1f} KB) in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
