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
) -> tuple[float, float, float, float, float, float]:
    """Return (tip_err_mm, joint_effort, wrist_rot_strain, min_clear_mm, wrist_x_m, wrist_y_m)."""
    import mujoco

    rig = _WORKER_RIG.hands["RH"]
    _WORKER_IK.d_ik.qpos[rig.qpos_idx] = q
    mujoco.mj_kinematics(_WORKER_MODEL, _WORKER_IK.d_ik)

    tip_err_mm = max(
        float(np.linalg.norm(_WORKER_IK.d_ik.site_xpos[rig.tip_site_ids[f - 1]] - contact_tgts[f]))
        for f, _ in notes
    ) * 1000.0
    dq = q - rig.ref_qpos
    joint_effort = float(np.sqrt(np.sum(_JOINT_W * (dq ** 2))))
    wrist_rot = float(np.linalg.norm(dq[3:6]))

    tips = [_WORKER_IK.d_ik.site_xpos[rig.tip_site_ids[f - 1]] for f in range(1, 6)]
    min_clear_mm = 100.0
    for a in range(4):
        d_mm = float(np.linalg.norm(tips[a] - tips[a + 1])) * 1000.0
        if d_mm < min_clear_mm:
            min_clear_mm = d_mm
    return tip_err_mm, joint_effort, wrist_rot, min_clear_mm, float(q[0]), float(q[1])


def _solve_static_chunk(tasks: list[tuple[int, int, int, int, int]]) -> list[tuple[tuple[int, int, int, int, int], np.ndarray]]:
    from services.hand_physics.app.protocol import key_x_mm

    results = []
    for fa, fb, ba, bb, ds in tasks:
        pair = _find_canonical_pair(ba, bb, ds)
        if pair is None:
            results.append(((fa, fb, ba, bb, ds), np.array([25.0, 5.0, 1.0, 10.0, 0.0, 0.12], dtype=np.float32)))
            continue
        ma, mb = pair
        notes = [(fa, ma), (fb, mb)]
        _, _, contact_tgts, _, has_blk = _WORKER_IK.build_targets("RH", notes)
        q = _WORKER_IK.solve_ik("RH", notes, contact_tgts, has_black=has_blk, max_iters=12)
        tip_err, jeff, wrot, min_clr, wx, wy = _eval_pose_metrics(notes, contact_tgts, q)
        key_a_x_m = key_x_mm(ma) / 1000.0
        vec = np.array([tip_err, jeff, wrot, min_clr, wx - key_a_x_m, wy], dtype=np.float32)
        results.append(((fa, fb, ba, bb, ds), vec))
    return results


def _solve_trans_chunk(
    args: tuple[list[tuple[int, int, int, int, int]], np.ndarray]
) -> list[tuple[tuple[int, int, int, int, int], np.ndarray]]:
    from services.hand_physics.app.protocol import key_x_mm

    tasks, single_q = args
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
        )
        cont_tip_err, _, _, _, _, _ = _eval_pose_metrics(notes_c, tgts_c, q_cont)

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
        )
        _, curr_eff, _, _, _, _ = _eval_pose_metrics(notes_c, tgts_c, q_curr)

        dq = q_curr - q_prev
        # Include lateral wrist translation work (scaled in decimeters -> radians equivalent)
        dq_w = dq.copy()
        dq_w[0] = dq[0] * 10.0  # 10cm shift ~ 1.0 unit
        w_vec = _JOINT_W.copy()
        w_vec[0] = 2.5
        dq_work = float(np.sqrt(np.sum(w_vec * (dq_w ** 2))))
        wrist_dx = float(q_curr[0] - q_prev[0])
        wrist_dy = float(q_curr[1] - q_prev[1])
        wrist_drot = float(np.linalg.norm(dq[3:6]))

        vec = np.array([dq_work, wrist_dx, wrist_dy, wrist_drot, curr_eff, cont_tip_err], dtype=np.float32)
        results.append(((fp, fc, bp, bc, ds), vec))
    return results


def main() -> None:
    t0 = time.perf_counter()
    _init_worker()
    from services.hand_physics.app.protocol import key_x_mm

    # 1. Single-finger postures (5 x 2)
    single_q = np.zeros((5, 2, 28), dtype=np.float64)
    single_wrist_rel = np.zeros((5, 2, 4), dtype=np.float32)
    single_effort = np.zeros((5, 2, 3), dtype=np.float32)
    for f in range(1, 6):
        for blk in (0, 1):
            midi = 62 if blk == 0 else 61
            notes = [(f, midi)]
            _, _, tgts, _, has_blk = _WORKER_IK.build_targets("RH", notes)
            q = _WORKER_IK.solve_ik("RH", notes, tgts, has_black=has_blk, max_iters=16)
            tip_err, jeff, wrot, _, wx, wy = _eval_pose_metrics(notes, tgts, q)
            key_x_m = key_x_mm(midi) / 1000.0
            single_q[f - 1, blk] = q
            single_wrist_rel[f - 1, blk] = [wx - key_x_m, wy, float(q[2]), float(q[5])]
            single_effort[f - 1, blk] = [tip_err, jeff, wrot]

    print("Single-finger MuJoCo 3D postures solved:", flush=True)
    for f in range(1, 6):
        w_w = single_wrist_rel[f - 1, 0]
        w_b = single_wrist_rel[f - 1, 1]
        e_w = single_effort[f - 1, 0]
        e_b = single_effort[f - 1, 1]
        print(
            f"  f={f}: white(dx={w_w[0]*1000:+5.1f}mm, y={w_w[1]*1000:+5.1f}mm, eff={e_w[1]:.2f}) | "
            f"black(dx={w_b[0]*1000:+5.1f}mm, y={w_b[1]*1000:+5.1f}mm, eff={e_b[1]:.2f})",
            flush=True,
        )

    # 2. Static pair postures: solve for fa < fb, ds in [-8..+18], fill symmetric (fb, fa, -ds)
    static_tasks = []
    for fa in range(1, 6):
        for fb in range(fa + 1, 6):
            for ba in (0, 1):
                for bb in (0, 1):
                    for ds in range(-8, DS_MAX + 1):
                        static_tasks.append((fa, fb, ba, bb, ds))

    # 3. Transition postures: all 25 (fp, fc) x 4 (bp, bc) x 37 ds = 3,700
    trans_tasks = []
    for fp in range(1, 6):
        for fc in range(1, 6):
            for bp in (0, 1):
                for bc in (0, 1):
                    for ds in range(DS_MIN, DS_MAX + 1):
                        trans_tasks.append((fp, fc, bp, bc, ds))

    n_workers = min(16, max(1, (os.cpu_count() or 4) // 2))
    print(
        f"Solving {len(static_tasks)} static 3D pairs + {len(trans_tasks)} dynamic 3D transitions "
        f"across {n_workers} workers...",
        flush=True,
    )

    pair_static = np.zeros((5, 5, 2, 2, N_DS, 6), dtype=np.float32)
    # Default high penalty for diagonal/extreme inversions
    pair_static[..., 0] = 35.0
    pair_static[..., 1] = 6.0
    pair_static[..., 2] = 1.2
    pair_static[..., 3] = 5.0

    chunk_sz = max(1, (len(static_tasks) + n_workers * 2 - 1) // (n_workers * 2))
    s_chunks = [static_tasks[i : i + chunk_sz] for i in range(0, len(static_tasks), chunk_sz)]
    t_chunk_sz = max(1, (len(trans_tasks) + n_workers * 2 - 1) // (n_workers * 2))
    t_chunks = [(trans_tasks[i : i + t_chunk_sz], single_q) for i in range(0, len(trans_tasks), t_chunk_sz)]

    pair_trans = np.zeros((5, 5, 2, 2, N_DS, 6), dtype=np.float32)

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
        for res_list in pool.map(_solve_static_chunk, s_chunks):
            for (fa, fb, ba, bb, ds), vec in res_list:
                idx = ds - DS_MIN
                pair_static[fa - 1, fb - 1, ba, bb, idx] = vec
                # Symmetric fill for (fb, fa, bb, ba, -ds)
                neg_ds = -ds
                if DS_MIN <= neg_ds <= DS_MAX:
                    # Relative wrist X shifts by key_a - key_b (~ -ds * white_key_approx), keep same strain metrics
                    sym_vec = vec.copy()
                    sym_vec[4] = -vec[4]
                    pair_static[fb - 1, fa - 1, bb, ba, neg_ds - DS_MIN] = sym_vec

        for res_list in pool.map(_solve_trans_chunk, t_chunks):
            for (fp, fc, bp, bc, ds), vec in res_list:
                pair_trans[fp - 1, fc - 1, bp, bc, ds - DS_MIN] = vec

    # Fill same-finger static (physically valid ONLY when ds == 0 & ba == bb; otherwise invalid!)
    for f in range(5):
        for b in (0, 1):
            pair_static[f, f, b, b, 0 - DS_MIN] = [
                single_effort[f, b, 0],
                single_effort[f, b, 1],
                single_effort[f, b, 2],
                25.0,
                single_wrist_rel[f, b, 0],
                single_wrist_rel[f, b, 1],
            ]

    out_path = ROOT / "python" / "fingering_v2" / "mujoco_physics_atlas.npz"
    np.savez_compressed(
        out_path,
        ds_min=np.int32(DS_MIN),
        ds_max=np.int32(DS_MAX),
        single_q=single_q.astype(np.float32),
        single_wrist_rel=single_wrist_rel,
        single_effort=single_effort,
        pair_static=pair_static,
        pair_trans=pair_trans,
    )
    elapsed = time.perf_counter() - t0
    sz_kb = out_path.stat().st_size / 1024.0
    print(f"Saved MuJoCo 3D Physics Atlas -> {out_path} ({sz_kb:.1f} KB) in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
