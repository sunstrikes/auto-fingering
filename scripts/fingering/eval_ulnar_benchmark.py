"""Ulnar-Beginner Benchmark: 3D MuJoCo Beginner-Tendon Physics Evaluation Suite.

Evaluates piano fingerings under beginner 3-4 / 4-5 juncturae tendinum constraints
(default `flex34=0.20, flex45=0.30`) across the 4 pain-point categories defined in
`docs/ulnar-coupling-beginner-fingering-plan.md` §7.1:
  1. Beyer / Czerny beginner passages (including gentle 5-finger stepwise checks)
  2. Pop block & broken chords (3- and 4-note voicings, Alberti/broken patterns)
  3. Reverse-arch black/white shear 3rds & 4-note chords (RH and mirrored LH)
  4. Fast 3-4 / 4-5 trills, parallel 3rds, and held-voice polyphony

Outputs the 3 Gate-2 metrics:
  - Ulnar strain & 3D reach error reduction (tendon energy, tip reach err mm, fast osc & held locks)
  - Gentle 4-finger retention rate on adjacent white-key stepwise passages
  - Wrist shift / displacement moderation budget (mm/step & shift rate)

Usage:
  1. Dump canonical benchmark cases (so PyTorch V4 or TS solver can predict fingerings):
       python3 scripts/fingering/eval_ulnar_benchmark.py --export-cases /tmp/ulnar_cases.json
  2. Score one or more predicted fingering JSON files under MuJoCo 3D beginner physics:
       .venv-physics/bin/python scripts/fingering/eval_ulnar_benchmark.py \\
           --score baseline=/tmp/std.json guarded=/tmp/beg.json --out-json /tmp/report.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_FLEX34 = 0.20
DEFAULT_FLEX45 = 0.30

_BLACK_PC = {1, 3, 6, 8, 10}


def _is_black(midi: int) -> bool:
    return (int(midi) % 12) in _BLACK_PC


def _note(tick: int, dur: int, midi: int) -> list[int]:
    return [int(tick), int(dur), int(midi)]


def build_canonical_benchmark_cases() -> list[dict[str, Any]]:
    """Return deterministic benchmark cases covering all 4 pain-point categories + gentle-4 check."""
    sec_per_tick = 1.0 / 960.0  # 1 quarter = 480 ticks = 0.50 s (120 BPM)
    cases: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Category 1: Beyer / Czerny beginner passages + gentle 4-finger retention
    # ------------------------------------------------------------------
    # 1a. Gentle 5-finger white-key stepwise melody (RH): C4-D4-E4-F4-G4-F4-E4-D4-C4-D4-E4-F4-G4-F4-E4-D4-C4
    #     Expects gentle natural 4-finger usage on F4 (indices 3, 5, 11, 13)
    pitches_gentle_rh = [60, 62, 64, 65, 67, 65, 64, 62, 60, 62, 64, 65, 67, 65, 64, 62, 60]
    cases.append(
        {
            "id": "cat1_beyer_gentle5_rh",
            "category": "beyer_czerny",
            "hand": "RH",
            "sec": sec_per_tick,
            "is_gentle_f4_check": True,
            "expected_gentle_f4_indices": [3, 5, 11, 13],
            "notes": [_note(i * 420, 400, m) for i, m in enumerate(pitches_gentle_rh)],
            "baseline_fingers": [1, 2, 3, 4, 5, 4, 3, 2, 1, 2, 3, 4, 5, 4, 3, 2, 1],
        }
    )

    # 1b. Gentle 5-finger white-key stepwise melody (LH): G3-F3-E3-D3-C3-D3-E3-F3-G3-F3-E3-D3-C3
    #     Expects gentle natural 4-finger usage on D3 (indices 3, 5, 11)
    pitches_gentle_lh = [55, 53, 52, 50, 48, 50, 52, 53, 55, 53, 52, 50, 48]
    cases.append(
        {
            "id": "cat1_beyer_gentle5_lh",
            "category": "beyer_czerny",
            "hand": "LH",
            "sec": sec_per_tick,
            "is_gentle_f4_check": True,
            "expected_gentle_f4_indices": [3, 5, 11],
            "notes": [_note(i * 420, 400, m) for i, m in enumerate(pitches_gentle_lh)],
            "baseline_fingers": [1, 2, 3, 4, 5, 4, 3, 2, 1, 2, 3, 4, 5],
        }
    )

    # 1c. Czerny-style broken 3-4 stretch pattern (RH): C4-E4-F4-A4-G4-E4-F4-A4-G4-E4-D4-C4 (fast 16ths)
    pitches_czerny = [60, 64, 65, 69, 67, 64, 65, 69, 67, 64, 62, 60]
    cases.append(
        {
            "id": "cat1_czerny_stretch34_rh",
            "category": "beyer_czerny",
            "hand": "RH",
            "sec": sec_per_tick,
            "is_gentle_f4_check": False,
            "notes": [_note(i * 180, 170, m) for i, m in enumerate(pitches_czerny)],
            "baseline_fingers": [1, 2, 3, 4, 3, 2, 3, 4, 3, 2, 2, 1],
        }
    )

    # ------------------------------------------------------------------
    # Category 2: Pop block & broken chords
    # ------------------------------------------------------------------
    # 2a. Pop 4-note block chords (RH): C-E-G-C -> C-E-A-C -> D-F-A-C -> B-D-G-B
    pop_chords_rh: list[list[int]] = []
    pop_base_f: list[int] = []
    chord_seq = [
        ([60, 64, 67, 72], [1, 2, 3, 5]),
        ([60, 64, 69, 72], [1, 2, 4, 5]),
        ([62, 65, 69, 72], [1, 2, 4, 5]),
        ([59, 62, 67, 71], [1, 2, 4, 5]),
        ([60, 64, 67, 72], [1, 2, 3, 5]),
    ]
    for ci, (ms, fs) in enumerate(chord_seq):
        for m, f in zip(ms, fs):
            pop_chords_rh.append(_note(ci * 480, 440, m))
            pop_base_f.append(f)
    cases.append(
        {
            "id": "cat2_pop_block_chords_rh",
            "category": "pop_chords",
            "hand": "RH",
            "sec": sec_per_tick,
            "is_gentle_f4_check": False,
            "notes": pop_chords_rh,
            "baseline_fingers": pop_base_f,
        }
    )

    # 2b. Pop broken arpeggio with 3-4-5 strain (RH): C4-G4-A4-C5-G4-A4-B4-D5-A4-G4-E4-C4
    pitches_pop_arp = [60, 67, 69, 72, 67, 69, 71, 74, 69, 67, 64, 60]
    cases.append(
        {
            "id": "cat2_pop_broken_arp_rh",
            "category": "pop_chords",
            "hand": "RH",
            "sec": sec_per_tick,
            "is_gentle_f4_check": False,
            "notes": [_note(i * 200, 190, m) for i, m in enumerate(pitches_pop_arp)],
            "baseline_fingers": [1, 3, 4, 5, 3, 4, 5, 5, 4, 3, 2, 1],
        }
    )

    # 2c. Pop LH broken chord accompaniment: C3-G3-E3-G3-A2-E3-C3-E3-F2-C3-A2-C3
    pitches_pop_lh = [48, 55, 52, 55, 45, 52, 48, 52, 41, 48, 45, 48]
    cases.append(
        {
            "id": "cat2_pop_broken_lh",
            "category": "pop_chords",
            "hand": "LH",
            "sec": sec_per_tick,
            "is_gentle_f4_check": False,
            "notes": [_note(i * 220, 210, m) for i, m in enumerate(pitches_pop_lh)],
            "baseline_fingers": [5, 1, 3, 1, 5, 1, 3, 1, 5, 1, 3, 1],
        }
    )

    # ------------------------------------------------------------------
    # Category 3: Reverse-arch black/white shear 3rds & 4-note chords
    # ------------------------------------------------------------------
    # 3a. RH reverse-arch B/W 3rds & chords: F4+Ab4, E4+G#4, D4+F#4+Ab4, C4+F4+Ab4+C5
    shear_rh_notes: list[list[int]] = []
    shear_rh_base: list[int] = []
    for ci, (ms, fs) in enumerate(
        [
            ([65, 68], [3, 4]),
            ([64, 68], [3, 4]),
            ([62, 65, 68], [1, 3, 4]),
            ([60, 65, 68, 72], [1, 3, 4, 5]),
            ([65, 68], [3, 4]),
        ]
    ):
        for m, f in zip(ms, fs):
            shear_rh_notes.append(_note(ci * 480, 440, m))
            shear_rh_base.append(f)
    cases.append(
        {
            "id": "cat3_reverse_bw_shear_rh",
            "category": "reverse_bw_shear",
            "hand": "RH",
            "sec": sec_per_tick,
            "is_gentle_f4_check": False,
            "notes": shear_rh_notes,
            "baseline_fingers": shear_rh_base,
        }
    )

    # 3b. LH mirrored reverse-arch B/W shear: G#3(4)+B3(3), F#3(4)+A3(3), Eb3(4)+G3(3)+C4(1)
    shear_lh_notes: list[list[int]] = []
    shear_lh_base: list[int] = []
    for ci, (ms, fs) in enumerate(
        [
            ([56, 59], [4, 3]),
            ([54, 57], [4, 3]),
            ([51, 55, 60], [4, 3, 1]),
            ([48, 51, 55, 60], [5, 4, 3, 1]),
        ]
    ):
        for m, f in zip(ms, fs):
            shear_lh_notes.append(_note(ci * 480, 440, m))
            shear_lh_base.append(f)
    cases.append(
        {
            "id": "cat3_reverse_bw_shear_lh",
            "category": "reverse_bw_shear",
            "hand": "LH",
            "sec": sec_per_tick,
            "is_gentle_f4_check": False,
            "notes": shear_lh_notes,
            "baseline_fingers": shear_lh_base,
        }
    )

    # ------------------------------------------------------------------
    # Category 4: Fast 3-4 / 4-5 trills, parallel 3rds, and held polyphony
    # ------------------------------------------------------------------
    # 4a. Fast monophonic 3-4 trill after approach (RH): C4-D4-E4-F4-E4-F4-E4-F4-E4-F4-G4-E4 (dt=0.14s)
    trill_rh = [60, 62, 64, 65, 64, 65, 64, 65, 64, 65, 67, 64]
    cases.append(
        {
            "id": "cat4_fast_trill_34_rh",
            "category": "trill_and_held",
            "hand": "RH",
            "sec": sec_per_tick,
            "is_gentle_f4_check": False,
            "notes": [_note(i * 135, 130, m) for i, m in enumerate(trill_rh)],
            "baseline_fingers": [1, 2, 3, 4, 3, 4, 3, 4, 3, 4, 5, 3],
        }
    )

    # 4b. Fast 4-5 trill (RH): D4-E4-F4-G4-A4-G4-A4-G4-A4-G4-F4-E4
    trill45_rh = [62, 64, 65, 67, 69, 67, 69, 67, 69, 67, 65, 64]
    cases.append(
        {
            "id": "cat4_fast_trill_45_rh",
            "category": "trill_and_held",
            "hand": "RH",
            "sec": sec_per_tick,
            "is_gentle_f4_check": False,
            "notes": [_note(i * 135, 130, m) for i, m in enumerate(trill45_rh)],
            "baseline_fingers": [1, 2, 3, 4, 5, 4, 5, 4, 5, 4, 3, 2],
        }
    )

    # 4c. Held-voice 3-4/4-5 independent lift polyphony (RH):
    #     Hold E4 (64, dur=1440) while upper voice moves F4-A4-G4-F4; then hold G4 while upper moves A4-B4-A4
    held_notes = [
        _note(0, 1440, 64),
        _note(0, 340, 69),
        _note(360, 340, 67),
        _note(720, 340, 69),
        _note(1080, 340, 65),
        _note(1440, 1080, 67),
        _note(1440, 340, 71),
        _note(1800, 340, 69),
        _note(2160, 340, 71),
    ]
    cases.append(
        {
            "id": "cat4_held_polyphony_rh",
            "category": "trill_and_held",
            "hand": "RH",
            "sec": sec_per_tick,
            "is_gentle_f4_check": False,
            "notes": held_notes,
            "baseline_fingers": [3, 5, 4, 5, 4, 3, 5, 4, 5],
        }
    )

    # 4d. Fast parallel 3rds alternating (RH): (C4,E4)-(D4,F4)-(C4,E4)-(D4,F4)-(E4,G4)-(D4,F4)
    par3_notes: list[list[int]] = []
    par3_base: list[int] = []
    for ci, (ms, fs) in enumerate(
        [
            ([60, 64], [1, 3]),
            ([62, 65], [2, 4]),
            ([60, 64], [1, 3]),
            ([62, 65], [2, 4]),
            ([64, 67], [3, 5]),
            ([62, 65], [2, 4]),
        ]
    ):
        for m, f in zip(ms, fs):
            par3_notes.append(_note(ci * 160, 150, m))
            par3_base.append(f)
    cases.append(
        {
            "id": "cat4_parallel_thirds_rh",
            "category": "trill_and_held",
            "hand": "RH",
            "sec": sec_per_tick,
            "is_gentle_f4_check": False,
            "notes": par3_notes,
            "baseline_fingers": par3_base,
        }
    )

    return cases


def _group_slices(notes: list[list[int]], fingers: list[int], sec: float) -> list[dict[str, Any]]:
    """Group sorted note events into onset slices with active held notes."""
    indexed = sorted(
        [
            {
                "idx": i,
                "tick": int(n[0]),
                "dur": int(n[1]),
                "midi": int(n[2]),
                "finger": int(fingers[i]),
                "onset_sec": float(n[0]) * sec,
                "end_sec": float(n[0] + n[1]) * sec,
            }
            for i, n in enumerate(notes)
        ],
        key=lambda d: (d["tick"], d["midi"]),
    )
    slices: list[dict[str, Any]] = []
    i = 0
    while i < len(indexed):
        t_cur = indexed[i]["tick"]
        group = []
        while i < len(indexed) and indexed[i]["tick"] == t_cur:
            group.append(indexed[i])
            i += 1
        onset_s = group[0]["onset_sec"]
        held = [
            ev
            for prev_sl in slices
            for ev in prev_sl["notes"]
            if ev["end_sec"] > onset_s + 0.015 and all(ev["midi"] != g["midi"] for g in group)
        ]
        slices.append({"tick": t_cur, "onset_sec": onset_s, "notes": group, "held": held})
    return slices


def evaluate_suite_mujoco(
    cases: list[dict[str, Any]],
    preds_by_id: dict[str, list[int]],
    *,
    flex34: float = DEFAULT_FLEX34,
    flex45: float = DEFAULT_FLEX45,
) -> dict[str, Any]:
    """Run 3D MuJoCo beginner-tendon physics evaluation across all benchmark cases."""
    import mujoco
    from services.hand_physics.app.controller import (
        HandIKSolver,
        PianoRigIndex,
        compute_ulnar_tendon_energy,
    )

    xml_path = ROOT / "services" / "hand_physics" / "assets" / "piano_hands_m.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    rig_idx = PianoRigIndex.from_model(model)
    ik = HandIKSolver(model, rig_idx)
    ulnar_flex = (float(flex34), float(flex45))

    per_case: list[dict[str, Any]] = []
    all_tip_errs: list[float] = []
    all_tendon_e: list[float] = []
    all_ulnar_high: int = 0
    all_slices_n: int = 0
    all_osc_events: int = 0
    all_held_ulnar_locks: int = 0
    all_wrist_shifts_mm: list[float] = []
    all_shift_count: int = 0
    all_trans_n: int = 0
    gentle_f4_hits = 0
    gentle_f4_total = 0

    for case in cases:
        cid = case["id"]
        hand = case["hand"]
        sec = float(case["sec"])
        notes = case["notes"]
        fingers = preds_by_id.get(cid, case.get("baseline_fingers"))
        if fingers is None or len(fingers) != len(notes):
            raise ValueError(f"Missing or length-mismatched fingering for case {cid}")

        rig = rig_idx.hands[hand]
        slices = _group_slices(notes, fingers, sec)
        c_tip_errs: list[float] = []
        c_tendon_e: list[float] = []
        c_high = 0
        c_osc = 0
        c_held_locks = 0
        c_shifts_mm: list[float] = []
        c_shift_cnt = 0

        prev_q: np.ndarray | None = None
        prev_mask = 0
        prev_sl_t = -10.0
        prev2_sl_t = -10.0

        for si, sl in enumerate(slices):
            # Active simultaneous + held notes for exact 3D posture IK
            active_by_f: dict[int, int] = {}
            for h_ev in sl["held"]:
                active_by_f[h_ev["finger"]] = h_ev["midi"]
            for n_ev in sl["notes"]:
                active_by_f[n_ev["finger"]] = n_ev["midi"]
            pose_notes = sorted(active_by_f.items())
            active_fs = set(active_by_f.keys())

            _, _, tgts, _, has_blk = ik.build_targets(hand, pose_notes)
            q = ik.solve_ik(
                hand,
                pose_notes,
                tgts,
                q_init=prev_q,
                has_black=has_blk,
                wrist_prior=prev_q[0:3] if prev_q is not None else None,
                wrist_prior_xy_weight=2.0,
                max_iters=16,
                ulnar_flex=ulnar_flex,
            )
            ik.d_ik.qpos[rig.qpos_idx] = q
            mujoco.mj_kinematics(model, ik.d_ik)
            tip_err_mm = max(
                float(np.linalg.norm(ik.d_ik.site_xpos[rig.tip_site_ids[f - 1]] - tgts[f])) * 1000.0
                for f, _ in pose_notes
            )
            te = compute_ulnar_tendon_energy(q, ulnar_flex, active_fingers=active_fs)

            # Check held ulnar lock (one of {3,4} or {4,5} held while the adjacent finger strikes)
            held_fs = {ev["finger"] for ev in sl["held"]}
            struck_fs = {ev["finger"] for ev in sl["notes"]}
            for hf in held_fs:
                for sf in struck_fs:
                    lo, hi = min(hf, sf), max(hf, sf)
                    if (lo, hi) in ((3, 4), (4, 5)):
                        c_held_locks += 1
                        te += 1.2 if (lo, hi) == (3, 4) else 0.9

            # Track 4-bit voice-aligned fast ulnar oscillation
            step_mask = 0
            if si > 0:
                dt = sl["onset_sec"] - prev_sl_t
                if 0.0 < dt < 0.45:
                    prev_notes = slices[si - 1]["notes"]
                    curr_notes = sl["notes"]
                    if len(prev_notes) == len(curr_notes):
                        pairs = list(zip(prev_notes, curr_notes))
                    else:
                        pairs = []
                        for cn in curr_notes:
                            best_p = min(prev_notes, key=lambda pn: abs(pn["midi"] - cn["midi"]))
                            if abs(best_p["midi"] - cn["midi"]) <= 5:
                                pairs.append((best_p, cn))
                    for pn, cn in pairs:
                        fp, fc = pn["finger"], cn["finger"]
                        if (fp, fc) == (3, 4):
                            step_mask |= 0b0001
                        elif (fp, fc) == (4, 3):
                            step_mask |= 0b0010
                        elif (fp, fc) == (4, 5):
                            step_mask |= 0b0100
                        elif (fp, fc) == (5, 4):
                            step_mask |= 0b1000
                rev_step = ((step_mask & 0b0101) << 1) | ((step_mask & 0b1010) >> 1)
                dt_win = sl["onset_sec"] - prev2_sl_t
                if si >= 2 and (prev_mask & rev_step) != 0 and dt_win < 0.70:
                    c_osc += 1
                    te += 0.85

            if prev_q is not None:
                shift_mm = abs(float(q[0] - prev_q[0])) * 1000.0
                c_shifts_mm.append(shift_mm)
                all_wrist_shifts_mm.append(shift_mm)
                all_trans_n += 1
                if shift_mm >= 35.0:
                    c_shift_cnt += 1
                    all_shift_count += 1

            is_high = (te >= 0.15) or (tip_err_mm >= 4.0)
            if is_high:
                c_high += 1
            c_tip_errs.append(tip_err_mm)
            c_tendon_e.append(te)
            all_tip_errs.append(tip_err_mm)
            all_tendon_e.append(te)
            all_ulnar_high += int(is_high)
            all_slices_n += 1
            prev_q = q
            prev2_sl_t = prev_sl_t
            prev_sl_t = sl["onset_sec"]
            prev_mask = step_mask

        all_osc_events += c_osc
        all_held_ulnar_locks += c_held_locks

        c_gentle_rate: float | None = None
        if case.get("is_gentle_f4_check"):
            idxs = case.get("expected_gentle_f4_indices", [])
            hits = sum(1 for idx in idxs if fingers[idx] == 4)
            gentle_f4_hits += hits
            gentle_f4_total += len(idxs)
            c_gentle_rate = hits / max(1, len(idxs))

        per_case.append(
            {
                "id": cid,
                "category": case["category"],
                "hand": hand,
                "slices": len(slices),
                "mean_tip_err_mm": round(float(np.mean(c_tip_errs)), 3),
                "max_tip_err_mm": round(float(np.max(c_tip_errs)), 3),
                "mean_tendon_energy": round(float(np.mean(c_tendon_e)), 4),
                "peak_tendon_energy": round(float(np.max(c_tendon_e)), 4),
                "high_strain_slices": c_high,
                "fast_ulnar_osc_events": c_osc,
                "held_ulnar_locks": c_held_locks,
                "mean_wrist_shift_mm": round(float(np.mean(c_shifts_mm)) if c_shifts_mm else 0.0, 2),
                "large_shifts": c_shift_cnt,
                "gentle_f4_rate": round(c_gentle_rate, 3) if c_gentle_rate is not None else None,
            }
        )

    return {
        "ulnar_flex": {"flex34": flex34, "flex45": flex45},
        "summary": {
            "total_cases": len(cases),
            "total_slices": all_slices_n,
            "mean_tip_err_mm": round(float(np.mean(all_tip_errs)), 3),
            "max_tip_err_mm": round(float(np.max(all_tip_errs)), 3),
            "mean_tendon_energy": round(float(np.mean(all_tendon_e)), 4),
            "peak_tendon_energy": round(float(np.max(all_tendon_e)), 4),
            "high_strain_rate": round(all_ulnar_high / max(1, all_slices_n), 4),
            "fast_ulnar_osc_events": all_osc_events,
            "held_ulnar_locks": all_held_ulnar_locks,
            "gentle_f4_retention_rate": round(gentle_f4_hits / max(1, gentle_f4_total), 4),
            "mean_wrist_shift_mm": round(float(np.mean(all_wrist_shifts_mm)) if all_wrist_shifts_mm else 0.0, 2),
            "large_shifts_per_100": round(100.0 * all_shift_count / max(1, all_trans_n), 2),
        },
        "cases": per_case,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ulnar-Beginner 3D MuJoCo Benchmark")
    parser.add_argument("--export-cases", type=Path, default=None, help="Write canonical benchmark cases JSON.")
    parser.add_argument(
        "--score",
        type=str,
        nargs="*",
        default=None,
        help="Pairs of `label=path/to/preds.json` (or `baseline=builtin`) to score with MuJoCo.",
    )
    parser.add_argument("--flex34", type=float, default=DEFAULT_FLEX34)
    parser.add_argument("--flex45", type=float, default=DEFAULT_FLEX45)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    cases = build_canonical_benchmark_cases()
    if args.export_cases is not None:
        args.export_cases.parent.mkdir(parents=True, exist_ok=True)
        args.export_cases.write_text(json.dumps(cases, indent=2), encoding="utf-8")
        print(f"Exported {len(cases)} benchmark cases -> {args.export_cases}")

    if args.score:
        reports: dict[str, Any] = {}
        for spec in args.score:
            if "=" not in spec:
                raise ValueError(f"Expected label=path, got {spec}")
            label, path_str = spec.split("=", 1)
            if path_str == "builtin":
                preds = {c["id"]: c["baseline_fingers"] for c in cases}
            else:
                raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
                preds = raw["predictions"] if "predictions" in raw else raw
            rep = evaluate_suite_mujoco(cases, preds, flex34=args.flex34, flex45=args.flex45)
            reports[label] = rep
            s = rep["summary"]
            print(
                f"[{label}] tendon_E={s['mean_tendon_energy']:.4f} (peak={s['peak_tendon_energy']:.3f}) | "
                f"tip_err={s['mean_tip_err_mm']:.2f}mm (max={s['max_tip_err_mm']:.2f}mm) | "
                f"high_strain={s['high_strain_rate']*100:.1f}% | osc={s['fast_ulnar_osc_events']} | "
                f"held_locks={s['held_ulnar_locks']} | gentle_f4={s['gentle_f4_retention_rate']*100:.1f}% | "
                f"shift={s['mean_wrist_shift_mm']:.1f}mm ({s['large_shifts_per_100']:.1f}/100)",
                flush=True,
            )
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(reports, indent=2), encoding="utf-8")
            print(f"Saved MuJoCo benchmark report -> {args.out_json}")


if __name__ == "__main__":
    main()
