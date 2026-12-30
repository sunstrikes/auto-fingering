"""Ticket 04 verification tests for piano biomechanics, held continuity, and honest MuJoCo validation."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from app.controller import HandIKSolver, PianoRigIndex
from app.planner import DualHandMotionPlanner
from app.protocol import (
    HAND_SIM_MAX_OVERLAP_MM,
    HAND_SIM_MIN_MIDI,
    HAND_SIM_PROTOCOL_VERSION,
    HandSimRequest,
    KeyContactInput,
    M_HAND_JOINT_NAMES,
)
from app.simulator import DEFAULT_MJCF_PATH, MuJoCoHandSimulator
from app.validator import (
    ATTACK_TRANSIENT_SEC,
    BLACK_STRIKE_THRESHOLD_MM,
    MIN_CONTACT_FORCE_N,
    WHITE_STRIKE_THRESHOLD_MM,
    build_validated_frame,
    inspect_contacts,
    verify_held_note_continuity,
)


@pytest.fixture(scope="module")
def simulator() -> MuJoCoHandSimulator:
    return MuJoCoHandSimulator(mjcf_path=DEFAULT_MJCF_PATH)


def _run_stiffness_probe(stiffness_scale: float) -> float:
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_MJCF_PATH))
    c4_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "key_60_hinge")
    c4_dof = int(model.jnt_dofadr[c4_jid])
    model.jnt_stiffness[c4_dof] *= stiffness_scale
    data = mujoco.MjData(model)
    rig_index = PianoRigIndex.from_model(model)
    ik_solver = HandIKSolver(model, rig_index)
    contacts = [KeyContactInput(hand="RH", midi=60, finger=1, startSec=0.05, endSec=0.35)]
    planner = DualHandMotionPlanner(rig_index, ik_solver, contacts)

    mujoco.mj_resetData(model, data)
    for hand in ("LH", "RH"):
        data.qpos[rig_index.hands[hand].qpos_idx] = planner.initial_qpos(hand, -0.05)
    mujoco.mj_forward(model, data)

    dt = float(model.opt.timestep)
    t = -0.05
    depths: list[float] = []
    c4_qadr = int(model.jnt_qposadr[c4_jid])
    lever = float(rig_index.key_lever_mm[60 - HAND_SIM_MIN_MIDI])
    while t < 0.25:
        planner.apply_controls(data, t)
        mujoco.mj_step(model, data)
        t += dt
        if 0.14 <= t <= 0.24:
            depths.append(float(lever * np.sin(data.qpos[c4_qadr])))
    return float(np.mean(depths))


def test_stiffness_sensitivity_proves_real_physics_contact() -> None:
    soft_depth = _run_stiffness_probe(0.4)
    nominal_depth = _run_stiffness_probe(1.0)
    very_stiff_depth = _run_stiffness_probe(35.0)
    assert soft_depth >= 6.0
    assert nominal_depth >= 6.0
    assert nominal_depth - very_stiff_depth > 2.5, (
        f"Expected stiff key spring to resist real finger force (nom={nominal_depth:.2f}, stiff={very_stiff_depth:.2f})"
    )


@pytest.mark.parametrize(
    ("label", "hand", "specs", "chk_start", "chk_end"),
    [
        ("rh-white-octave", "RH", [(60, 1), (72, 5)], 0.16, 0.50),
        ("lh-white-octave", "LH", [(48, 5), (60, 1)], 0.16, 0.50),
        ("lh-black-octave", "LH", [(54, 5), (66, 1)], 0.16, 0.50),
        ("rh-black-octave", "RH", [(70, 1), (82, 5)], 0.16, 0.50),
        ("rh-3note-mixed", "RH", [(62, 1), (66, 3), (69, 5)], 0.16, 0.50),
        ("lh-3note-mixed", "LH", [(52, 5), (56, 3), (59, 1)], 0.16, 0.50),
        ("rh-4note-white", "RH", [(60, 1), (64, 2), (67, 3), (72, 5)], 0.16, 0.50),
        ("rh-4note-mixed", "RH", [(62, 1), (66, 2), (69, 3), (74, 5)], 0.16, 0.50),
        ("lh-4note-mixed", "LH", [(58, 5), (62, 4), (65, 2), (70, 1)], 0.16, 0.50),
    ],
)
def test_octaves_and_chords_biomechanics_and_clearance(
    simulator: MuJoCoHandSimulator,
    label: str,
    hand: str,
    specs: list[tuple[int, int]],
    chk_start: float,
    chk_end: float,
) -> None:
    contacts = [
        KeyContactInput(hand=hand, midi=midi, finger=finger, startSec=0.10, endSec=0.55)
        for midi, finger in specs
    ]
    resp = simulator.simulate(
        HandSimRequest(
            protocolVersion=HAND_SIM_PROTOCOL_VERSION,
            contactsHash=f"bio-{label}",
            contacts=contacts,
            windowStartSec=0.0,
            windowEndSec=0.70,
            sampleRateHz=60.0,
        )
    )
    hold_frames = [f for f in resp.frames if chk_start <= f.timeSec <= chk_end]
    assert hold_frames

    target_midis = {midi for midi, _ in specs}
    for frame in hold_frames:
        hstate = frame.hands.LH if hand == "LH" else frame.hands.RH
        assert hstate.hidden is False, f"{label} t={frame.timeSec:.3f} hidden: {hstate.reasons}"
        assert hstate.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM
        assert frame.extraMidis is None, f"{label} t={frame.timeSec:.3f} extra={frame.extraMidis}"
        for midi in target_midis:
            thresh = BLACK_STRIKE_THRESHOLD_MM if (midi % 12) in {1, 3, 6, 8, 10} else WHITE_STRIKE_THRESHOLD_MM
            assert frame.keyDepthsMm[midi - HAND_SIM_MIN_MIDI] >= thresh

    # Suspended inactive fingers stay safely clear above black-key plane (+12 mm top)
    active_fingers = {finger for _, finger in specs}
    mid_hold = hold_frames[len(hold_frames) // 2]
    mid_state = mid_hold.hands.LH if hand == "LH" else mid_hold.hands.RH
    for f in range(1, 6):
        if f not in active_fingers:
            assert mid_state.tipPositionsMm[f - 1][2] >= 25.0

    # Verify biomechanical DOFs (roll, pitch, CMC arch/opposition) actively recruit on wide chords/octaves
    idx_roll = M_HAND_JOINT_NAMES.index("forearm_roll")
    idx_pitch = M_HAND_JOINT_NAMES.index("wrist_pitch")
    idx_cmc5 = M_HAND_JOINT_NAMES.index("cmc5_flex")
    idx_thumb_abd = M_HAND_JOINT_NAMES.index("f1_cmc_abd")
    angles = mid_state.jointAngles
    assert (
        abs(angles[idx_roll]) > 0.015
        or abs(angles[idx_pitch]) > 0.015
        or abs(angles[idx_cmc5]) > 0.015
        or abs(angles[idx_thumb_abd]) > 0.08
    )


def test_dual_hand_near_middle_c_maintains_clearance(simulator: MuJoCoHandSimulator) -> None:
    contacts = [
        KeyContactInput(hand="LH", midi=55, finger=5, startSec=0.10, endSec=0.55),
        KeyContactInput(hand="LH", midi=60, finger=1, startSec=0.10, endSec=0.55),
        KeyContactInput(hand="RH", midi=62, finger=1, startSec=0.10, endSec=0.55),
        KeyContactInput(hand="RH", midi=67, finger=5, startSec=0.10, endSec=0.55),
    ]
    resp = simulator.simulate(
        HandSimRequest(
            protocolVersion=HAND_SIM_PROTOCOL_VERSION,
            contactsHash="dual-near-c4",
            contacts=contacts,
            windowStartSec=0.0,
            windowEndSec=0.70,
            sampleRateHz=60.0,
        )
    )
    hold = [f for f in resp.frames if 0.16 <= f.timeSec <= 0.50]
    assert hold
    for frame in hold:
        assert not frame.hands.LH.hidden and not frame.hands.RH.hidden
        assert frame.hands.LH.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM
        assert frame.hands.RH.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM
        assert frame.extraMidis is None
        for midi in (55, 60, 62, 67):
            assert frame.keyDepthsMm[midi - HAND_SIM_MIN_MIDI] >= WHITE_STRIKE_THRESHOLD_MM


def test_held_finger_continuity_without_lift_or_extra_keys(simulator: MuJoCoHandSimulator) -> None:
    model, _, rig_index, ik_solver = simulator._ensure_loaded()
    rh_contacts = [
        KeyContactInput(hand="RH", midi=69, finger=4, startSec=0.05, endSec=0.55),
        KeyContactInput(hand="RH", midi=60, finger=1, startSec=0.30, endSec=0.55),
        KeyContactInput(hand="RH", midi=64, finger=2, startSec=0.30, endSec=0.55),
        KeyContactInput(hand="RH", midi=67, finger=3, startSec=0.30, endSec=0.55),
    ]
    planner_rh = DualHandMotionPlanner(rig_index, ik_solver, rh_contacts)
    report_rh = verify_held_note_continuity(model, rig_index, planner_rh, rh_contacts[0], 0.095, 0.545)
    assert report_rh.is_continuous, f"RH held breaks={report_rh.continuity_broken_times_sec}"
    assert report_rh.min_depth_mm >= 8.5

    lh_contacts = [
        KeyContactInput(hand="LH", midi=48, finger=5, startSec=0.05, endSec=0.55),
        KeyContactInput(hand="LH", midi=52, finger=3, startSec=0.30, endSec=0.55),
        KeyContactInput(hand="LH", midi=55, finger=2, startSec=0.30, endSec=0.55),
        KeyContactInput(hand="LH", midi=59, finger=1, startSec=0.30, endSec=0.55),
    ]
    planner_lh = DualHandMotionPlanner(rig_index, ik_solver, lh_contacts)
    report_lh = verify_held_note_continuity(model, rig_index, planner_lh, lh_contacts[0], 0.095, 0.545)
    assert report_lh.is_continuous, f"LH held breaks={report_lh.continuity_broken_times_sec}"
    assert report_lh.min_depth_mm >= 8.5

    resp = simulator.simulate(
        HandSimRequest(
            protocolVersion=HAND_SIM_PROTOCOL_VERSION,
            contactsHash="held-rh-chord",
            contacts=rh_contacts,
            windowStartSec=0.0,
            windowEndSec=0.65,
            sampleRateHz=60.0,
        )
    )
    for frame in resp.frames:
        assert frame.extraMidis is None
        if frame.timeSec < 0.299:
            for entering_midi in (60, 64, 67):
                assert frame.keyDepthsMm[entering_midi - HAND_SIM_MIN_MIDI] < 0.5
        if 0.35 <= frame.timeSec <= 0.50:
            assert not frame.hands.RH.hidden, f"t={frame.timeSec:.3f} reasons={frame.hands.RH.reasons}"
            for midi in (60, 64, 67, 69):
                assert frame.keyDepthsMm[midi - HAND_SIM_MIN_MIDI] >= WHITE_STRIKE_THRESHOLD_MM


def test_simulate_window_cold_preroll_and_hot_chaining(simulator: MuJoCoHandSimulator) -> None:
    contacts = [
        KeyContactInput(hand="RH", midi=60, finger=1, startSec=0.25, endSec=0.90),
        KeyContactInput(hand="RH", midi=64, finger=3, startSec=0.25, endSec=0.90),
    ]
    # Cold start mid-note must pre-roll above keys and arrive validly pressed at t_start=0.50
    cold = simulator.simulate_window(contacts, 0.50, 0.70, sample_rate_hz=60.0)
    assert cold.response.frames[0].timeSec == pytest.approx(0.50, abs=1e-6)
    first_frame = cold.response.frames[0]
    assert not first_frame.hands.RH.hidden
    assert first_frame.keyDepthsMm[60 - HAND_SIM_MIN_MIDI] >= WHITE_STRIKE_THRESHOLD_MM
    assert first_frame.keyDepthsMm[64 - HAND_SIM_MIN_MIDI] >= WHITE_STRIKE_THRESHOLD_MM

    # Confirm initial_qpos at cold sim_start sits above all keys (never spawning penetrating a key)
    model, _, rig_index, ik_solver = simulator._ensure_loaded()
    planner = DualHandMotionPlanner(rig_index, ik_solver, contacts, cold_start_sec=0.20)
    d_check = mujoco.MjData(model)
    d_check.qpos[rig_index.hands["RH"].qpos_idx] = planner.initial_qpos("RH", 0.20)
    mujoco.mj_forward(model, d_check)
    for f in range(1, 6):
        assert float(d_check.site_xpos[rig_index.hands["RH"].tip_site_ids[f - 1]][2]) * 1000.0 >= 15.0

    # Hot continuation should preserve boundary continuity
    hot = simulator.simulate_window(
        contacts,
        0.70,
        1.00,
        sample_rate_hz=60.0,
        initial_qpos=cold.final_qpos,
        initial_qvel=cold.final_qvel,
        last_pad_contact_sec=cold.last_pad_contact_sec,
    )
    assert hot.response.frames[0].timeSec == pytest.approx(0.70, abs=1e-6)
    max_diff = max(
        abs(a - b)
        for a, b in zip(cold.response.frames[-1].keyDepthsMm, hot.response.frames[0].keyDepthsMm)
    )
    assert max_diff < 1e-5
    assert hot.response.frames[-1].keyDepthsMm[60 - HAND_SIM_MIN_MIDI] < 1.0


def test_validator_honesty_light_touch_missing_transient_extra_and_overlap() -> None:
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_MJCF_PATH))
    data = mujoco.MjData(model)
    rig_index = PianoRigIndex.from_model(model)
    ik_solver = HandIKSolver(model, rig_index)
    rh = rig_index.hands["RH"]

    active_c4 = [KeyContactInput(hand="RH", midi=60, finger=1, startSec=0.10, endSec=0.60)]

    # 1. Missing contact (0 depth, 0 force) past attack transient -> hidden=True, "missing-contact"
    mujoco.mj_resetData(model, data)
    planner = DualHandMotionPlanner(rig_index, ik_solver, active_c4)
    data.qpos[rh.qpos_idx] = planner.rest_qpos["RH"]
    data.qpos[rig_index.hands["LH"].qpos_idx] = planner.rest_qpos["LH"]
    mujoco.mj_forward(model, data)
    missing_frame = build_validated_frame(model, data, rig_index, active_c4, 0.25)
    assert missing_frame.hands.RH.hidden is True
    assert "missing-contact" in missing_frame.hands.RH.reasons
    assert "light-touch-only" not in missing_frame.hands.RH.reasons

    # 2. Attack transient (< ATTACK_TRANSIENT_SEC) -> timingDeviation=True, hidden=False
    transient_frame = build_validated_frame(
        model, data, rig_index, active_c4, 0.10 + 0.5 * ATTACK_TRANSIENT_SEC
    )
    assert transient_frame.hands.RH.timingDeviation is True
    assert "timing-deviation" in transient_frame.hands.RH.reasons
    assert transient_frame.hands.RH.hidden is False

    # 3. Real MuJoCo light touch: small tip force depressing key only ~2-3 mm (< 6.0 mm) past transient
    _, _, _, press_tgts, _ = ik_solver.build_targets("RH", [(1, 60)])
    shallow_tgts = {1: np.array([press_tgts[1][0], press_tgts[1][1], 0.0046], dtype=float)}
    q_light = ik_solver.solve_ik("RH", [(1, 60)], shallow_tgts)
    mujoco.mj_resetData(model, data)
    data.qpos[rh.qpos_idx] = q_light
    data.qpos[rig_index.hands["LH"].qpos_idx] = planner.rest_qpos["LH"]
    mujoco.mj_forward(model, data)
    dt = float(model.opt.timestep)
    for _ in range(35):
        data.ctrl[rh.act_idx] = data.qfrc_bias[rh.dof_idx] + rh.kp * (q_light - data.qpos[rh.qpos_idx]) - rh.kd * data.qvel[rh.dof_idx]
        mujoco.mj_step(model, data)
    diag_light = inspect_contacts(model, data, rig_index)
    c4_depth = float(rig_index.key_lever_mm[60 - HAND_SIM_MIN_MIDI] * np.sin(data.qpos[rig_index.key_qpos_adr[60 - HAND_SIM_MIN_MIDI]]))
    if c4_depth >= WHITE_STRIKE_THRESHOLD_MM or diag_light.pad_key_forces.get(("RH", 1, 60), 0.0) <= MIN_CONTACT_FORCE_N:
        # Step gently downward until real contact force registers with sub-threshold key travel (~2.5 mm)
        shallow_tgts[1][2] = 0.0038
        q_light = ik_solver.solve_ik("RH", [(1, 60)], shallow_tgts)
        for _ in range(35):
            data.ctrl[rh.act_idx] = data.qfrc_bias[rh.dof_idx] + rh.kp * (q_light - data.qpos[rh.qpos_idx]) - rh.kd * data.qvel[rh.dof_idx]
            mujoco.mj_step(model, data)
        diag_light = inspect_contacts(model, data, rig_index)
        c4_depth = float(rig_index.key_lever_mm[60 - HAND_SIM_MIN_MIDI] * np.sin(data.qpos[rig_index.key_qpos_adr[60 - HAND_SIM_MIN_MIDI]]))
    assert 0.5 < c4_depth < WHITE_STRIKE_THRESHOLD_MM
    assert diag_light.pad_key_forces.get(("RH", 1, 60), 0.0) > MIN_CONTACT_FORCE_N
    light_frame = build_validated_frame(model, data, rig_index, active_c4, 0.30)
    assert light_frame.hands.RH.hidden is True
    assert "light-touch-only" in light_frame.hands.RH.reasons
    assert "missing-contact" not in light_frame.hands.RH.reasons

    # 4. Extra key depressed past threshold (simulate RH pressing D4 while score asks only for C4)
    wrong_key_contacts = [KeyContactInput(hand="RH", midi=62, finger=1, startSec=0.0, endSec=0.40)]
    planner_d4 = DualHandMotionPlanner(rig_index, ik_solver, wrong_key_contacts)
    mujoco.mj_resetData(model, data)
    data.qpos[rh.qpos_idx] = planner_d4.initial_qpos("RH", 0.0)
    data.qpos[rig_index.hands["LH"].qpos_idx] = planner_d4.initial_qpos("LH", 0.0)
    mujoco.mj_forward(model, data)
    t_s = 0.0
    while t_s < 0.25:
        planner_d4.apply_controls(data, t_s)
        mujoco.mj_step(model, data)
        t_s += dt
    extra_frame = build_validated_frame(model, data, rig_index, active_c4, 0.25)
    assert extra_frame.extraMidis is not None and 62 in extra_frame.extraMidis
    assert extra_frame.hands.RH.hidden is True
    assert "extra-key" in extra_frame.hands.RH.reasons

    # 5. Excessive finger/hand geometric collision overlap (> 5.0 mm) -> hidden=True, "collision-overlap"
    mujoco.mj_resetData(model, data)
    q_lh_c4 = ik_solver.get_posture_pack("LH", [(1, 60)])[3]
    q_rh_c4 = ik_solver.get_posture_pack("RH", [(1, 60)])[3]
    data.qpos[rig_index.hands["LH"].qpos_idx] = q_lh_c4
    data.qpos[rh.qpos_idx] = q_rh_c4
    mujoco.mj_forward(model, data)
    overlap_frame = build_validated_frame(model, data, rig_index, active_c4, 0.25)
    assert overlap_frame.hands.RH.maxOverlapMm > HAND_SIM_MAX_OVERLAP_MM
    assert overlap_frame.hands.RH.hidden is True
    assert "collision-overlap" in overlap_frame.hands.RH.reasons


def test_cross_hand_role_flip_avoids_same_plane_collision() -> None:
    """When LH holds G4 before crossing over RH to Bb5, LH must layer above overlapping RH Bb4."""
    contacts = [
        KeyContactInput(hand="LH", finger=5, midi=67, startSec=0.000, endSec=0.283, phraseId=0),
        KeyContactInput(hand="RH", finger=4, midi=74, startSec=0.000, endSec=0.142, phraseId=0),
        KeyContactInput(hand="RH", finger=2, midi=70, startSec=0.142, endSec=0.283, phraseId=0),
        KeyContactInput(hand="RH", finger=1, midi=67, startSec=0.283, endSec=0.425, phraseId=0),
        KeyContactInput(hand="RH", finger=5, midi=79, startSec=0.425, endSec=0.566, phraseId=0),
        KeyContactInput(hand="LH", finger=1, midi=82, startSec=0.566, endSec=1.132, phraseId=0),
        KeyContactInput(hand="RH", finger=3, midi=74, startSec=0.566, endSec=0.708, phraseId=0),
    ]
    sim = MuJoCoHandSimulator()
    req = HandSimRequest(
        protocolVersion=HAND_SIM_PROTOCOL_VERSION,
        contactsHash="cross-role-flip-regression",
        contacts=contacts,
        sampleRateHz=60.0,
    )
    res = sim.simulate(req)
    for c in contacts:
        mid = (c.startSec + min(c.endSec, c.startSec + 0.14)) / 2.0
        fr = min(res.frames, key=lambda f: abs(f.timeSec - mid))
        hs = fr.hands.LH if c.hand == "LH" else fr.hands.RH
        assert fr.keyDepthsMm[c.midi - HAND_SIM_MIN_MIDI] >= 7.0, (
            f"{c.hand} f{c.finger} midi={c.midi} at t={mid:.3f}s missed key: depth={fr.keyDepthsMm[c.midi - HAND_SIM_MIN_MIDI]:.1f}mm reasons={hs.reasons}"
        )
        assert not hs.hidden, f"{c.hand} hidden at t={mid:.3f}s: reasons={hs.reasons}"


def test_mixed_black_thumb_index_chords_preserve_monotonic_abduction_and_clearance(
    simulator: MuJoCoHandSimulator,
) -> None:
    """Mixed black-thumb+index white-outer chords must press cleanly without finger scissoring or f4/f5 X-inversion."""
    idx_yaw = M_HAND_JOINT_NAMES.index("wrist_yaw")
    idx_abds = [M_HAND_JOINT_NAMES.index(f"f{f}_mcp_abd") for f in (2, 3, 4, 5)]

    # 1. LH Ab3(5)-Eb4(2)-Bb4(1) -> C4(4)-Eb4(2)-Ab4(1) transition (4-2-1)
    seq_421 = [
        KeyContactInput(hand="LH", finger=5, midi=56, startSec=0.0, endSec=0.45, phraseId=0),
        KeyContactInput(hand="LH", finger=2, midi=63, startSec=0.0, endSec=0.45, phraseId=0),
        KeyContactInput(hand="LH", finger=1, midi=70, startSec=0.0, endSec=0.45, phraseId=0),
        KeyContactInput(hand="LH", finger=4, midi=60, startSec=0.45, endSec=1.05, phraseId=0),
        KeyContactInput(hand="LH", finger=2, midi=63, startSec=0.45, endSec=1.05, phraseId=0),
        KeyContactInput(hand="LH", finger=1, midi=68, startSec=0.45, endSec=1.05, phraseId=0),
    ]
    res_421 = simulator.simulate(
        HandSimRequest(
            protocolVersion=HAND_SIM_PROTOCOL_VERSION,
            contactsHash="lh-mixed-421-regression",
            contacts=seq_421,
            windowStartSec=0.0,
            windowEndSec=1.10,
            sampleRateHz=60.0,
        )
    )
    hold_421 = [f for f in res_421.frames if 0.55 <= f.timeSec <= 0.98]
    assert hold_421
    for fr in hold_421:
        lh = fr.hands.LH
        assert not lh.hidden and not lh.timingDeviation, f"4-2-1 t={fr.timeSec:.3f}s invalid: {lh.reasons}"
        assert fr.extraMidis is None, f"4-2-1 t={fr.timeSec:.3f}s extra={fr.extraMidis}"
        assert lh.maxOverlapMm <= HAND_SIM_MAX_OVERLAP_MM
        assert fr.keyDepthsMm[60 - HAND_SIM_MIN_MIDI] >= WHITE_STRIKE_THRESHOLD_MM
        assert fr.keyDepthsMm[63 - HAND_SIM_MIN_MIDI] >= BLACK_STRIKE_THRESHOLD_MM
        assert fr.keyDepthsMm[68 - HAND_SIM_MIN_MIDI] >= BLACK_STRIKE_THRESHOLD_MM
    mid_421 = hold_421[len(hold_421) // 2].hands.LH
    assert abs(mid_421.jointAngles[idx_yaw]) < np.deg2rad(15.0)
    abds_421 = [mid_421.jointAngles[i] for i in idx_abds]
    assert abds_421[0] <= abds_421[1] + 0.03 and abds_421[1] <= abds_421[2] + 0.03 and abds_421[2] <= abds_421[3] + 0.03
    assert mid_421.tipPositionsMm[3][0] > mid_421.tipPositionsMm[4][0]  # f4 stays right of f5 on LH

    # 2. Manual-anchor 3-2-1 on C4(3)-Eb4(2)-Ab4(1): monotonic f3<=f4<=f5 and no f4/f5 X-inversion
    chord_321 = [
        KeyContactInput(hand="LH", finger=3, midi=60, startSec=0.10, endSec=0.60, phraseId=0),
        KeyContactInput(hand="LH", finger=2, midi=63, startSec=0.10, endSec=0.60, phraseId=0),
        KeyContactInput(hand="LH", finger=1, midi=68, startSec=0.10, endSec=0.60, phraseId=0),
    ]
    res_321 = simulator.simulate(
        HandSimRequest(
            protocolVersion=HAND_SIM_PROTOCOL_VERSION,
            contactsHash="lh-mixed-321-regression",
            contacts=chord_321,
            windowStartSec=0.0,
            windowEndSec=0.65,
            sampleRateHz=60.0,
        )
    )
    mid_321 = min(res_321.frames, key=lambda f: abs(f.timeSec - 0.35))
    assert not mid_321.hands.LH.hidden
    assert mid_321.extraMidis is None
    abds_321 = [mid_321.hands.LH.jointAngles[i] for i in idx_abds]
    assert abds_321[1] <= abds_321[2] + 0.04 and abds_321[2] <= abds_321[3] + 0.04
    assert mid_321.hands.LH.tipPositionsMm[3][0] > mid_321.hands.LH.tipPositionsMm[4][0]

    # 3. LH 5-3-1 chord (C3-Eb3-Ab3): inactive f4 must remain between f3 and active f5 in X
    chord_531 = [
        KeyContactInput(hand="LH", finger=5, midi=48, startSec=0.10, endSec=0.60, phraseId=0),
        KeyContactInput(hand="LH", finger=3, midi=51, startSec=0.10, endSec=0.60, phraseId=0),
        KeyContactInput(hand="LH", finger=1, midi=56, startSec=0.10, endSec=0.60, phraseId=0),
    ]
    res_531 = simulator.simulate(
        HandSimRequest(
            protocolVersion=HAND_SIM_PROTOCOL_VERSION,
            contactsHash="lh-mixed-531-regression",
            contacts=chord_531,
            windowStartSec=0.0,
            windowEndSec=0.65,
            sampleRateHz=60.0,
        )
    )
    mid_531 = min(res_531.frames, key=lambda f: abs(f.timeSec - 0.35))
    assert not mid_531.hands.LH.hidden
    assert mid_531.hands.LH.tipPositionsMm[2][0] > mid_531.hands.LH.tipPositionsMm[3][0] > mid_531.hands.LH.tipPositionsMm[4][0]


def test_key_surface_region_ik_bounds_lever_scaling_and_adaptive_depth(
    simulator: MuJoCoHandSimulator,
) -> None:
    """Augmented OSQP region IK must keep contact points inside MJCF key boxes, obey lever-arm Z slope,
    and automatically adapt white/black contact depth on mixed chords without chord-pattern heuristics."""
    _, _, rig_index, ik_solver = simulator._ensure_loaded()
    assert len(rig_index.key_geoms) == 88
    c4_geom = rig_index.key_geoms[60 - HAND_SIM_MIN_MIDI]
    assert not c4_geom.is_black
    assert len(c4_geom.neighbor_black_x) == 1  # C#4 flanks C4 on the right
    assert c4_geom.rear_avail_radius_m > 0.0072  # C4 upper strip fits non-thumb pads cleanly
    d4_geom = rig_index.key_geoms[62 - HAND_SIM_MIN_MIDI]
    assert len(d4_geom.neighbor_black_x) == 2  # C#4 and D#4 flank D4
    g4_geom = rig_index.key_geoms[67 - HAND_SIM_MIN_MIDI]
    assert g4_geom.rear_avail_radius_m > 0.0064  # Tapered black keys open G4 canyon for anisotropic pads

    # Hinged key lever-arm law: contact_z rises monotonically as contact moves deeper (+Y toward hinge).
    regs_c4, _ = ik_solver.build_key_regions("LH", [(4, 60)])
    reg_c4 = regs_c4[4]
    assert reg_c4.contact_z(reg_c4.y_max) > reg_c4.contact_z(reg_c4.y_min)
    assert reg_c4.z_slope_y() > 0.0

    # Mixed chords: OSQP must keep every chosen (c_x, c_y) inside its KeySurfaceRegion box,
    # automatically slide white-key outer fingers inward (+Y) to relieve wrist yaw, and keep wrist_z >= 40 mm.
    for hand, notes in [
        ("LH", [(4, 60), (2, 63), (1, 68)]),
        ("LH", [(3, 60), (2, 63), (1, 68)]),
        ("RH", [(1, 77), (2, 80), (5, 89)]),
    ]:
        regions, has_black = ik_solver.build_key_regions(hand, notes)
        q_c, chosen_xy = ik_solver.solve_ik_with_regions(hand, notes, regions, has_black=has_black)
        assert float(q_c[2]) >= 0.0399, f"{hand} {notes} collapsed wrist_z={q_c[2]*1000:.1f}mm"
        for f, _ in notes:
            reg = regions[f]
            cx, cy = chosen_xy[f]
            assert reg.x_min - 1e-6 <= cx <= reg.x_max + 1e-6
            assert reg.y_min - 1e-6 <= cy <= reg.y_max + 1e-6
        if hand == "LH" and (4, 60) in notes:
            # White f4 automatically shifts >= 5 mm deeper (+Y) than nominal -143 mm to align with black f1/f2.
            assert chosen_xy[4][1] - regions[4].y_pref >= 0.005
            assert abs(float(q_c[5])) < np.deg2rad(10.0)

    # Phase-2 two-zone white-key L-shape: straight-aligned f4 on C4 (LH 4-2-1) steps into C4's upper strip
    # beside C#4, while diagonally splayed octave f5 on F6 (RH 1-2-5) stays safely on the wide front pad.
    _, _, qc_421, _ = ik_solver.get_posture_pack("LH", [(4, 60), (2, 63), (1, 68)])
    xy_421 = dict((f, (x, y)) for f, x, y in ik_solver.measure_tip_xy("LH", qc_421, [(4, 60), (2, 63), (1, 68)]))
    assert xy_421[4][1] > -0.115, f"Expected f4 in C4 upper corridor, got y={xy_421[4][1]*1000:.1f}mm"
    assert abs(float(qc_421[5])) < np.deg2rad(5.0)
    _, _, qc_125, _ = ik_solver.get_posture_pack("RH", [(1, 77), (2, 80), (5, 89)])
    xy_125 = dict((f, (x, y)) for f, x, y in ik_solver.measure_tip_xy("RH", qc_125, [(1, 77), (2, 80), (5, 89)]))
    assert xy_125[5][1] < -0.125, f"Expected splayed octave f5 to stay on F6 front pad, got y={xy_125[5][1]*1000:.1f}mm"


def test_anti_foldback_sign_inversion_idle_fan_and_single_note_ulnar_ordering(
    simulator: MuJoCoHandSimulator,
) -> None:
    """Universal posture hygiene regressions across standard and stiff ulnar profiles:
    - Black-thumb + white-outer chords (RH Bb4(1)+G5(4), RH Eb4(1)+Ab4(2)+C5(4), LH Ab4(1)+Eb4(2)+C4(4))
      must avoid backward MCP collapse (>75 deg), sign-inverted abduction propagation onto idle f2/f3,
      negative wrist pitch-back, and unintended black-key smashing by coupled idle fingers.
    - Wide 2-5 spans (LH Eb3(2)+F2(5)) must smoothly fan bracketed idle f3/f4 without crab-claw V-gaps.
    - Single-note finger-3 strikes (RH G5(3), LH C3(3)) must keep abd(f4) < abd(f5) with clear tip separation.
    """
    from app.protocol import HandSimUlnarProfile, HandSimUlnarSide

    _, _, rig, ik = simulator._ensure_loaded()
    beg_profile = HandSimUlnarProfile(
        LH=HandSimUlnarSide(flex34=0.2, flex45=0.3),
        RH=HandSimUlnarSide(flex34=0.2, flex45=0.3),
    )

    # 1. RH Bb4(1) + G5(4): no MCP collapse, no leftward idle F2/F3 skew, no D#5 extra key smash
    for label, up in [("std", None), ("beg", beg_profile)]:
        contacts = [
            KeyContactInput(hand="RH", finger=1, midi=70, startSec=0.10, endSec=0.55),
            KeyContactInput(hand="RH", finger=4, midi=79, startSec=0.10, endSec=0.55),
        ]
        res = simulator.simulate(
            HandSimRequest(
                protocolVersion=HAND_SIM_PROTOCOL_VERSION,
                contactsHash=f"anti-fold-bb4-g5-{label}",
                contacts=contacts,
                windowStartSec=0.0,
                windowEndSec=0.65,
                sampleRateHz=60.0,
                ulnarProfile=up,
            )
        )
        mid = min(res.frames, key=lambda f: abs(f.timeSec - 0.35))
        rh = mid.hands.RH
        assert not rh.hidden, f"{label} RH hidden: {rh.reasons}"
        assert mid.extraMidis is None, f"{label} extra keys: {mid.extraMidis}"
        assert mid.keyDepthsMm[70 - HAND_SIM_MIN_MIDI] >= BLACK_STRIKE_THRESHOLD_MM
        assert mid.keyDepthsMm[79 - HAND_SIM_MIN_MIDI] >= WHITE_STRIKE_THRESHOLD_MM
        assert mid.keyDepthsMm[75 - HAND_SIM_MIN_MIDI] < 1.0  # D#5 never smashed by coupled F3
        assert np.rad2deg(rh.jointAngles[21]) < 75.0  # F4 MCP avoids 80-92 deg backward collapse
        assert np.rad2deg(rh.jointAngles[12]) > -6.0  # F2 not yanked leftward by inverted F4 abd
        assert np.rad2deg(rh.jointAngles[16]) > -6.0  # F3 not yanked leftward by inverted F4 abd
        assert np.rad2deg(rh.jointAngles[4]) > -3.0   # wrist does not pitch backward
        assert rh.tipPositionsMm[1][1] > 50.0         # idle F2 curled back out of deep fallboard
        assert rh.tipPositionsMm[2][1] > 45.0         # idle F3 curled back out of deep fallboard

    # 2. Single-flanked white C4/C5 on black-thumb+index chords enters upper corridor under std & beg
    for hand, notes in [
        ("RH", [(1, 63), (2, 68), (4, 72)]),
        ("LH", [(1, 68), (2, 63), (4, 60)]),
    ]:
        for uf in [None, (0.2, 0.3)]:
            _, _, qc, qp = ik.get_posture_pack(hand, notes, ulnar_flex=uf)
            xy = dict((f, (x, y)) for f, x, y in ik.measure_tip_xy(hand, qc, notes))
            assert xy[4][1] > -0.115, f"{hand} {notes} uf={uf} failed upper corridor: y={xy[4][1]*1000:.1f}mm"
            assert np.rad2deg(qp[21]) < 55.0, f"{hand} {notes} uf={uf} F4 over-flexed: {np.rad2deg(qp[21]):.1f}deg"

    # 3. Wide 2-5 span (LH Eb3(2) + F2(5)) fans idle F3/F4 smoothly without >48 mm V-gap
    _, _, _, qp_25 = ik.get_posture_pack("LH", [(2, 51), (5, 41)])
    assert qp_25[16] < -0.10 and qp_25[20] > 0.08

    # 4. Single-note finger-3 keeps abd(f4) < abd(f5) and >= 16 mm tip separation under std & beg
    for hand, midi in [("RH", 79), ("LH", 48)]:
        r_h = rig.hands[hand]
        sign = 1.0 if hand == "RH" else -1.0
        for uf in [None, (0.2, 0.3)]:
            _, _, _, qp_3 = ik.get_posture_pack(hand, [(3, midi)], ulnar_flex=uf)
            assert qp_3[20] < qp_3[24] - 0.04, f"{hand} single-3 abd4 >= abd5"
            ik.d_ik.qpos[r_h.qpos_idx] = qp_3
            mujoco.mj_kinematics(ik.model, ik.d_ik)
            sep_45_mm = (
                float(ik.d_ik.site_xpos[r_h.tip_site_ids[4]][0] - ik.d_ik.site_xpos[r_h.tip_site_ids[3]][0])
                * sign
                * 1000.0
            )
            assert sep_45_mm >= 12.0, f"{hand} single-3 uf={uf} F4-F5 too close: {sep_45_mm:.1f}mm"

    # 5. Wide white-key 1-2 tritone (RH F4(1) + B4(2) + D5(4)) presses F4 cleanly without smashing G4
    c_tri = [
        KeyContactInput(hand="RH", finger=1, midi=65, startSec=0.10, endSec=0.50),
        KeyContactInput(hand="RH", finger=2, midi=71, startSec=0.10, endSec=0.50),
        KeyContactInput(hand="RH", finger=4, midi=74, startSec=0.10, endSec=0.50),
    ]
    res_tri = simulator.simulate(
        HandSimRequest(
            protocolVersion=HAND_SIM_PROTOCOL_VERSION,
            contactsHash="wide-12-tritone-f4-b4-d5",
            contacts=c_tri,
            windowStartSec=0.0,
            windowEndSec=0.60,
            sampleRateHz=60.0,
        )
    )
    mid_tri = min(res_tri.frames, key=lambda f: abs(f.timeSec - 0.30))
    assert not mid_tri.hands.RH.hidden, f"tritone hidden: {mid_tri.hands.RH.reasons}"
    assert mid_tri.extraMidis is None
    assert mid_tri.keyDepthsMm[65 - HAND_SIM_MIN_MIDI] >= WHITE_STRIKE_THRESHOLD_MM
    assert mid_tri.keyDepthsMm[67 - HAND_SIM_MIN_MIDI] < 1.0


def test_all_seven_white_keys_upper_corridor_accessible_for_f2_f3_f4(
    simulator: MuJoCoHandSimulator,
) -> None:
    """L1+L2+L3 Gate 2: Across all 7 white pitch classes (C,D,E,F,G,A,B), F2/F3/F4 paired with
    F1 on an adjacent black key must enter the upper corridor (y > -117.5mm) and depress the white
    key cleanly with < 0.5mm neighbor black-key cross-talk and zero swan-neck/claw deformation."""
    from app.protocol import is_black_key

    white_keys = [
        ("C", 72), ("D", 74), ("E", 76), ("F", 77), ("G", 79), ("A", 81), ("B", 83),
    ]
    for f in (2, 3, 4):
        for name, w_midi in white_keys:
            # Select an anatomically comfortable adjacent black key below w_midi for thumb F1
            span_cands = (
                (w_midi - 3, w_midi - 4, w_midi - 2, w_midi - 5) if f == 2 else
                (w_midi - 6, w_midi - 5, w_midi - 7, w_midi - 4) if f == 3 else
                (w_midi - 8, w_midi - 9, w_midi - 7, w_midi - 10)
            )
            b_midi = next(m for m in span_cands if is_black_key(m))
            contacts = [
                KeyContactInput(hand="RH", finger=1, midi=b_midi, startSec=0.10, endSec=0.45),
                KeyContactInput(hand="RH", finger=f, midi=w_midi, startSec=0.10, endSec=0.45),
            ]
            res = simulator.simulate(
                HandSimRequest(
                    protocolVersion=HAND_SIM_PROTOCOL_VERSION,
                    contactsHash=f"uc-7x3-f{f}-{name}",
                    contacts=contacts,
                    windowStartSec=0.0,
                    windowEndSec=0.45,
                    sampleRateHz=30.0,
                )
            )
            mid = min(res.frames, key=lambda fr: abs(fr.timeSec - 0.35))
            rh = mid.hands.RH
            tip_y_mm = -rh.tipPositionsMm[f - 1][1]
            depth_w = mid.keyDepthsMm[w_midi - HAND_SIM_MIN_MIDI]
            nbr_blacks = [
                m for m in (w_midi - 1, w_midi + 1)
                if is_black_key(m) and m != b_midi
            ]
            max_xtalk = max((mid.keyDepthsMm[m - HAND_SIM_MIN_MIDI] for m in nbr_blacks), default=0.0)
            base = 12 + (f - 2) * 4
            mcp_deg = float(np.rad2deg(rh.jointAngles[base + 1]))
            pip_deg = float(np.rad2deg(rh.jointAngles[base + 2]))
            dip_deg = float(np.rad2deg(rh.jointAngles[base + 3]))

            assert not rh.hidden, f"F{f} on {name}5 (thumb {b_midi}) hidden: {rh.reasons}"
            assert tip_y_mm > -117.5, f"F{f} on {name}5 stayed out of upper corridor: y={tip_y_mm:.1f}mm"
            assert depth_w >= WHITE_STRIKE_THRESHOLD_MM, f"F{f} on {name}5 depth={depth_w:.2f}mm"
            assert max_xtalk < 0.5, f"F{f} on {name}5 neighbor black xtalk={max_xtalk:.2f}mm"
            assert not (mcp_deg > 65.0 and dip_deg < -1.0), f"F{f} on {name}5 swan-neck"
            assert not (mcp_deg < -5.0 and pip_deg > 72.0), f"F{f} on {name}5 claw-hand"


def test_upper_corridor_multi_note_mixed_chords_and_f5(
    simulator: MuJoCoHandSimulator,
) -> None:
    """L1+L2+L3 Gate 2 expansion: 3-note and 4-note mixed chords (and F5 upper-corridor entry
    when flanked by black keys) must depress all targets cleanly with < 0.5mm neighbor black-key
    cross-talk and zero swan-neck or claw-hand deformation."""
    from app.protocol import is_black_key

    cases: list[tuple[str, str, list[tuple[int, int]], list[tuple[int, int]]]] = [
        # (label, hand, notes, expected_upper_corridor_white_pairs)
        (
            "3note-bb-maj-rh",
            "RH",
            [(1, 70), (2, 74), (4, 77)],  # Bb4 + D5(upper) + F5(upper)
            [(2, 74), (4, 77)],
        ),
        (
            "3note-fsharp-min-lh",
            "LH",
            [(5, 54), (3, 57), (1, 61)],  # F#3 + A3(upper) + C#4
            [(3, 57)],
        ),
        (
            "4note-bb-maj-oct-rh",
            "RH",
            [(1, 70), (2, 74), (3, 77), (5, 82)],  # Bb4 + D5(upper) + F5(upper) + Bb5
            [(2, 74), (3, 77)],
        ),
        (
            "f5-mixed-black-chord-rh",
            "RH",
            [(1, 70), (4, 78), (5, 79)],  # Bb4 + F#5 + G5 (F5 cleanly coordinated alongside black keys)
            [],
        ),
    ]
    for label, hand, notes, uc_targets in cases:
        contacts = [
            KeyContactInput(hand=hand, finger=f, midi=m, startSec=0.10, endSec=0.45)
            for f, m in notes
        ]
        res = simulator.simulate(
            HandSimRequest(
                protocolVersion=HAND_SIM_PROTOCOL_VERSION,
                contactsHash=f"uc-multi-{label}",
                contacts=contacts,
                windowStartSec=0.0,
                windowEndSec=0.45,
                sampleRateHz=30.0,
            )
        )
        mid = min(res.frames, key=lambda fr: abs(fr.timeSec - 0.35))
        hs = mid.hands.RH if hand == "RH" else mid.hands.LH
        target_midis = {m for _, m in notes}
        assert not hs.hidden, f"{label} hidden: {hs.reasons}"
        for f, m in notes:
            thresh = BLACK_STRIKE_THRESHOLD_MM if is_black_key(m) else WHITE_STRIKE_THRESHOLD_MM
            depth = mid.keyDepthsMm[m - HAND_SIM_MIN_MIDI]
            assert depth >= thresh, f"{label} f={f} m={m} depth={depth:.2f}mm < {thresh}"
            if f >= 2:
                base = 12 + (f - 2) * 4
                mcp_deg = float(np.rad2deg(hs.jointAngles[base + 1]))
                pip_deg = float(np.rad2deg(hs.jointAngles[base + 2]))
                dip_deg = float(np.rad2deg(hs.jointAngles[base + 3]))
                assert not (mcp_deg > 65.0 and dip_deg < -1.0), f"{label} F{f} swan-neck"
                assert not (mcp_deg < -5.0 and pip_deg > 72.0), f"{label} F{f} claw-hand"
        for f_uc, m_uc in uc_targets:
            tip_y_mm = -hs.tipPositionsMm[f_uc - 1][1]
            assert tip_y_mm > -117.5, f"{label} F{f_uc} on {m_uc} did not enter upper corridor: y={tip_y_mm:.1f}mm"
            for nbr in (m_uc - 1, m_uc + 1):
                if is_black_key(nbr) and nbr not in target_midis:
                    xtalk = mid.keyDepthsMm[nbr - HAND_SIM_MIN_MIDI]
                    assert xtalk < 0.5, f"{label} F{f_uc} neighbor black {nbr} xtalk={xtalk:.2f}mm"
