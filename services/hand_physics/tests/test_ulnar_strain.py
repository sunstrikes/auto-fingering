"""Tests for optional ulnarProfile hashing and 3D MuJoCo ulnarStrain frame reporting."""

from __future__ import annotations

from app.protocol import (
    HAND_SIM_PROTOCOL_VERSION,
    HandSimRequest,
    HandSimUlnarProfile,
    HandSimUlnarSide,
    KeyContactInput,
    compute_key_contacts_hash,
)
from app.simulator import MuJoCoHandSimulator


def test_ulnar_profile_hash_invariance_and_separation() -> None:
    contacts = [
        KeyContactInput(hand="RH", finger=3, midi=65, startSec=0.0, endSec=0.35),
        KeyContactInput(hand="RH", finger=4, midi=69, startSec=0.0, endSec=0.35),
    ]
    base_hash = compute_key_contacts_hash(contacts)
    std_hash = compute_key_contacts_hash(
        contacts,
        HandSimUlnarProfile(
            LH=HandSimUlnarSide(flex34=1.0, flex45=1.0),
            RH=HandSimUlnarSide(flex34=1.0, flex45=1.0),
        ),
    )
    beg_hash = compute_key_contacts_hash(
        contacts,
        HandSimUlnarProfile(
            LH=HandSimUlnarSide(flex34=0.2, flex45=0.3),
            RH=HandSimUlnarSide(flex34=0.2, flex45=0.3),
        ),
    )
    assert std_hash == base_hash
    assert beg_hash != base_hash


def test_mujoco_simulator_reports_ulnar_strain_when_profile_active() -> None:
    sim = MuJoCoHandSimulator()
    contacts = [
        KeyContactInput(hand="RH", finger=3, midi=65, startSec=0.05, endSec=0.35),
        KeyContactInput(hand="RH", finger=4, midi=69, startSec=0.05, endSec=0.35),
    ]

    # Standard request (no ulnarProfile) omits ulnarStrain
    std_req = HandSimRequest(
        protocolVersion=HAND_SIM_PROTOCOL_VERSION,
        contactsHash=compute_key_contacts_hash(contacts),
        contacts=contacts,
        sampleRateHz=30.0,
        windowStartSec=0.0,
        windowEndSec=0.35,
    )
    std_resp = sim.simulate(std_req)
    assert all(fr.ulnarStrain is None for fr in std_resp.frames)

    # Beginner ulnarProfile reports elevated RH 3-4 strain on F4(3) + A4(4) (major 3rd = 2.0 wk)
    ulnar = HandSimUlnarProfile(
        LH=HandSimUlnarSide(flex34=0.2, flex45=0.3),
        RH=HandSimUlnarSide(flex34=0.2, flex45=0.3),
    )
    beg_req = HandSimRequest(
        protocolVersion=HAND_SIM_PROTOCOL_VERSION,
        contactsHash=compute_key_contacts_hash(contacts, ulnar),
        contacts=contacts,
        sampleRateHz=30.0,
        windowStartSec=0.0,
        windowEndSec=0.35,
        ulnarProfile=ulnar,
    )
    beg_resp = sim.simulate(beg_req)
    active_frames = [fr for fr in beg_resp.frames if 0.10 <= fr.timeSec <= 0.30]
    assert len(active_frames) > 0
    assert all(fr.ulnarStrain is not None for fr in active_frames)
    max_rh_34 = max(fr.ulnarStrain.RH[0] for fr in active_frames if fr.ulnarStrain is not None)
    assert max_rh_34 >= 0.45


def test_active_set_qp_ulnar_tendon_coupling_and_bitwise_standard_invariance() -> None:
    import numpy as np
    from app.controller import compute_ulnar_tendon_energy

    sim = MuJoCoHandSimulator()
    _, _, rig_index, ik = sim._ensure_loaded()

    # 1. Bitwise invariance: ulnar_flex=None vs (1.0, 1.0) on wide 3-4 major 3rd
    notes_rh = [(3, 65), (4, 69)]
    _, _, tgts_rh, _, hb_rh = ik.build_targets("RH", notes_rh)
    q_none = ik.solve_ik("RH", notes_rh, tgts_rh, has_black=hb_rh, max_iters=16)
    q_std = ik.solve_ik("RH", notes_rh, tgts_rh, has_black=hb_rh, max_iters=16, ulnar_flex=(1.0, 1.0))
    assert np.array_equal(q_none, q_std)
    assert compute_ulnar_tendon_energy(q_std, (1.0, 1.0)) == 0.0

    # 2. Abduction resistance: stiff beginner (flex34=0.0) reduces f4-f3 abduction splay & raises tendon energy
    q_beg = ik.solve_ik("RH", notes_rh, tgts_rh, has_black=hb_rh, max_iters=16, ulnar_flex=(0.0, 0.0))
    splay_std = float(q_std[20] - q_std[16])
    splay_beg = float(q_beg[20] - q_beg[16])
    assert splay_beg < splay_std - 0.05
    assert compute_ulnar_tendon_energy(q_beg, (0.0, 0.0)) > 0.03

    # Comfortable adjacent white keys F4(3)+G4(4) & natural B/W arch F#4(3)+G4(4) remain cleanly reachable
    rig_rh = rig_index.hands["RH"]
    import mujoco
    for notes_easy in ([(3, 65), (4, 67)], [(3, 66), (4, 67)]):
        _, _, tgts_easy, _, hb_easy = ik.build_targets("RH", notes_easy)
        q_easy = ik.solve_ik("RH", notes_easy, tgts_easy, has_black=hb_easy, max_iters=16, ulnar_flex=(0.0, 0.0))
        ik.d_ik.qpos[rig_rh.qpos_idx] = q_easy
        mujoco.mj_kinematics(ik.model, ik.d_ik)
        easy_err_mm = max(
            float(np.linalg.norm(ik.d_ik.site_xpos[rig_rh.tip_site_ids[f - 1]] - tgts_easy[f])) * 1000.0
            for f, _ in notes_easy
        )
        assert easy_err_mm < 1.5

    # Reverse B/W arch F4(3)+Ab4(4) incurs strictly higher 3D wrist twist, splay & tip error than natural F#4(3)+G4(4)
    _, _, tgts_awk, _, hb_awk = ik.build_targets("RH", [(3, 65), (4, 68)])
    q_awk = ik.solve_ik("RH", [(3, 65), (4, 68)], tgts_awk, has_black=hb_awk, max_iters=16, ulnar_flex=(0.0, 0.0))
    _, _, tgts_nat, _, hb_nat = ik.build_targets("RH", [(3, 66), (4, 67)])
    q_nat = ik.solve_ik("RH", [(3, 66), (4, 67)], tgts_nat, has_black=hb_nat, max_iters=16, ulnar_flex=(0.0, 0.0))
    ik.d_ik.qpos[rig_rh.qpos_idx] = q_awk
    mujoco.mj_kinematics(ik.model, ik.d_ik)
    err_awk = max(float(np.linalg.norm(ik.d_ik.site_xpos[rig_rh.tip_site_ids[f - 1]] - tgts_awk[f])) * 1000.0 for f in (3, 4))
    ik.d_ik.qpos[rig_rh.qpos_idx] = q_nat
    mujoco.mj_kinematics(ik.model, ik.d_ik)
    err_nat = max(float(np.linalg.norm(ik.d_ik.site_xpos[rig_rh.tip_site_ids[f - 1]] - tgts_nat[f])) * 1000.0 for f in (3, 4))
    wrot_awk = float(np.linalg.norm(q_awk[3:6] - rig_rh.ref_qpos[3:6]))
    wrot_nat = float(np.linalg.norm(q_nat[3:6] - rig_rh.ref_qpos[3:6]))
    assert err_awk > err_nat
    assert wrot_awk > wrot_nat + 0.01
    assert float(q_awk[20] - q_awk[16]) > float(q_nat[20] - q_nat[16]) + 0.10

    # Mirror symmetry for LH: 3(G3=55) + 4(Eb3=51) wide 3-4 stretch
    notes_lh = [(3, 55), (4, 51)]
    _, _, tgts_lh, _, hb_lh = ik.build_targets("LH", notes_lh)
    q_lh_std = ik.solve_ik("LH", notes_lh, tgts_lh, has_black=hb_lh, max_iters=16, ulnar_flex=(1.0, 1.0))
    q_lh_beg = ik.solve_ik("LH", notes_lh, tgts_lh, has_black=hb_lh, max_iters=16, ulnar_flex=(0.0, 0.0))
    assert float(q_lh_beg[20] - q_lh_beg[16]) < float(q_lh_std[20] - q_lh_std[16]) - 0.05
    assert compute_ulnar_tendon_energy(q_lh_beg, (0.0, 0.0)) > 0.03

    # 3. Asymmetric juncturae tendinum MCP extensor coupling:
    # Lifting finger 4 while finger 3 presses incurs stronger coupling drag than lifting 3 while 4 presses.
    _, _, tgts_f3, press_f3, hb3 = ik.build_targets("RH", [(3, 65)])
    q_f3_std = ik.solve_ik("RH", [(3, 65)], press_f3, has_black=hb3, max_iters=16, ulnar_flex=(1.0, 1.0))
    q_f3_beg = ik.solve_ik("RH", [(3, 65)], press_f3, has_black=hb3, max_iters=16, ulnar_flex=(0.0, 1.0))
    # Under flex34=0.0, inactive finger 4 cannot dorsally lift as far away from pressing finger 3
    mcp_sep_std = float(q_f3_std[17] - q_f3_std[21])
    mcp_sep_beg = float(q_f3_beg[17] - q_f3_beg[21])
    assert mcp_sep_beg < mcp_sep_std - 0.05

    # Compare symmetric energy: same MCP separation hurts more when 3 presses & 4 lifts than 4 presses & 3 lifts
    q_probe_3down = np.zeros(28, dtype=float)
    q_probe_3down[17] = 0.40
    q_probe_3down[21] = -0.35
    q_probe_4down = np.zeros(28, dtype=float)
    q_probe_4down[17] = -0.35
    q_probe_4down[21] = 0.40
    assert compute_ulnar_tendon_energy(q_probe_3down, (0.0, 1.0)) > compute_ulnar_tendon_energy(q_probe_4down, (0.0, 1.0))

    # 4. PIP anti-cheat: wrist stays above >=40mm and PIP does not hyper-curl past anatomical range
    assert float(q_beg[2]) >= 0.040 - 1e-4
    assert 0.0 <= float(q_beg[22]) <= 1.5
    assert 0.0 <= float(q_f3_beg[22]) <= 1.5
