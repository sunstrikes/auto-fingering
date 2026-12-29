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
