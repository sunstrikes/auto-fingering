"""Verification tests for single-source M-hand Blender/.glb/manifest/MJCF assets."""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path

import mujoco
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from app.protocol import (
    BASE_FINGER_LENGTH_MM,
    HAND_SIM_MAX_MIDI,
    HAND_SIM_MIN_MIDI,
    M_HAND_BONE_SUFFIXES,
    M_HAND_JOINT_NAMES,
    M_HAND_PAD_RADIUS_MM,
    METACARPAL_1_LENGTH_MM,
    REAL_WHITE_KEY_WIDTH_MM,
    WORLD_FRAME_MM,
    is_black_key,
    key_x_mm,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
BLEND_PATH = REPO_ROOT / "assets" / "hands" / "m-hand.blend"
ASSETS_README_PATH = REPO_ROOT / "assets" / "hands" / "README.md"
NOTICE_PATH = REPO_ROOT / "NOTICE"
LH_GLB_PATH = REPO_ROOT / "public" / "assets" / "hands" / "hand-left.glb"
RH_GLB_PATH = REPO_ROOT / "public" / "assets" / "hands" / "hand-right.glb"
MANIFEST_PATH = REPO_ROOT / "public" / "assets" / "hands" / "hand-manifest.json"
MJCF_PATH = REPO_ROOT / "services" / "hand_physics" / "assets" / "piano_hands_m.xml"


def _read_glb_json(path: Path) -> dict:
    with path.open("rb") as f:
        magic, _version, _length = struct.unpack("<III", f.read(12))
        assert magic == 0x46546C67
        chunk_len, chunk_type = struct.unpack("<II", f.read(8))
        assert chunk_type == 0x4E4F534A
        return json.loads(f.read(chunk_len).decode("utf-8"))


def _fk_glb_with_manifest(
    glb_path: Path,
    hand_manifest: dict,
    q_28: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Evaluate exact Three.js-compatible forward kinematics from .glb nodes + hand-manifest.json."""
    gltf = _read_glb_json(glb_path)
    nodes = {n["name"]: n for n in gltf["nodes"] if "name" in n}

    local_mats: dict[str, np.ndarray] = {}
    for bname, binfo in hand_manifest["bones"].items():
        node = nodes[bname]
        pos = np.array(node.get("translation", [0.0, 0.0, 0.0]), dtype=float)
        quat_xyzw = np.array(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=float)
        rot_rest = Rotation.from_quat(quat_xyzw).as_matrix()

        delta_rot = np.eye(3)
        for dof in sorted(binfo["dofs"], key=lambda d: d["composeOrder"]):
            val = float(q_28[dof["index"]])
            axis = np.array(dof["gltfAxis"], dtype=float)
            if dof["kind"] == "translation":
                pos = pos + (val - float(dof["refValueM"])) * axis
            else:
                delta_rot = delta_rot @ Rotation.from_rotvec(axis * val).as_matrix()

        mat = np.eye(4)
        mat[:3, :3] = rot_rest @ delta_rot
        mat[:3, 3] = pos
        local_mats[bname] = mat

    world_gl: dict[str, np.ndarray] = {}

    def get_world(bname: str) -> np.ndarray:
        if bname not in world_gl:
            parent = hand_manifest["bones"][bname]["parent"]
            world_gl[bname] = local_mats[bname] if parent is None else (get_world(parent) @ local_mats[bname])
        return world_gl[bname]

    # Convert glTF Y-up (x, y, z) -> MuJoCo Z-up (x, -z, y)
    bones_mj: dict[str, np.ndarray] = {}
    for bname in hand_manifest["bones"]:
        p_gl = get_world(bname)[:3, 3]
        bones_mj[bname] = np.array([p_gl[0], -p_gl[2], p_gl[1]], dtype=float)

    sites_mj: dict[str, np.ndarray] = {}
    for skey in ("tip", "distal"):
        for sdata in hand_manifest["sites"][skey].values():
            mg = get_world(sdata["bone"])
            p_gl = (mg @ np.array([*sdata["localPosBoneM"], 1.0], dtype=float))[:3]
            sites_mj[sdata["mjcfSite"]] = np.array([p_gl[0], -p_gl[2], p_gl[1]], dtype=float)

    return bones_mj, sites_mj


def _measure_bone_lengths_m(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    lengths: dict[str, float] = {}
    for prefix in ("lh", "rh"):
        mc = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_f1_mc")]
        pp1 = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_f1_pp")]
        dp1 = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_f1_dp")]
        tip1 = data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_f1_tip")]
        lengths[f"{prefix}_f1_mc"] = float(np.linalg.norm(pp1 - mc))
        lengths[f"{prefix}_f1_pp"] = float(np.linalg.norm(dp1 - pp1))
        lengths[f"{prefix}_f1_dp"] = float(np.linalg.norm(tip1 - dp1))

        for f in (2, 3, 4, 5):
            pp = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_f{f}_pp")]
            mp = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_f{f}_mp")]
            dp = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_f{f}_dp")]
            tip = data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_f{f}_tip")]
            lengths[f"{prefix}_f{f}_pp"] = float(np.linalg.norm(mp - pp))
            lengths[f"{prefix}_f{f}_mp"] = float(np.linalg.norm(dp - mp))
            lengths[f"{prefix}_f{f}_dp"] = float(np.linalg.norm(tip - dp))
    return lengths


@pytest.fixture(scope="module")
def assets():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
    data = mujoco.MjData(model)
    return manifest, model, data


def test_blend_provenance_and_deliverable_files():
    assert BLEND_PATH.exists(), "Missing assets/hands/m-hand.blend"
    assert BLEND_PATH.stat().st_size < 5 * 1024 * 1024, "m-hand.blend must remain compact (< 5 MB)"
    assert ASSETS_README_PATH.exists()
    assert LH_GLB_PATH.exists() and RH_GLB_PATH.exists()
    assert MANIFEST_PATH.exists() and MJCF_PATH.exists()

    notice_text = NOTICE_PATH.read_text(encoding="utf-8")
    assert "Apache-2.0" in notice_text
    assert "m-hand.blend" in notice_text
    assert "MANO" in notice_text and "SMPL-X" in notice_text
    # Ensure zero banned em/en/double-hyphen dashes in added Blender/hand asset sections
    hand_section = notice_text[notice_text.index("3D Hand and Piano Assets") :]
    assert not re.search(r"—|–| -- ", hand_section)
    readme_text = ASSETS_README_PATH.read_text(encoding="utf-8")
    assert not re.search(r"—|–| -- ", readme_text)


def test_glb_isolation_attributes_and_manifest_contract(assets):
    manifest, _model, _data = assets
    assert manifest["version"] == 1
    assert manifest["handModel"] == "M"
    assert tuple(manifest["jointNames"]) == M_HAND_JOINT_NAMES
    assert tuple(manifest["boneSuffixes"]) == M_HAND_BONE_SUFFIXES

    # Verify M-hand proportions match protocol.ts
    assert manifest["proportionsMm"]["metacarpal1LengthMm"] == pytest.approx(METACARPAL_1_LENGTH_MM, abs=1e-6)
    for f in range(1, 6):
        assert manifest["proportionsMm"]["baseFingerLengthMm"][str(f)] == pytest.approx(
            BASE_FINGER_LENGTH_MM[f], abs=1e-6
        )
        assert manifest["proportionsMm"]["padRadiusMm"][str(f)] == pytest.approx(
            M_HAND_PAD_RADIUS_MM[f], abs=1e-6
        )

    for hand, glb_path, prefix, other_prefix in (
        ("LH", LH_GLB_PATH, "lh_", "rh_"),
        ("RH", RH_GLB_PATH, "rh_", "lh_"),
    ):
        scene = trimesh.load(str(glb_path))
        assert len(scene.geometry) == 1
        gltf = _read_glb_json(glb_path)
        node_names = [n["name"] for n in gltf["nodes"] if "name" in n]
        assert not any(n.startswith(other_prefix) for n in node_names)
        assert not any(n.startswith("key_") or n in ("Fallboard", "Keybed") for n in node_names)
        for suffix in M_HAND_BONE_SUFFIXES:
            assert f"{prefix}{suffix}" in node_names

        attrs = gltf["meshes"][0]["primitives"][0]["attributes"]
        for req_attr in ("POSITION", "NORMAL", "TEXCOORD_0", "COLOR_0", "JOINTS_0", "WEIGHTS_0"):
            assert req_attr in attrs

        h_man = manifest["hands"][hand]
        assert tuple(d["name"] for d in h_man["dofs"]) == M_HAND_JOINT_NAMES


def test_glb_and_mjcf_rest_and_posed_alignment_within_half_mm(assets):
    manifest, model, data = assets

    test_poses = [
        ("rest", None, None),
        (
            "chord_pronation_arch",
            np.array([
                0.38, 0.21, 0.048, 0.28, 0.22, -0.18, 0.20, 0.28,
                -0.42, 0.50, 0.35, 0.45,
                -0.15, 0.42, 0.78, 0.45,
                0.02, 0.48, 0.85, 0.50,
                0.14, 0.52, 0.90, 0.55,
                0.26, 0.58, 0.96, 0.62,
            ]),
            np.array([
                0.72, 0.19, 0.050, -0.25, -0.15, 0.22, 0.16, 0.25,
                0.38, 0.58, 0.32, 0.42,
                0.18, 0.38, 0.68, 0.40,
                -0.04, 0.44, 0.78, 0.48,
                0.10, 0.48, 0.84, 0.52,
                0.22, 0.52, 0.92, 0.58,
            ]),
        ),
        (
            "thumb_under_reach",
            np.array([
                0.46, 0.18, 0.044, 0.40, 0.30, 0.15, 0.12, 0.18,
                -0.85, 0.72, 0.55, 0.65,
                0.10, 0.25, 0.50, 0.35,
                0.00, 0.30, 0.55, 0.40,
                -0.05, 0.35, 0.60, 0.42,
                0.12, 0.40, 0.65, 0.45,
            ]),
            np.array([
                0.60, 0.17, 0.044, 0.42, 0.28, -0.15, 0.14, 0.22,
                -0.80, 0.68, 0.50, 0.60,
                0.12, 0.26, 0.48, 0.32,
                0.00, 0.32, 0.54, 0.38,
                0.06, 0.38, 0.62, 0.44,
                0.18, 0.44, 0.70, 0.48,
            ]),
        ),
    ]

    max_err_mm = 0.0
    for label, q_lh_raw, q_rh_raw in test_poses:
        mujoco.mj_resetData(model, data)
        q_lh = (
            np.array([d["refValueM"] for d in manifest["hands"]["LH"]["dofs"]], dtype=float)
            if q_lh_raw is None
            else q_lh_raw
        )
        q_rh = (
            np.array([d["refValueM"] for d in manifest["hands"]["RH"]["dofs"]], dtype=float)
            if q_rh_raw is None
            else q_rh_raw
        )

        for hand_key, q_vec in (("LH", q_lh), ("RH", q_rh)):
            for i, dof in enumerate(manifest["hands"][hand_key]["dofs"]):
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, dof["mjcfJoint"])
                data.qpos[model.jnt_qposadr[jid]] = float(q_vec[i])
        mujoco.mj_forward(model, data)

        for hand_key, glb_path, q_vec in (("LH", LH_GLB_PATH, q_lh), ("RH", RH_GLB_PATH, q_rh)):
            bones_fk, sites_fk = _fk_glb_with_manifest(glb_path, manifest["hands"][hand_key], q_vec)
            for bname, pos_fk in bones_fk.items():
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
                err_mm = float(np.linalg.norm(pos_fk - data.xpos[bid]) * 1000.0)
                max_err_mm = max(max_err_mm, err_mm)
                assert err_mm <= 0.5, f"{label} {bname} err={err_mm:.4f} mm"
            for sname, pos_fk in sites_fk.items():
                sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname)
                err_mm = float(np.linalg.norm(pos_fk - data.site_xpos[sid]) * 1000.0)
                max_err_mm = max(max_err_mm, err_mm)
                assert err_mm <= 0.5, f"{label} {sname} err={err_mm:.4f} mm"

    assert max_err_mm <= 0.05

    # Verify anatomical M-hand bone lengths in MJCF match protocol.ts to <= 0.01 mm
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    lengths = _measure_bone_lengths_m(model, data)
    for prefix in ("lh", "rh"):
        assert lengths[f"{prefix}_f1_mc"] * 1000.0 == pytest.approx(METACARPAL_1_LENGTH_MM, abs=0.01)
        assert (lengths[f"{prefix}_f1_pp"] + lengths[f"{prefix}_f1_dp"]) * 1000.0 == pytest.approx(
            BASE_FINGER_LENGTH_MM[1], abs=0.01
        )
        for f in (2, 3, 4, 5):
            total_mm = (
                lengths[f"{prefix}_f{f}_pp"] + lengths[f"{prefix}_f{f}_mp"] + lengths[f"{prefix}_f{f}_dp"]
            ) * 1000.0
            assert total_mm == pytest.approx(BASE_FINGER_LENGTH_MM[f], abs=0.01)


def test_1s_gravity_simulation_limits_and_bone_length_invariance(assets):
    manifest, model, data = assets
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    l0 = _measure_bone_lengths_m(model, data)

    # 1. Passive unactuated gravity simulation (ctrl = 0 for 1.0 s = 500 steps)
    max_hand_viol = 0.0
    max_drift_mm = 0.0
    for _ in range(500):
        mujoco.mj_step(model, data)
        for hand_key in ("LH", "RH"):
            for dof in manifest["hands"][hand_key]["dofs"]:
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, dof["mjcfJoint"])
                q = float(data.qpos[model.jnt_qposadr[jid]])
                lo, hi = model.jnt_range[jid]
                max_hand_viol = max(max_hand_viol, lo - q, q - hi)
        l_now = _measure_bone_lengths_m(model, data)
        for k, v0 in l0.items():
            max_drift_mm = max(max_drift_mm, abs(l_now[k] - v0) * 1000.0)

    assert max_hand_viol <= 0.005, f"Hand joint exceeded limits by {max_hand_viol} under gravity impact"
    assert max_drift_mm < 1e-4, f"Bone length drifted by {max_drift_mm} mm"

    # Settled hand joints at t=1s must sit cleanly within limits
    for hand_key in ("LH", "RH"):
        for dof in manifest["hands"][hand_key]["dofs"]:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, dof["mjcfJoint"])
            q = float(data.qpos[model.jnt_qposadr[jid]])
            lo, hi = model.jnt_range[jid]
            assert lo - 5e-4 <= q <= hi + 5e-4

    # 2. Gravity-compensated PD hold at rest hover for 1.0 s
    mujoco.mj_resetData(model, data)
    q0 = model.qpos0.copy()
    all_dofs = manifest["hands"]["LH"]["dofs"] + manifest["hands"]["RH"]["dofs"]
    for _ in range(500):
        for act_idx, dof in enumerate(all_dofs):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, dof["mjcfJoint"])
            qadr = model.jnt_qposadr[jid]
            dadr = model.jnt_dofadr[jid]
            kp = dof["defaultPdGains"]["kp"]
            kd = dof["defaultPdGains"]["kd"]
            data.ctrl[act_idx] = data.qfrc_bias[dadr] + kp * (q0[qadr] - data.qpos[qadr]) - kd * data.qvel[dadr]
        mujoco.mj_step(model, data)
        l_now = _measure_bone_lengths_m(model, data)
        for k, v0 in l0.items():
            assert abs(l_now[k] - v0) * 1000.0 < 1e-4
    for hand_key in ("LH", "RH"):
        for dof in manifest["hands"][hand_key]["dofs"]:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, dof["mjcfJoint"])
            q = float(data.qpos[model.jnt_qposadr[jid]])
            lo, hi = model.jnt_range[jid]
            assert lo - 1e-4 <= q <= hi + 1e-4


def test_keys_geometry_rest_heights_pitch_and_zero_initial_interpenetration(assets):
    manifest, model, data = assets
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    # Zero initial contacts across all 88 keys, fallboard, keybed, and both hands
    assert data.ncon == 0

    white_xs: list[float] = []
    white_boxes: list[tuple[int, float, float, float, float]] = []
    black_boxes: list[tuple[int, float, float, float, float]] = []
    fallboard_rear_y = -WORLD_FRAME_MM.fallboard_rear_y_mm / 1000.0

    for midi in range(HAND_SIM_MIN_MIDI, HAND_SIM_MAX_MIDI + 1):
        black = is_black_key(midi)
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"key_{midi}_front")
        site_pos = data.site_xpos[sid]
        expected_x_m = key_x_mm(midi) / 1000.0
        assert site_pos[0] == pytest.approx(expected_x_m, abs=1e-4)

        expected_top_z_m = (WORLD_FRAME_MM.black_key_top_z_mm if black else WORLD_FRAME_MM.white_key_top_z_mm) / 1000.0
        assert site_pos[2] == pytest.approx(expected_top_z_m, abs=1e-6)

        expected_y_m = -(
            WORLD_FRAME_MM.black_key_front_y_mm if black else WORLD_FRAME_MM.white_key_front_y_mm
        ) / 1000.0
        assert site_pos[1] == pytest.approx(expected_y_m, abs=1e-5)

        if black:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"key_{midi}_geom")
            gx, gy, gz = data.geom_xpos[gid]
            if int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                mesh_id = int(model.geom_dataid[gid])
                v_adr = int(model.mesh_vertadr[mesh_id])
                v_num = int(model.mesh_vertnum[mesh_id])
                assert v_num == 8, f"Expected 8-vertex tapered frustum for key_{midi}, got {v_num}"
                verts_l = model.mesh_vert[v_adr : v_adr + v_num]
                rot = data.geom_xmat[gid].reshape(3, 3)
                verts_w = verts_l @ rot.T + np.array([gx, gy, gz], dtype=float)
                x0, x1 = float(np.min(verts_w[:, 0])), float(np.max(verts_w[:, 0]))
                y0, y1 = float(np.min(verts_w[:, 1])), float(np.max(verts_w[:, 1]))
                top_z = float(np.max(verts_w[:, 2]))
                bot_z = float(np.min(verts_w[:, 2]))
                assert top_z == pytest.approx(0.012, abs=1e-6)
                assert bot_z == pytest.approx(0.0, abs=1e-6)
                top_verts = verts_w[verts_w[:, 2] > 0.006]
                bot_verts = verts_w[verts_w[:, 2] < 0.006]
                assert float(np.max(bot_verts[:, 0]) - np.min(bot_verts[:, 0])) == pytest.approx(0.0138, abs=1e-5)
                assert float(np.max(top_verts[:, 0]) - np.min(top_verts[:, 0])) == pytest.approx(0.0106, abs=1e-5)
                assert float(np.min(top_verts[:, 1]) - np.min(bot_verts[:, 1])) == pytest.approx(0.006, abs=1e-5)
                black_boxes.append((midi, x0, x1, y0, y1))
            else:
                hx, hy, hz = model.geom_size[gid]
                black_boxes.append((midi, gx - hx, gx + hx, gy - hy, gy + hy))
                assert gz + hz == pytest.approx(0.012, abs=1e-6)
        else:
            white_xs.append(float(site_pos[0]))
            gf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"key_{midi}_front_geom")
            gr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"key_{midi}_rear_geom")
            for gid in (gf, gr):
                gx, gy, gz = data.geom_xpos[gid]
                hx, hy, hz = model.geom_size[gid]
                white_boxes.append((midi, gx - hx, gx + hx, gy - hy, gy + hy))
                assert gz + hz == pytest.approx(0.0, abs=1e-6)

        # Check key top stays below fallboard bottom (z = +16 mm) so zero key-fallboard collision
        fb_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fallboard")
        fb_bottom_z = data.geom_xpos[fb_gid][2] - model.geom_size[fb_gid][2]
        assert expected_top_z_m < fb_bottom_z - 0.002
        assert fallboard_rear_y == pytest.approx(data.geom_xpos[fb_gid][1] - model.geom_size[fb_gid][1], abs=1e-6)

    # White key pitch = 23.5 mm across all 52 white keys
    assert len(white_xs) == 52
    diffs_mm = np.diff(white_xs) * 1000.0
    assert np.allclose(diffs_mm, REAL_WHITE_KEY_WIDTH_MM, atol=1e-3)

    # Verify pairwise XY non-intersection across all 88 key geoms
    for i in range(len(white_boxes)):
        m1, x0a, x1a, y0a, y1a = white_boxes[i]
        for j in range(i + 1, len(white_boxes)):
            m2, x0b, x1b, y0b, y1b = white_boxes[j]
            if m1 == m2:
                continue
            overlap_x = min(x1a, x1b) - max(x0a, x0b)
            overlap_y = min(y1a, y1b) - max(y0a, y0b)
            assert overlap_x <= 0.0 or overlap_y <= 0.0, f"White-white overlap {m1} vs {m2}"
        for m_blk, x0b, x1b, y0b, y1b in black_boxes:
            overlap_x = min(x1a, x1b) - max(x0a, x0b)
            overlap_y = min(y1a, y1b) - max(y0a, y0b)
            assert overlap_x <= 0.0 or overlap_y <= 0.0, f"White-black overlap {m1} vs {m_blk}"


@pytest.mark.parametrize(
    ("midi", "expected_travel_mm"),
    [
        (21, 10.0),   # A0 white
        (60, 10.0),   # C4 white
        (61, 8.0),    # C#4 black
        (64, 10.0),   # E4 white
        (82, 8.0),    # Bb5 black
        (108, 10.0),  # C8 white
    ],
)
def test_key_press_and_spring_return(assets, midi: int, expected_travel_mm: float):
    manifest, model, data = assets
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    q0 = model.qpos0.copy()
    all_dofs = manifest["hands"]["LH"]["dofs"] + manifest["hands"]["RH"]["dofs"]

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"key_{midi}")
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"key_{midi}_front")
    z0 = float(data.site_xpos[sid][2])

    def step_hold(force_down_n: float) -> None:
        data.qfrc_applied[:] = 0.0
        for act_idx, dof in enumerate(all_dofs):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, dof["mjcfJoint"])
            qadr = model.jnt_qposadr[jid]
            dadr = model.jnt_dofadr[jid]
            data.ctrl[act_idx] = (
                data.qfrc_bias[dadr]
                + dof["defaultPdGains"]["kp"] * (q0[qadr] - data.qpos[qadr])
                - dof["defaultPdGains"]["kd"] * data.qvel[dadr]
            )
        if force_down_n != 0.0:
            mujoco.mj_applyFT(
                model,
                data,
                np.array([0.0, 0.0, -force_down_n]),
                np.zeros(3),
                data.site_xpos[sid],
                bid,
                data.qfrc_applied,
            )
        mujoco.mj_step(model, data)

    for _ in range(150):
        step_hold(1.2)
    depressed_mm = (z0 - float(data.site_xpos[sid][2])) * 1000.0
    assert depressed_mm == pytest.approx(expected_travel_mm, abs=0.25)

    for _ in range(250):
        step_hold(0.0)
    residual_mm = abs(z0 - float(data.site_xpos[sid][2])) * 1000.0
    assert residual_mm < 0.1


def test_real_fingerpad_contact_depresses_c4_without_neighbor_cross_talk(assets):
    manifest, model, data = assets
    mujoco.mj_resetData(model, data)
    rh_dofs = manifest["hands"]["RH"]["dofs"]
    all_dofs = manifest["hands"]["LH"]["dofs"] + rh_dofs

    def run_rh_targets(targets: dict[str, float], steps: int) -> None:
        q_t = model.qpos0.copy()
        for dof in rh_dofs:
            if dof["name"] in targets:
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, dof["mjcfJoint"])
                q_t[model.jnt_qposadr[jid]] = targets[dof["name"]]
        for _ in range(steps):
            for act_idx, dof in enumerate(all_dofs):
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, dof["mjcfJoint"])
                qadr = model.jnt_qposadr[jid]
                dadr = model.jnt_dofadr[jid]
                data.ctrl[act_idx] = (
                    data.qfrc_bias[dadr]
                    + dof["defaultPdGains"]["kp"] * (q_t[qadr] - data.qpos[qadr])
                    - dof["defaultPdGains"]["kd"] * data.qvel[dadr]
                )
            mujoco.mj_step(model, data)

    run_rh_targets(
        {"wrist_tx": 0.57425, "wrist_ty": 0.262, "wrist_tz": 0.055, "f2_mcp_flex": 0.35, "f2_pip_flex": 0.55, "f2_dip_flex": 0.35},
        200,
    )
    run_rh_targets(
        {"wrist_tx": 0.57425, "wrist_ty": 0.262, "wrist_tz": 0.025, "f2_mcp_flex": 0.55, "f2_pip_flex": 0.55, "f2_dip_flex": 0.35},
        250,
    )

    def key_depth_mm(midi: int) -> float:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"key_{midi}_hinge")
        lever = 0.135 if is_black_key(midi) else 0.175
        return float(lever * math.sin(float(data.qpos[model.jnt_qposadr[jid]])) * 1000.0)

    assert key_depth_mm(60) >= 8.0
    assert abs(key_depth_mm(59)) < 0.2
    assert abs(key_depth_mm(61)) < 0.2
    assert abs(key_depth_mm(62)) < 0.2

    run_rh_targets(
        {"wrist_tx": 0.57425, "wrist_ty": 0.262, "wrist_tz": 0.055, "f2_mcp_flex": 0.0, "f2_pip_flex": 0.2, "f2_dip_flex": 0.1},
        250,
    )
    assert abs(key_depth_mm(60)) < 0.1


@pytest.mark.parametrize(
    ("midi", "finger", "nbr_blacks"),
    [
        (62, 2, (61, 63)),  # D4 between C#4 and D#4 with F2
        (67, 3, (66, 68)),  # G4 between F#4 and G#4 with F3 (widest fingerpad in narrowest canyon)
        (69, 4, (68, 70)),  # A4 between G#4 and A#4 with F4
    ],
)
def test_upper_corridor_tapered_black_keys_depress_d_g_a_without_cross_talk(
    assets, midi: int, finger: int, nbr_blacks: tuple[int, int]
):
    """Verify tapered convex-frustum black keys + anisotropic phalanges allow F2/F3/F4 to depress
    D4, G4, and A4 in the upper corridor (y > -110mm) to >= 8.0mm with < 0.5mm black-key cross-talk."""
    manifest, model, data = assets
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    rh_dofs = manifest["hands"]["RH"]["dofs"]
    all_dofs = manifest["hands"]["LH"]["dofs"] + rh_dofs

    # Exact center of rear_geom for the target white key
    rgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"key_{midi}_rear_geom")
    rear_cx = float(data.geom_xpos[rgid][0])

    # Place RH finger directly above the upper corridor (y ~ -102mm) aligned straight along +Y
    tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"rh_f{finger}_tip")
    q_pose = model.qpos0.copy()
    # Set natural arched finger posture on target finger; lift non-target fingers cleanly
    for f in (2, 3, 4, 5):
        j_mcp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"rh_f{f}_mcp_flex")
        j_pip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"rh_f{f}_pip_flex")
        j_dip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"rh_f{f}_dip_flex")
        if f == finger:
            q_pose[model.jnt_qposadr[j_mcp]] = 0.42
            q_pose[model.jnt_qposadr[j_pip]] = 0.72
            q_pose[model.jnt_qposadr[j_dip]] = 0.45
        else:
            q_pose[model.jnt_qposadr[j_mcp]] = -0.45
            q_pose[model.jnt_qposadr[j_pip]] = 0.55
            q_pose[model.jnt_qposadr[j_dip]] = 0.30
    j_t1_abd = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rh_f1_cmc_abd")
    j_t1_flx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rh_f1_cmc_flex")
    q_pose[model.jnt_qposadr[j_t1_abd]] = -0.30
    q_pose[model.jnt_qposadr[j_t1_flx]] = -0.35

    # Solve wrist_tx, wrist_ty, wrist_tz analytically from FK offset at this fixed finger posture
    data.qpos[:] = q_pose
    mujoco.mj_kinematics(model, data)
    tip0 = data.site_xpos[tip_sid].copy()
    j_tx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rh_wrist_tx")
    j_ty = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rh_wrist_ty")
    j_tz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rh_wrist_tz")
    pad_r = M_HAND_PAD_RADIUS_MM[finger] / 1000.0
    target_y = -0.102  # firmly inside upper corridor (> -0.110m)

    dx = rear_cx - float(tip0[0])
    dy_mj = target_y - float(tip0[1])  # wrist_ty axis is -Y
    q_hover = q_pose.copy()
    q_hover[model.jnt_qposadr[j_tx]] += dx
    q_hover[model.jnt_qposadr[j_ty]] -= dy_mj
    q_hover[model.jnt_qposadr[j_tz]] += (0.024 + pad_r) - float(tip0[2])

    # Compute exact depressed key height at target_y (lever = 175mm, hinge = +16.375mm)
    lever_ratio = (0.016375 - target_y) / 0.175
    z_bottom = -0.010 * lever_ratio + pad_r - 0.008  # overdrive to depress against key spring
    q_press = q_hover.copy()
    q_press[model.jnt_qposadr[j_tz]] += z_bottom - (0.024 + pad_r)

    def run_to(q_t: np.ndarray, steps: int) -> None:
        for _ in range(steps):
            for act_idx, dof in enumerate(all_dofs):
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, dof["mjcfJoint"])
                qadr = model.jnt_qposadr[jid]
                dadr = model.jnt_dofadr[jid]
                kp = dof["defaultPdGains"]["kp"] * (20.0 if dof["index"] < 3 else 2.5)
                kd = dof["defaultPdGains"]["kd"] * (5.0 if dof["index"] < 3 else 0.7)
                data.ctrl[act_idx] = (
                    data.qfrc_bias[dadr]
                    + kp * (q_t[qadr] - data.qpos[qadr])
                    - kd * data.qvel[dadr]
                )
            mujoco.mj_step(model, data)

    mujoco.mj_resetData(model, data)
    data.qpos[:] = q_hover
    mujoco.mj_forward(model, data)
    run_to(q_hover, 100)
    run_to(q_press, 260)

    tip_final_y = float(data.site_xpos[tip_sid][1])
    assert tip_final_y > -0.110, f"Expected tip in upper corridor (> -110mm), got {tip_final_y*1000:.1f}mm"

    def key_depth_mm(m: int) -> float:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"key_{m}_hinge")
        lever = 0.135 if is_black_key(m) else 0.175
        return float(lever * math.sin(float(data.qpos[model.jnt_qposadr[jid]])) * 1000.0)

    assert key_depth_mm(midi) >= 8.0, f"midi={midi} F{finger} upper corridor depth={key_depth_mm(midi):.2f}mm < 8.0mm"
    for nb in nbr_blacks:
        assert abs(key_depth_mm(nb)) < 0.5, (
            f"midi={midi} F{finger} caused black neighbor {nb} cross-talk={key_depth_mm(nb):.2f}mm >= 0.5mm"
        )
