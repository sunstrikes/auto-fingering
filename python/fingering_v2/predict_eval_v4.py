"""V4 Ensemble Inference, Hybrid Chord-Lattice + Held-BP Decoder, & Potential Export.

Supports pure V4 ensembles and mixed V4 + legacy V2.9/V3.1 ensembles, exporting the
exact JSON format consumed by `scripts/fingering/v2/eval_v2.mjs` and the TS solver.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

V2_PY_DIR = Path(__file__).resolve().parent
if str(V2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(V2_PY_DIR))

from build_v4_cache import extract_held_edges  # noqa: E402
from chord_lattice import decode_slice_lattice_np  # noqa: E402
from chord_lattice_2nd import decode_slice_lattice_2nd_np  # noqa: E402
from crf import (  # noqa: E402
    crf_25_marginals_np,
    crf_25_transition_matrices_np,
    crf_25_viterbi_np,
    crf_125_marginals_np,
    crf_125_transition_matrices_np,
    crf_125_viterbi_np,
    crf_bethe_mi_np,
    lift_25_to_125_np,
)
from crf_np import apply_motif_pooling_np, to_pmi_matrix_np  # noqa: E402
from features import F_DIM, SEM_METER_KEY_IDX, SEM_SLUR_VOICE_IDX, encode_sequence  # noqa: E402
from models.dual_hand_physics_refiner import (  # noqa: E402
    DualHandPhysicsRefiner,
    compute_stage2_physics_trajectory_features,
)
from models.heads import compute_pair_rel_features  # noqa: E402
from models.slice_argi import encode_other_hand_slices  # noqa: E402
from models.v4_architectures import V4FingeringBase, build_v4_model  # noqa: E402
from train import load_checkpoint_model, predict_full_sequence  # noqa: E402
from train_v4 import HEALTHY_GPUS, _rebuild_voice_edges_with_ids, _sem_cols_for_mode, predict_v4_sequence  # noqa: E402


def load_v4_or_legacy(path: Path, device: torch.device) -> tuple[torch.nn.Module, dict, bool]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if str(ckpt.get("version", "")).startswith("v4"):
        cfg = ckpt["config"]
        m = build_v4_model(
            arch=cfg["arch"],
            in_dim=cfg.get("in_dim", 240),
            d_model=cfg["d_model"],
            d_slice=cfg.get("d_slice", 256),
            n_layers=cfg["n_layers"],
            n_heads=cfg["n_heads"],
            dropout=cfg.get("dropout", 0.35),
            drop_path=cfg.get("drop_path", 0.08),
            local_window=cfg.get("local_window", 64),
            crf_order=cfg.get("crf_order", 2),
            use_physics=cfg.get("use_physics", True),
            use_style_film=cfg.get("use_style_film", True),
            use_hand_role=cfg.get("disentangle_hand_role", True),
            use_wrist_aux=cfg.get("use_wrist_aux", True),
            use_slice_lattice=cfg.get("use_slice_lattice", True),
            same_slice_barrier=cfg.get("same_slice_barrier", 0.0),
            use_trigram_physics=cfg.get("use_trigram_physics", False),
            use_chord_trigram=cfg.get("use_chord_trigram", False),
            use_wrist_feedback=cfg.get("use_wrist_feedback", False),
            use_slice_argi=cfg.get("use_slice_argi", False),
            use_anatomy_film=cfg.get("use_anatomy_film", False),
            use_ulnar_trigram=cfg.get("use_ulnar_trigram", False),
            atlas_version=cfg.get("atlas_version", "v1"),
            use_slice_lattice_2nd=cfg.get("use_slice_lattice_2nd", False),
            use_hand_frame_gate=cfg.get("use_hand_frame_gate", False),
            num_modes=cfg.get("num_modes", 1),
        ).to(device)
        missing, unexpected = m.load_state_dict(ckpt["state_dict"], strict=False)
        bad_missing = [k for k in missing if not k.startswith("physics_engine.")]
        bad_unexp = [k for k in unexpected if not k.startswith("physics_engine.")]
        if bad_missing or bad_unexp:
            raise RuntimeError(f"State dict mismatch for {path}: missing={bad_missing}, unexpected={bad_unexp}")
        m.eval()
        return m, ckpt, True
    m, ckpt = load_checkpoint_model(path, device)
    return m, ckpt, False


def _score_v4_edges(
    model: V4FingeringBase,
    head: torch.nn.Module,
    h_t: torch.Tensor,
    bpos: torch.Tensor,
    bmid: torch.Tensor,
    bt: torch.Tensor,
    bdur: torch.Tensor,
    black_t: torch.Tensor,
    eu_np: np.ndarray,
    ev_np: np.ndarray,
    is_same_sl: bool,
    is_held: bool,
    device: torch.device,
    anatomy_vec: torch.Tensor | None = None,
) -> np.ndarray:
    if len(eu_np) == 0:
        return np.zeros((0, 25), dtype=np.float64)
    eu = torch.from_numpy(eu_np.astype(np.int64, copy=False)).to(device)
    ev = torch.from_numpy(ev_np.astype(np.int64, copy=False)).to(device)
    rel = compute_pair_rel_features(
        bpos[eu], bpos[ev], bmid[eu], bmid[ev], bt[eu], bt[ev], black_t[eu], black_t[ev], dur_u=bdur[eu]
    )
    phi_e = None
    if model.physics_engine is not None and model.use_physics:
        sm = torch.full((len(eu),), 1.0 if is_same_sl else 0.0, device=device)
        hm = torch.full((len(eu),), 1.0 if is_held else 0.0, device=device)
        phi_e = model.physics_engine.compute_pair_physics(
            bpos[eu], bpos[ev], bmid[eu], bmid[ev], black_t[eu], black_t[ev], bt[eu], bt[ev],
            dur_u=bdur[eu], same_slice_mask=sm, held_overlap_mask=hm,
            anatomy_vec=anatomy_vec,
        )
    lg = head(h_t[eu], h_t[ev], rel, phi_phys=phi_e).float().cpu().numpy()
    return lg.astype(np.float64)


def _held_mean_field_refine(
    log_q: np.ndarray,
    held_u: np.ndarray,
    held_v: np.ndarray,
    held_pmi: np.ndarray,
    midis: np.ndarray,
    anchors: np.ndarray | None = None,
    alpha: float = 0.35,
    n_iters: int = 2,
) -> np.ndarray:
    """Apply damped mean-field belief updates over multi-slice held-overlap edges."""
    if alpha <= 0.0 or len(held_u) == 0:
        return log_q
    lq = log_q.astype(np.float64).copy()
    mats = held_pmi.astype(np.float64).reshape(-1, 5, 5)
    # Reinforce physical non-steal on different-pitch held edges softly
    diff_pitch = midis[held_u] != midis[held_v]
    for _ in range(n_iters):
        p = np.exp(lq - lq.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        delta = np.zeros_like(lq)
        for i in range(len(held_u)):
            u, v = int(held_u[i]), int(held_v[i])
            mat = mats[i]
            # Message from u -> v and v -> u
            delta[v] += p[u] @ mat
            delta[u] += mat @ p[v]
            if diff_pitch[i]:
                # Mild soft penalty against stealing a confidently held finger
                delta[v] -= 0.35 * p[u]
        lq = log_q.astype(np.float64) + alpha * np.clip(delta, -4.0, 4.0)
        if anchors is not None:
            for t, a in enumerate(anchors):
                if 1 <= a <= 5:
                    lq[t] = -10.0
                    lq[t, int(a) - 1] = 0.0
        m = lq.max(axis=1, keepdims=True)
        lq = lq - (m + np.log(np.exp(lq - m).sum(axis=1, keepdims=True)))
    return lq.astype(np.float32)


def load_stage2_refiner(path: Path, device: torch.device) -> tuple[DualHandPhysicsRefiner, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    m = DualHandPhysicsRefiner(
        in_dim=int(cfg.get("in_dim", F_DIM)),
        d_model=int(cfg["d_model"]),
        n_layers=int(cfg["n_layers"]),
        n_heads=int(cfg["n_heads"]),
        dropout=float(cfg.get("dropout", 0.35)),
        crf_order=int(cfg.get("crf_order", 2)),
        use_physics=bool(cfg.get("use_physics", True)),
        atlas_version=str(cfg.get("atlas_version", "v1")),
        use_anatomy_film=bool(cfg.get("use_anatomy_film", False)),
    ).to(device)
    missing, unexpected = m.load_state_dict(ckpt["state_dict"], strict=False)
    bad_missing = [k for k in missing if not k.startswith("physics_engine.")]
    bad_unexp = [k for k in unexpected if not k.startswith("physics_engine.")]
    if bad_missing or bad_unexp:
        raise RuntimeError(f"Stage-2 state dict mismatch: missing={bad_missing}, unexpected={bad_unexp}")
    m.eval()
    return m, ckpt


def _piece_key_for_row(row: dict) -> str:
    pid = row.get("piece_id")
    if pid:
        return str(pid)
    name = str(row.get("name", ""))
    for suf in ("-RH", "-LH", "_RH", "_LH", "|RH", "|LH"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


@torch.no_grad()
def _run_stage2_residual_np(
    s2_model: DualHandPhysicsRefiner,
    enc: dict,
    s2_feat: np.ndarray,
    device: torch.device,
    anatomy_vec: tuple[float, float, float] | None = None,
    x_override: np.ndarray | None = None,
) -> np.ndarray:
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    x_in = x_override if x_override is not None else enc["x"]
    n = len(x_in)
    bx = torch.from_numpy(np.asarray(x_in, dtype=np.float32)).unsqueeze(0).to(device)
    bs2 = torch.from_numpy(s2_feat).unsqueeze(0).to(device)
    bpos = torch.from_numpy(enc["pos"]).unsqueeze(0).to(device)
    bmid = torch.from_numpy(enc["midis"]).unsqueeze(0).to(device)
    bt = torch.from_numpy(enc["t_sec"]).unsqueeze(0).to(device)
    bdur = torch.from_numpy(enc["dur_sec"]).unsqueeze(0).to(device)
    bsl = torch.from_numpy(enc["slice_ids"]).unsqueeze(0).to(device)
    bval = torch.ones((1, n), dtype=torch.bool, device=device)
    anat_t = (
        torch.tensor([anatomy_vec], dtype=torch.float32, device=device)
        if (anatomy_vec is not None and s2_model.use_anatomy_film)
        else None
    )

    if n <= 1024:
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            _, res_lg = s2_model(bx, bs2, bpos, bmid, bt, bdur, bsl, bval, anatomy_vec=anat_t, all_valid=True)
        return res_lg[0].float().cpu().numpy()

    res_np = np.zeros((n, 125), dtype=np.float32)
    w_sum = np.zeros((n, 1), dtype=np.float32)
    st = 0
    while st < n:
        en = min(n, st + 1024)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            _, rl = s2_model(
                bx[:, st:en], bs2[:, st:en], bpos[:, st:en], bmid[:, st:en],
                bt[:, st:en], bdur[:, st:en], bsl[:, st:en] - bsl[:, st:st + 1], bval[:, st:en],
                anatomy_vec=anat_t, all_valid=True,
            )
        ln = en - st
        w = np.ones((ln, 1), dtype=np.float32)
        if st > 0:
            w[: min(160, ln)] *= np.linspace(0.05, 1.0, min(160, ln), dtype=np.float32)[:, None]
        if en < n:
            w[-min(160, ln) :] *= np.linspace(1.0, 0.05, min(160, ln), dtype=np.float32)[:, None]
        res_np[st:en] += rl[0].float().cpu().numpy() * w
        w_sum[st:en] += w
        if en == n:
            break
        st += 1024 - 320
    return res_np / np.maximum(1e-6, w_sum)


@torch.no_grad()
def stage1_compute_potentials(
    models: list[tuple[torch.nn.Module, dict, bool, float, float]],
    example: dict,
    device: torch.device,
    *,
    style_id_override: int | None = None,
    tta_weight_override: float | None = None,
    anatomy_vec: tuple[float, float, float] | None = None,
    sem_dict: dict[str, dict] | None = None,
    zero_semantics: bool = False,
) -> dict:
    enc_base = encode_sequence(example)
    hu, hv = extract_held_edges(enc_base["t_sec"], enc_base["dur_sec"], enc_base["slice_ids"])
    enc_base["held_u"] = hu
    enc_base["held_v"] = hv
    if example.get("other_hand_notes"):
        t0_tick = int(min(nt[0] for nt in example["notes"]))
        enc_base.update(encode_other_hand_slices(example["other_hand_notes"], t0_tick, float(example["sec"]), int(enc_base["hand_sign"])))
    n = len(enc_base["x"])
    sem_rec = sem_dict.get(example["name"]) if (sem_dict is not None and not zero_semantics) else None
    enc = enc_base
    if sem_rec is not None and "voice_ids" in sem_rec and len(sem_rec["voice_ids"]) == n:
        # Use voice-corrected edges if any model uses voice semantics
        if any(_sem_cols_for_mode(ck.get("config", {}).get("sem_mode", "none"))[1] for _, ck, is_v4, _, _ in models if is_v4):
            vids_ord = sem_rec["voice_ids"][enc_base["order"]]
            vu_c, vv_c = _rebuild_voice_edges_with_ids(enc_base, vids_ord)
            enc = {**enc_base, "voice_u": vu_c, "voice_v": vv_c}

    voice_u, voice_v = enc["voice_u"], enc["voice_v"]
    intra_u, intra_v = enc["intra_u"], enc["intra_v"]
    held_u, held_v = enc["held_u"], enc["held_v"]

    lg_total = np.zeros((n, 125), dtype=np.float64)
    vp_pmi_total = np.zeros((len(voice_u), 25), dtype=np.float64)
    ip_pmi_total = np.zeros((len(intra_u), 25), dtype=np.float64)
    hp_pmi_total = np.zeros((len(held_u), 25), dtype=np.float64)
    hp_w_sum = 0.0
    n_sl = len(enc["slice_starts"])
    su_total = np.zeros((n, 5), dtype=np.float64)
    st2_total = np.zeros((n_sl, 10, 10, 10), dtype=np.float64)
    vp_raw_sl2 = np.zeros((len(voice_u), 25), dtype=np.float64)
    ip_raw_sl2 = np.zeros((len(intra_u), 25), dtype=np.float64)
    hp_raw_sl2 = np.zeros((len(held_u), 25), dtype=np.float64)
    sl2_w_sum = 0.0

    w_sum = sum(w for _, _, _, w, _ in models)
    black_t = torch.from_numpy(enc["x"][:, 1]).to(device)
    bpos = torch.from_numpy(enc["pos"]).to(device)
    bmid = torch.from_numpy(enc["midis"]).to(device)
    bt = torch.from_numpy(enc["t_sec"]).to(device)
    bdur = torch.from_numpy(enc["dur_sec"]).to(device)

    for m, ckpt, is_v4, w, temp in models:
        wn = w / w_sum
        if is_v4:
            cfg = ckpt["config"]
            sid = style_id_override if style_id_override is not None else int(cfg.get("eval_style_id", 2))
            tw = tta_weight_override if tta_weight_override is not None else float(cfg.get("eval_tta_weight", 0.0))
            dis_role = bool(cfg.get("disentangle_hand_role", True))
            supports_anat = bool(cfg.get("use_anatomy_film", False) or cfg.get("use_ulnar_trigram", False))
            anat_arg = anatomy_vec if supports_anat else None
            anat_t = (
                torch.tensor([anat_arg], dtype=torch.float32, device=device)
                if anat_arg is not None
                else None
            )
            sem_mode = str(cfg.get("sem_mode", "none"))
            sem_cols, use_ve = _sem_cols_for_mode(sem_mode)
            enc_m = enc if use_ve else enc_base
            if sem_cols:
                sem_sub = np.zeros((n, len(sem_cols)), dtype=np.float32)
                if sem_rec is not None and len(sem_rec["sem"]) == n:
                    sem_sub = sem_rec["sem"][enc_m["order"]][:, np.asarray(sem_cols, dtype=np.int64)].astype(np.float32)
                enc_m = {**enc_m, "x": np.concatenate([enc_m["x"][:, :F_DIM], sem_sub], axis=-1)}
            out = predict_v4_sequence(
                m, enc_m, device, style_id=sid, disentangle_hand_role=dis_role, tta_weight=tw,
                anatomy_vec=anat_arg,
            )
            h_np = out["h"]
            lg_np = out["crf_logits"]
            h_t = torch.from_numpy(h_np).to(device)
            vp_raw = _score_v4_edges(m, m.voice_pair_head, h_t, bpos, bmid, bt, bdur, black_t, voice_u, voice_v, False, False, device, anatomy_vec=anat_t) / temp
            ip_raw = _score_v4_edges(m, m.intra_pair_head, h_t, bpos, bmid, bt, bdur, black_t, intra_u, intra_v, True, False, device, anatomy_vec=anat_t) / temp
            hp_raw = _score_v4_edges(m, m.held_pair_head, h_t, bpos, bmid, bt, bdur, black_t, held_u, held_v, False, True, device, anatomy_vec=anat_t) / temp
            vp_pmi_total += wn * to_pmi_matrix_np(vp_raw)
            ip_pmi_total += wn * to_pmi_matrix_np(ip_raw)
            hp_pmi_total += wn * to_pmi_matrix_np(hp_raw)
            hp_w_sum += wn
            if out.get("slice_unary") is not None and out.get("slice_trans2") is not None and len(out["slice_trans2"]) == n_sl:
                su_total += wn * (out["slice_unary"].astype(np.float64) / temp)
                st2_total += wn * (out["slice_trans2"].astype(np.float64) / temp)
                vp_raw_sl2 += wn * vp_raw
                ip_raw_sl2 += wn * ip_raw
                hp_raw_sl2 += wn * hp_raw
                sl2_w_sum += wn
        else:
            h_np, lg_np = predict_full_sequence(m, enc, device, tta=getattr(m, "use_tta_default", True))
            h_t = torch.from_numpy(h_np).to(device)
            if len(voice_u) > 0:
                vu_t, vv_t = torch.from_numpy(voice_u).to(device), torch.from_numpy(voice_v).to(device)
                rel = compute_pair_rel_features(
                    bpos[vu_t], bpos[vv_t], bmid[vu_t], bmid[vv_t], bt[vu_t], bt[vv_t], black_t[vu_t], black_t[vv_t], dur_u=bdur[vu_t]
                )
                vp = m.heads.score_pairs(h_t[vu_t], h_t[vv_t], rel).float().cpu().numpy() / temp
                vp_pmi_total += wn * to_pmi_matrix_np(vp)
            if len(intra_u) > 0:
                iu_t, iv_t = torch.from_numpy(intra_u).to(device), torch.from_numpy(intra_v).to(device)
                rel = compute_pair_rel_features(
                    bpos[iu_t], bpos[iv_t], bmid[iu_t], bmid[iv_t], bt[iu_t], bt[iv_t], black_t[iu_t], black_t[iv_t], dur_u=bdur[iu_t]
                )
                ip = m.heads.score_pairs(h_t[iu_t], h_t[iv_t], rel).float().cpu().numpy() / temp
                ip_pmi_total += wn * to_pmi_matrix_np(ip)

        scaled = lg_np.astype(np.float64) / temp
        if scaled.shape[-1] == 25:
            scaled = lift_25_to_125_np(scaled)
        lg_total += wn * scaled

    lg_total -= lg_total.mean(axis=-1, keepdims=True)
    return {
        "enc": enc,
        "lg_total": lg_total,
        "vp_pmi_total": vp_pmi_total,
        "ip_pmi_total": ip_pmi_total,
        "hp_pmi_total": hp_pmi_total,
        "hp_w_sum": hp_w_sum,
        "su_total": su_total,
        "st2_total": st2_total,
        "vp_raw_sl2": vp_raw_sl2,
        "ip_raw_sl2": ip_raw_sl2,
        "hp_raw_sl2": hp_raw_sl2,
        "sl2_w_sum": sl2_w_sum,
    }


def decode_and_package_v4(
    example: dict,
    state: dict,
    *,
    anchors: np.ndarray | None = None,
    lattice_blend: float = 0.0,
    sl2_blend: float = 0.0,
    held_mf_alpha: float = 0.0,
    motif_pool: float = 0.0,
    transition_mode: str = "legacy",
    aux_voice_weight: float = 0.15,
) -> dict:
    enc = state["enc"]
    lg_total = state["lg_total"].copy()
    vp_pmi_total = state["vp_pmi_total"]
    ip_pmi_total = state["ip_pmi_total"]
    hp_pmi_total = state["hp_pmi_total"]
    hp_w_sum = state["hp_w_sum"]

    n = len(enc["x"])
    order = enc["order"]
    inv_order = np.argsort(order)
    voice_u, voice_v = enc["voice_u"], enc["voice_v"]
    intra_u, intra_v = enc["intra_u"], enc["intra_v"]
    held_u, held_v = enc["held_u"], enc["held_v"]

    if motif_pool > 0.0:
        lg_total = apply_motif_pooling_np(lg_total, enc["pos"], enc["slice_ids"], motif_pool)

    anc_ordered = anchors[order] if anchors is not None else None
    marg_ord, pair_lp_ord = crf_125_marginals_np(lg_total, anchors=anc_ordered)
    vit_ord = crf_125_viterbi_np(lg_total, anchors=anc_ordered)
    if transition_mode == "bethe":
        crf_tr_mat = crf_bethe_mi_np(marg_ord, pair_lp_ord)
    else:
        crf_tr_mat = to_pmi_matrix_np(crf_125_transition_matrices_np(lg_total).reshape(-1, 25))

    sl2_w_sum = float(state.get("sl2_w_sum", 0.0))
    sl2_bethe_map: dict[tuple[int, int], np.ndarray] = {}
    if sl2_blend > 0.0 and sl2_w_sum > 0.0:
        inv_sw = 1.0 / sl2_w_sum
        sl2_marg, sl2_vit, sl2_bethe_map = decode_slice_lattice_2nd_np(
            state["su_total"] * inv_sw,
            enc["slice_starts"],
            enc["slice_ends"],
            intra_u,
            intra_v,
            state["ip_raw_sl2"] * inv_sw,
            voice_u,
            voice_v,
            state["vp_raw_sl2"] * inv_sw,
            held_u,
            held_v,
            state["hp_raw_sl2"] * inv_sw,
            trans2=state["st2_total"] * inv_sw,
            anchors=anc_ordered,
        )
        if sl2_blend >= 0.999:
            marg_ord = sl2_marg
            vit_ord = sl2_vit
        else:
            b = float(sl2_blend)
            mix = (1.0 - b) * marg_ord.astype(np.float64) + b * sl2_marg.astype(np.float64)
            mx = mix.max(axis=1, keepdims=True)
            mix = mix - (mx + np.log(np.exp(mix - mx).sum(axis=1, keepdims=True)))
            marg_ord = mix.astype(np.float32)
            vit_ord = sl2_vit if b >= 0.5 else vit_ord
        if transition_mode == "bethe" and sl2_bethe_map:
            b = float(sl2_blend)
            for t in range(max(0, n - 1)):
                mi_sl2 = sl2_bethe_map.get((t, t + 1))
                if mi_sl2 is not None:
                    crf_tr_mat[t] = (1.0 - b) * crf_tr_mat[t] + b * mi_sl2

    if lattice_blend > 0.0:
        from chord_lattice import MAX_CHORD_K, SLICE_TUPLES
        sl_starts, sl_ends = enc["slice_starts"], enc["slice_ends"]
        note_sl = np.zeros(n, dtype=np.int64)
        note_rk = np.zeros(n, dtype=np.int64)
        for s_i, (st, en) in enumerate(zip(sl_starts, sl_ends)):
            note_sl[st:en] = s_i
            note_rk[st:en] = np.arange(en - st)
        intra_by_sl: dict[int, list[tuple[int, int, np.ndarray]]] = {}
        for idx_i in range(len(intra_u)):
            a, b = int(intra_u[idx_i]), int(intra_v[idx_i])
            s_i = int(note_sl[a])
            intra_by_sl.setdefault(s_i, []).append(
                (int(note_rk[a]), int(note_rk[b]), ip_pmi_total[idx_i].reshape(5, 5))
            )
        refined_marg = marg_ord.astype(np.float64).copy()
        refined_vit = vit_ord.copy()
        for s_i, (st, en) in enumerate(zip(sl_starts, sl_ends)):
            k = int(en - st)
            if 2 <= k <= MAX_CHORD_K:
                tups = SLICE_TUPLES[k]
                scores = np.zeros(len(tups), dtype=np.float64)
                for c_i, tup in enumerate(tups):
                    val = sum(float(marg_ord[st + rk, f]) for rk, f in enumerate(tup))
                    for ra, rb, mat in intra_by_sl.get(s_i, ()):
                        val += lattice_blend * float(mat[tup[ra], tup[rb]])
                    scores[c_i] = val
                best_tup = tups[int(np.argmax(scores))]
                for rk, f in enumerate(best_tup):
                    refined_vit[st + rk] = f + 1
                sc_max = float(np.max(scores))
                p_tup = np.exp(scores - sc_max)
                p_tup /= np.sum(p_tup)
                p_notes = np.zeros((k, 5), dtype=np.float64)
                for c_i, tup in enumerate(tups):
                    for rk, f in enumerate(tup):
                        p_notes[rk, f] += p_tup[c_i]
                p_notes = np.maximum(1e-9, p_notes)
                p_notes /= p_notes.sum(axis=1, keepdims=True)
                refined_marg[st:en] = np.log(p_notes)
        marg_ord = refined_marg.astype(np.float32)
        vit_ord = refined_vit

    if held_mf_alpha > 0.0 and hp_w_sum > 0.0 and len(held_u) > 0:
        marg_ord = _held_mean_field_refine(
            marg_ord,
            held_u,
            held_v,
            hp_pmi_total / hp_w_sum,
            enc["midis"],
            anchors=anc_ordered,
            alpha=held_mf_alpha,
        )

    marg_orig = marg_ord[inv_order]
    vit_orig = vit_ord[inv_order]

    tr_by_edge = {(int(order[t]), int(order[t + 1])): crf_tr_mat[t] for t in range(max(0, n - 1))}
    voice_pairs = []
    seen_vp = set()
    if transition_mode == "bethe":
        for t in range(n - 1):
            uo, vo = int(order[t]), int(order[t + 1])
            voice_pairs.append((uo, vo, tr_by_edge[(uo, vo)].round(4).tolist()))
            seen_vp.add((uo, vo))
        if aux_voice_weight > 0.0:
            for idx, (u, v) in enumerate(zip(voice_u, voice_v)):
                uo, vo = int(order[u]), int(order[v])
                if (uo, vo) not in seen_vp:
                    mat = float(aux_voice_weight) * vp_pmi_total[idx]
                    voice_pairs.append((uo, vo, mat.round(4).tolist()))
                    seen_vp.add((uo, vo))
    else:
        for idx, (u, v) in enumerate(zip(voice_u, voice_v)):
            uo, vo = int(order[u]), int(order[v])
            mat = vp_pmi_total[idx]
            if (uo, vo) in tr_by_edge:
                mat = 0.5 * mat + 0.5 * tr_by_edge[(uo, vo)]
            voice_pairs.append((uo, vo, mat.round(4).tolist()))
            seen_vp.add((uo, vo))
        for t in range(n - 1):
            uo, vo = int(order[t]), int(order[t + 1])
            if (uo, vo) not in seen_vp:
                voice_pairs.append((uo, vo, tr_by_edge[(uo, vo)].round(4).tolist()))

    intra_pairs = [
        (int(order[u]), int(order[v]), ip_pmi_total[idx].round(4).tolist())
        for idx, (u, v) in enumerate(zip(intra_u, intra_v))
    ]
    held_pairs = (
        [
            (int(order[u]), int(order[v]), (hp_pmi_total[idx] / hp_w_sum).round(4).tolist())
            for idx, (u, v) in enumerate(zip(held_u, held_v))
        ]
        if hp_w_sum > 0.0 and len(held_u) > 0
        else []
    )

    return {
        "name": example["name"],
        "hand": example["hand"],
        "unary": marg_orig.round(5).tolist(),
        "marg_log_probs": marg_orig.round(5).tolist(),
        "viterbi": vit_orig.tolist(),
        "voice_pairs": voice_pairs,
        "intra_pairs": intra_pairs,
        "held_pairs": held_pairs,
    }


@torch.no_grad()
def predict_v4_ensemble(
    models: list[tuple[torch.nn.Module, dict, bool, float, float]],
    example: dict,
    device: torch.device,
    *,
    anchors: np.ndarray | None = None,
    style_id_override: int | None = None,
    tta_weight_override: float | None = None,
    lattice_blend: float = 0.0,
    held_mf_alpha: float = 0.0,
    motif_pool: float = 0.0,
    anatomy_vec: tuple[float, float, float] | None = None,
) -> dict:
    st = stage1_compute_potentials(
        models,
        example,
        device,
        style_id_override=style_id_override,
        tta_weight_override=tta_weight_override,
        anatomy_vec=anatomy_vec,
    )
    return decode_and_package_v4(
        example, st, anchors=anchors, lattice_blend=lattice_blend, held_mf_alpha=held_mf_alpha, motif_pool=motif_pool
    )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data-json", type=Path, required=True)
    cli.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    cli.add_argument("--weights", type=float, nargs="*", default=None)
    cli.add_argument("--temps", type=float, nargs="*", default=None)
    cli.add_argument("--style-id", type=int, default=None)
    cli.add_argument("--tta-weight", type=float, default=None)
    cli.add_argument("--anatomy", type=float, nargs=3, default=None, metavar=("SPAN", "FLEX34", "FLEX45"))
    cli.add_argument("--lattice-blend", type=float, default=0.0)
    cli.add_argument("--sl2-blend", type=float, default=0.0)
    cli.add_argument("--held-mf-alpha", type=float, default=0.0)
    cli.add_argument("--motif-pool", type=float, default=0.0)
    cli.add_argument("--transition-mode", choices=("legacy", "bethe"), default="legacy")
    cli.add_argument("--aux-voice-weight", type=float, default=0.15)
    cli.add_argument("--score-semantics-pt", type=Path, default=None)
    cli.add_argument("--zero-semantics", action="store_true")
    cli.add_argument("--stage2-refiner", type=Path, default=None)
    cli.add_argument("--stage2-alpha", type=float, default=1.0)
    cli.add_argument("--locks", action="store_true")
    cli.add_argument("--output-json", type=Path, required=True)
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()

    if args.gpu >= 0:
        assert args.gpu in HEALTHY_GPUS, f"GPU {args.gpu} is faulty and strictly forbidden"
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    sem_dict = (
        torch.load(args.score_semantics_pt, map_location="cpu", weights_only=False)
        if args.score_semantics_pt is not None and args.score_semantics_pt.exists()
        else None
    )
    raw_w = args.weights or [1.0] * len(args.checkpoints)
    assert len(raw_w) == len(args.checkpoints)

    loaded = []
    for idx, (p, w) in enumerate(zip(args.checkpoints, raw_w)):
        m, ckpt, is_v4 = load_v4_or_legacy(p, device)
        temp = float(args.temps[idx]) if (args.temps and idx < len(args.temps)) else float(ckpt.get("temperature", 1.25))
        loaded.append((m, ckpt, is_v4, float(w), temp))

    s2_model = None
    s2_ckpt = None
    if args.stage2_refiner is not None:
        s2_model, s2_ckpt = load_stage2_refiner(args.stage2_refiner, device)

    rows = json.loads(args.data_json.read_bytes())
    anat_tuple = tuple(float(v) for v in args.anatomy) if args.anatomy is not None else None
    states: list[dict] = []
    s1_probs_by_key: dict[tuple[str, str], tuple[np.ndarray, dict]] = {}
    for row in rows:
        st = stage1_compute_potentials(
            loaded,
            row,
            device,
            style_id_override=args.style_id,
            tta_weight_override=args.tta_weight,
            anatomy_vec=anat_tuple,
            sem_dict=sem_dict,
            zero_semantics=args.zero_semantics,
        )
        states.append(st)
        if s2_model is not None:
            q_lp = crf_125_marginals_np(st["lg_total"])[0]
            probs = np.exp(q_lp).astype(np.float32)
            s1_probs_by_key[(_piece_key_for_row(row), str(row.get("hand", "")))] = (probs, st["enc"])

    if s2_model is not None:
        s2_cfg = s2_ckpt["config"] if s2_ckpt is not None else {}
        s2_atlas = str(s2_cfg.get("atlas_version", "v1"))
        s2_sem_cols, _ = _sem_cols_for_mode(str(s2_cfg.get("sem_mode", "none")))
        for row, st in zip(rows, states):
            pk = _piece_key_for_row(row)
            hand = str(row.get("hand", ""))
            opp = "LH" if hand == "RH" else ("RH" if hand == "LH" else "")
            p_probs, p_enc = s1_probs_by_key.get((pk, opp), (None, None))
            probs, _ = s1_probs_by_key[(pk, hand)]
            s2_feat = compute_stage2_physics_trajectory_features(
                probs, st["enc"], p_probs, p_enc, atlas_version=s2_atlas
            )
            x_ov = None
            if s2_sem_cols:
                n_r = len(st["enc"]["x"])
                sem_sub = np.zeros((n_r, len(s2_sem_cols)), dtype=np.float32)
                s_rec = sem_dict.get(row["name"]) if (sem_dict is not None and not args.zero_semantics) else None
                if s_rec is not None and len(s_rec["sem"]) == n_r:
                    sem_sub = s_rec["sem"][st["enc"]["order"]][:, np.asarray(s2_sem_cols, dtype=np.int64)].astype(np.float32)
                x_ov = np.concatenate([st["enc"]["x"][:, :F_DIM], sem_sub], axis=-1)
            res_np = _run_stage2_residual_np(
                s2_model, st["enc"], s2_feat, device, anatomy_vec=anat_tuple, x_override=x_ov
            )
            st["lg_total"] = st["lg_total"] + float(args.stage2_alpha) * res_np.astype(np.float64)

    out = {}
    nll = mh = vh = cnt = 0
    for row, st in zip(rows, states):
        labels = np.asarray(row["labels"][0], dtype=np.int64)
        anchors = None
        eval_mask = labels > 0
        if args.locks:
            anchors = np.zeros_like(labels)
            c = 0
            for i, f in enumerate(labels):
                if f > 0:
                    c += 1
                    if c % 4 == 0:
                        anchors[i] = f
            eval_mask = (labels > 0) & (anchors == 0)

        pred = decode_and_package_v4(
            row,
            st,
            anchors=anchors,
            lattice_blend=args.lattice_blend,
            sl2_blend=args.sl2_blend,
            held_mf_alpha=args.held_mf_alpha,
            motif_pool=args.motif_pool,
            transition_mode=args.transition_mode,
            aux_voice_weight=args.aux_voice_weight,
        )
        out[row["name"]] = pred
        if eval_mask.any():
            q = np.asarray(pred["marg_log_probs"], dtype=np.float64)
            v = np.asarray(pred["viterbi"], dtype=np.int64)
            nll -= float(q[eval_mask, labels[eval_mask] - 1].sum())
            mh += int((q.argmax(1)[eval_mask] + 1 == labels[eval_mask]).sum())
            vh += int((v[eval_mask] == labels[eval_mask]).sum())
            cnt += int(eval_mask.sum())

    s2_tag = f", s2={args.stage2_refiner.name}@{args.stage2_alpha}" if s2_model is not None else ""
    print(
        f"V4 Eval ({len(loaded)} models, lat={args.lattice_blend}, hmf={args.held_mf_alpha}, mp={args.motif_pool}{s2_tag}): "
        f"NLL={nll/max(1,cnt):.5f}, marg={mh/max(1,cnt):.2%}, vit={vh/max(1,cnt):.2%} ({mh}/{cnt})",
        flush=True,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
