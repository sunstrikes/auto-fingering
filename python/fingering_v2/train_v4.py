"""V4 Multi-Domain Polyphonic-Graph + 3D-MuJoCo-Physics Training & Dual-Domain Evaluation Harness.

Strictly preserves existing `train.py` and production checkpoints while enabling clean, fast
8-GPU controlled ablations across:
  - Architectures: `phys_slice_bilstm`, `polygraph_bilstm`, `hier_slice_note`, `hybrid_conformer`
  - Physics integration: Context-modulated 3D MuJoCo + 2D Biomechanics CRF/Pair potentials + 3D Wrist Aux
  - Graphical losses: Exact 125-dim 2nd-order CRF + Exact 10-State Chord-Lattice CRF + Held/Voice/Intra pair heads
  - Multi-domain style disentanglement: StyleHandFiLM with classifier-free dropout + source-agnostic eval queries
  - Hand-role disentangled D4 augmentation: RH_real / LH_real / RH_mirrored / LH_mirrored
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

V2_PY_DIR = Path(__file__).resolve().parent
if str(V2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(V2_PY_DIR))

from build_v4_cache import SOURCE_TO_STYLE, extract_held_edges  # noqa: E402
from chord_lattice import decode_slice_lattice_np, partial_slice_lattice_crf_loss  # noqa: E402
from crf import (  # noqa: E402
    crf_25_marginals_np,
    crf_25_viterbi_np,
    crf_125_marginals_np,
    crf_125_viterbi_np,
    partial_crf_25_loss,
    partial_crf_125_loss,
)
from features import F_DIM  # noqa: E402
from models.heads import compute_pair_rel_features  # noqa: E402
from models.slice_argi import OTHER_SLICE_DIM, slice_other_hand_for_window  # noqa: E402
from models.v4_architectures import V4FingeringBase, build_v4_model  # noqa: E402

POS_TIME_COLS = [2, 9, 37, 73, 74, 87, 88, 222, 228]
SIGNED_GAP_COLS = [11, 39, 114, 130]


def _parse_kv_float(tokens: list[str] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for tok in tokens or []:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        out[k.strip()] = float(v)
    return out


def _slice_v4(enc: dict, start: int, end: int) -> dict:
    sub = {
        "x": enc["x"][start:end],
        "y": enc["y"][start:end],
        "pos": enc["pos"][start:end],
        "midis": enc["midis"][start:end],
        "t_sec": enc["t_sec"][start:end],
        "dur_sec": enc["dur_sec"][start:end],
        "slice_ids": enc["slice_ids"][start:end] - enc["slice_ids"][start],
        "hand_sign": enc["hand_sign"],
    }
    for prefix in ("voice", "intra", "held"):
        u = enc.get(f"{prefix}_u")
        v = enc.get(f"{prefix}_v")
        if u is not None and len(u) > 0:
            m = (u >= start) & (u < end) & (v >= start) & (v < end)
            sub[f"{prefix}_u"] = u[m] - start
            sub[f"{prefix}_v"] = v[m] - start
        else:
            sub[f"{prefix}_u"] = np.zeros(0, dtype=np.int64)
            sub[f"{prefix}_v"] = np.zeros(0, dtype=np.int64)
    if "teacher_logits" in enc and enc["teacher_logits"] is not None:
        sub["teacher_logits"] = enc["teacher_logits"][start:end]
    if "cf_q" in enc and enc["cf_q"] is not None:
        sub["cf_q"] = enc["cf_q"][start:end]
    if "anatomy" in enc and enc["anatomy"] is not None:
        sub["anatomy"] = enc["anatomy"]
    if "other_x" in enc and enc["other_x"] is not None and len(enc["other_x"]) > 0:
        t0_s = float(sub["t_sec"][0])
        t1_s = float((sub["t_sec"] + sub["dur_sec"]).max())
        sub.update(slice_other_hand_for_window(enc, t0_s, t1_s))
    return sub


def collate_v4(
    items: list[tuple[dict, float, float, float, int]],
) -> dict[str, torch.Tensor | bool]:
    """Collate `(enc, weight, noise, tempo_scale, style_id)` windows with voice, intra, and held edges."""
    B = len(items)
    lens = [len(it[0]["x"]) for it in items]
    T = max(lens)
    all_valid = all(l == T for l in lens)

    x = torch.zeros((B, T, F_DIM), dtype=torch.float32)
    y = torch.zeros((B, T), dtype=torch.long)
    pos = torch.zeros((B, T), dtype=torch.float32)
    midis = torch.zeros((B, T), dtype=torch.long)
    t_sec = torch.zeros((B, T), dtype=torch.float32)
    dur_sec = torch.zeros((B, T), dtype=torch.float32)
    slice_ids = torch.zeros((B, T), dtype=torch.long)
    valid = torch.zeros((B, T), dtype=torch.bool)
    weights = torch.zeros(B, dtype=torch.float32)
    noises = torch.zeros(B, dtype=torch.float32)
    tempo_scales = torch.ones(B, dtype=torch.float32)
    style_ids = torch.zeros(B, dtype=torch.long)
    hand_signs = torch.ones(B, dtype=torch.long)
    has_anatomy = any(it[0].get("anatomy") is not None for it in items)
    anatomy_vec = torch.ones((B, 3), dtype=torch.float32) if has_anatomy else None
    is_cf = torch.zeros(B, dtype=torch.bool) if has_anatomy else None
    has_cf_q = any(it[0].get("cf_q") is not None for it in items)
    cf_q = torch.zeros((B, T, 5), dtype=torch.float32) if has_cf_q else None
    cf_q_mask = torch.zeros((B, T), dtype=torch.bool) if has_cf_q else None

    vb_l, vu_l, vv_l = [], [], []
    ib_l, iu_l, iv_l = [], [], []
    hb_l, hu_l, hv_l = [], [], []

    has_teacher = any(it[0].get("teacher_logits") is not None for it in items)
    t_dim = 0
    if has_teacher:
        for it in items:
            tl = it[0].get("teacher_logits")
            if tl is not None:
                t_dim = tl.shape[-1]
                break
        teacher_logits = torch.zeros((B, T, t_dim), dtype=torch.float32)
        distill_mask = torch.zeros((B, T), dtype=torch.bool)
    else:
        teacher_logits = None
        distill_mask = None

    has_other_sl = any((it[0].get("other_x") is not None and len(it[0]["other_x"]) > 0) for it in items)
    if has_other_sl:
        mo_max = max((len(it[0]["other_x"]) if it[0].get("other_x") is not None else 0) for it in items)
        other_x = torch.zeros((B, mo_max, OTHER_SLICE_DIM), dtype=torch.float32)
        other_pos = torch.zeros((B, mo_max), dtype=torch.float32)
        other_min_pos = torch.zeros((B, mo_max), dtype=torch.float32)
        other_max_pos = torch.zeros((B, mo_max), dtype=torch.float32)
        other_t = torch.zeros((B, mo_max), dtype=torch.float32)
        other_end = torch.zeros((B, mo_max), dtype=torch.float32)
        other_valid = torch.zeros((B, mo_max), dtype=torch.bool)
    else:
        other_x = other_pos = other_min_pos = other_max_pos = other_t = other_end = other_valid = None

    has_labels = False
    for b, (enc, w, ns, ts, sid) in enumerate(items):
        n = len(enc["x"])
        x[b, :n] = torch.from_numpy(np.asarray(enc["x"], dtype=np.float32))
        yb = enc["y"]
        if (yb > 0).any():
            has_labels = True
        y[b, :n] = torch.from_numpy(yb)
        pos[b, :n] = torch.from_numpy(enc["pos"])
        midis[b, :n] = torch.from_numpy(enc["midis"])
        t_sec[b, :n] = torch.from_numpy(enc["t_sec"])
        dur_sec[b, :n] = torch.from_numpy(enc["dur_sec"])
        slice_ids[b, :n] = torch.from_numpy(enc["slice_ids"])
        valid[b, :n] = True
        weights[b] = w
        noises[b] = ns
        tempo_scales[b] = ts
        style_ids[b] = sid
        hand_signs[b] = 1 if int(enc.get("hand_sign", 1)) >= 0 else -1
        if anatomy_vec is not None and is_cf is not None:
            av = enc.get("anatomy")
            if av is not None:
                av_t = torch.as_tensor(av, dtype=torch.float32)
                anatomy_vec[b] = av_t
                if float(av_t[1]) < 0.999 or float(av_t[2]) < 0.999:
                    is_cf[b] = True
        if cf_q is not None and cf_q_mask is not None:
            cq = enc.get("cf_q")
            if cq is not None:
                cf_q[b, :n] = torch.from_numpy(np.asarray(cq, dtype=np.float32))
                cf_q_mask[b, :n] = True

        for prefix, bl, ul, vl in (
            ("voice", vb_l, vu_l, vv_l),
            ("intra", ib_l, iu_l, iv_l),
            ("held", hb_l, hu_l, hv_l),
        ):
            eu = enc.get(f"{prefix}_u")
            ev = enc.get(f"{prefix}_v")
            if eu is not None and len(eu) > 0:
                bl.append(torch.full((len(eu),), b, dtype=torch.long))
                ul.append(torch.from_numpy(eu.astype(np.int64, copy=False)))
                vl.append(torch.from_numpy(ev.astype(np.int64, copy=False)))

        if teacher_logits is not None:
            tl = enc.get("teacher_logits")
            if tl is not None:
                teacher_logits[b, :n] = torch.from_numpy(np.asarray(tl, dtype=np.float32))
                distill_mask[b, :n] = True

        if other_x is not None:
            ox = enc.get("other_x")
            if ox is not None and len(ox) > 0:
                mo = len(ox)
                other_x[b, :mo] = torch.from_numpy(np.asarray(ox, dtype=np.float32))
                other_pos[b, :mo] = torch.from_numpy(enc["other_pos"])
                other_min_pos[b, :mo] = torch.from_numpy(enc["other_min_pos"])
                other_max_pos[b, :mo] = torch.from_numpy(enc["other_max_pos"])
                other_t[b, :mo] = torch.from_numpy(enc["other_t_sec"])
                other_end[b, :mo] = torch.from_numpy(enc["other_end_sec"])
                other_valid[b, :mo] = True

    def _cat(lst: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat(lst, dim=0) if lst else torch.zeros(0, dtype=torch.long)

    out: dict = {
        "x": x,
        "y": y,
        "pos": pos,
        "midis": midis,
        "t_sec": t_sec,
        "dur_sec": dur_sec,
        "slice_ids": slice_ids,
        "valid": valid,
        "weights": weights,
        "noises": noises,
        "tempo_scales": tempo_scales,
        "style_ids": style_ids,
        "hand_signs": hand_signs,
        "lengths": torch.tensor(lens, dtype=torch.long),
        "all_valid": all_valid,
        "has_labels": has_labels,
        "has_tempo_jitter": bool((tempo_scales != 1.0).any().item()),
        "vb": _cat(vb_l), "vu": _cat(vu_l), "vv": _cat(vv_l),
        "ib": _cat(ib_l), "iu": _cat(iu_l), "iv": _cat(iv_l),
        "hb": _cat(hb_l), "hu": _cat(hu_l), "hv": _cat(hv_l),
    }
    if teacher_logits is not None:
        out["teacher_logits"] = teacher_logits
        out["distill_mask"] = distill_mask
    if anatomy_vec is not None and is_cf is not None:
        out["anatomy_vec"] = anatomy_vec
        out["is_cf"] = is_cf
    if cf_q is not None and cf_q_mask is not None:
        out["cf_q"] = cf_q
        out["cf_q_mask"] = cf_q_mask
    if other_x is not None:
        out["other_x"] = other_x
        out["other_pos"] = other_pos
        out["other_min_pos"] = other_min_pos
        out["other_max_pos"] = other_max_pos
        out["other_t"] = other_t
        out["other_end"] = other_end
        out["other_valid"] = other_valid
    return out


def _iter_prefetched(windows: list, batch_size: int, pin_memory: bool, num_workers: int = 2):
    chunks = [windows[i : i + batch_size] for i in range(0, len(windows), batch_size)]

    def _build(ch):
        b = collate_v4(ch)
        if pin_memory:
            for k, v in b.items():
                if isinstance(v, torch.Tensor) and k != "lengths":
                    b[k] = v.pin_memory()
        return b

    if num_workers <= 0 or len(chunks) <= 1:
        for ch in chunks:
            yield _build(ch)
        return
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        pending = [pool.submit(_build, ch) for ch in chunks[: num_workers * 2]]
        nxt = len(pending)
        while pending:
            fut = pending.pop(0)
            if nxt < len(chunks):
                pending.append(pool.submit(_build, chunks[nxt]))
                nxt += 1
            yield fut.result()


def prepare_v4_windows(
    train_items: list[dict],
    rng: random.Random,
    source_weights: dict[str, float],
    window: int = 256,
    clean_noise: float = 0.003,
    noisy_noise: float = 0.020,
    source_noises: dict[str, float] | None = None,
    tempo_jitter: float = 0.25,
    allow_reverse: bool = True,
    teacher_dict: dict[str, np.ndarray] | None = None,
    lh_weight: float = 1.0,
    max_hands_per_source: dict[str, int] | None = None,
    ulnar_cf_pack: dict | None = None,
    cf_prob: float = 0.50,
    cf_weight: float = 0.85,
) -> list[tuple[dict, float, float, float, int]]:
    windows: list[tuple[dict, float, float, float, int]] = []
    s_noises = source_noises or {}
    if max_hands_per_source:
        by_src: dict[str, list[dict]] = {}
        for item in train_items:
            by_src.setdefault(item["meta"].get("source", "unknown"), []).append(item)
        iter_items: list[dict] = []
        for s_k in sorted(by_src):
            lst = by_src[s_k]
            cap = max_hands_per_source.get(s_k)
            if cap is not None and cap > 0 and len(lst) > cap:
                iter_items.extend(rng.sample(lst, cap))
            else:
                iter_items.extend(lst)
    else:
        iter_items = train_items

    for item in iter_items:
        meta = item["meta"]
        src = meta.get("source", "unknown")
        w = source_weights.get(src, 1.0)
        if w <= 0:
            continue
        tier = int(meta.get("tier", 1))
        noise = s_noises.get(src, clean_noise if tier <= 1 else noisy_noise)
        style_id = int(meta.get("style_id", SOURCE_TO_STYLE.get(src, 0)))
        name = meta["name"]
        t_lg = teacher_dict.get(name) if teacher_dict is not None else None

        can_rev = allow_reverse and ("rev" in item)
        use_rev = can_rev and (rng.random() < (0.25 if t_lg is not None else 0.40))
        raw_enc = item["rev"] if use_rev else item["orig"]
        if "held_u" not in raw_enc:
            hu, hv = extract_held_edges(raw_enc["t_sec"], raw_enc["dur_sec"], raw_enc["slice_ids"])
            raw_enc["held_u"] = hu
            raw_enc["held_v"] = hv
        enc = dict(raw_enc)
        if ulnar_cf_pack is not None:
            enc["anatomy"] = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        if use_rev:
            t_lg = None
        if t_lg is not None and len(t_lg) == len(enc["x"]):
            enc["teacher_logits"] = t_lg

        tempo_scale = rng.uniform(1.0 - tempo_jitter, 1.0 + tempo_jitter) if (tempo_jitter > 0 and rng.random() < 0.7) else 1.0
        n = len(enc["x"])
        w_eff = w
        if lh_weight != 1.0 and int(enc.get("hand_sign", 1)) < 0:
            w_eff = w * lh_weight

        has_lbl = (enc["y"] > 0).any()
        has_t = enc.get("teacher_logits") is not None
        if has_lbl or has_t:
            if n <= window:
                if enc.get("other_x") is not None and len(enc["other_x"]) > 0:
                    t0_s = float(enc["t_sec"][0])
                    t1_s = float((enc["t_sec"] + enc["dur_sec"]).max())
                    enc.update(slice_other_hand_for_window(enc, t0_s, t1_s))
                windows.append((enc, w_eff, noise, tempo_scale, style_id))
            else:
                offset = rng.randint(0, window - 1)
                starts = list(range(offset, n - window + 1, window))
                if not starts or starts[0] > 0:
                    starts.insert(0, 0)
                if starts[-1] + window < n:
                    starts.append(n - window)
                for st in starts:
                    en = min(n, st + window)
                    sub = _slice_v4(enc, st, en)
                    if (sub["y"] > 0).any() or sub.get("teacher_logits") is not None:
                        windows.append((sub, w_eff, noise, tempo_scale, style_id))

        # Counterfactual ulnar track (forward-time only, sampled from pre-decoded profiles)
        if ulnar_cf_pack is not None and rng.random() < cf_prob:
            cf_entry = ulnar_cf_pack["data"].get(name)
            if cf_entry is not None:
                orig_enc = item["orig"]
                if "held_u" not in orig_enc:
                    hu, hv = extract_held_edges(orig_enc["t_sec"], orig_enc["dur_sec"], orig_enc["slice_ids"])
                    orig_enc["held_u"] = hu
                    orig_enc["held_v"] = hv
                profs = ulnar_cf_pack["profiles"]
                pi = rng.randrange(len(profs))
                if len(cf_entry["y"][pi]) == len(orig_enc["x"]):
                    enc_cf = dict(orig_enc)
                    enc_cf["y"] = cf_entry["y"][pi].astype(np.int64)
                    enc_cf["cf_q"] = cf_entry["q"][pi].astype(np.float32)
                    enc_cf["anatomy"] = np.asarray(profs[pi], dtype=np.float32)
                    enc_cf.pop("teacher_logits", None)
                    n_cf = len(enc_cf["x"])
                    w_cf = w_eff * float(cf_weight)
                    if n_cf <= window:
                        if enc_cf.get("other_x") is not None and len(enc_cf["other_x"]) > 0:
                            t0_s = float(enc_cf["t_sec"][0])
                            t1_s = float((enc_cf["t_sec"] + enc_cf["dur_sec"]).max())
                            enc_cf.update(slice_other_hand_for_window(enc_cf, t0_s, t1_s))
                        windows.append((enc_cf, w_cf, clean_noise, 1.0, 0))
                    else:
                        offset = rng.randint(0, window - 1)
                        starts = list(range(offset, n_cf - window + 1, window))
                        if not starts or starts[0] > 0:
                            starts.insert(0, 0)
                        if starts[-1] + window < n_cf:
                            starts.append(n_cf - window)
                        for st in starts:
                            en = min(n_cf, st + window)
                            sub_cf = _slice_v4(enc_cf, st, en)
                            windows.append((sub_cf, w_cf, clean_noise, 1.0, 0))
    rng.shuffle(windows)
    return windows


def compute_v4_loss(
    model: V4FingeringBase,
    batch: dict,
    device: torch.device,
    use_amp: bool,
    *,
    flip_hand_p: float = 0.35,
    disentangle_hand_role: bool = True,
    style_drop_p: float = 0.15,
    drop_other_p: float = 0.15,
    slice_lattice_weight: float = 0.25,
    pair_weight: float = 0.15,
    held_pair_weight: float = 0.20,
    wrist_aux_weight: float = 0.10,
    wrist_vel_weight: float = 0.0,
    distill_weight: float = 0.0,
    distill_loss_type: str = "mse",
    distill_temp: float = 1.5,
    cf_kl_weight: float = 0.35,
    mono_reg_weight: float = 0.25,
    logit_l2: float = 5e-5,
    trigram_l2: float = 1e-3,
) -> tuple[torch.Tensor, dict[str, float]]:
    bx = batch["x"].to(device, non_blocking=True)
    bt = batch["t_sec"].to(device, non_blocking=True)
    bdur = batch["dur_sec"].to(device, non_blocking=True)
    bpos = batch["pos"].to(device, non_blocking=True)
    bmid = batch["midis"].to(device, non_blocking=True)
    bsl = batch["slice_ids"].to(device, non_blocking=True)
    bval = batch["valid"].to(device, non_blocking=True)
    by = batch["y"].to(device, non_blocking=True)
    bw = batch["weights"].to(device, non_blocking=True)
    bns = batch["noises"].to(device, non_blocking=True)
    bsid = batch["style_ids"].to(device, non_blocking=True)
    bhs = batch["hand_signs"].to(device, non_blocking=True)
    b_anat = batch["anatomy_vec"].to(device, non_blocking=True) if "anatomy_vec" in batch else None
    b_is_cf = batch["is_cf"].to(device, non_blocking=True) if "is_cf" in batch else None
    B = bx.shape[0]

    other_slices_t = None
    if model.use_slice_argi and "other_x" in batch:
        ox_t = batch["other_x"].to(device, non_blocking=True)
        op_t = batch["other_pos"].to(device, non_blocking=True)
        omin_t = batch["other_min_pos"].to(device, non_blocking=True)
        omax_t = batch["other_max_pos"].to(device, non_blocking=True)
        ot_t = batch["other_t"].to(device, non_blocking=True)
        oe_t = batch["other_end"].to(device, non_blocking=True)
        oval_t = batch["other_valid"].to(device, non_blocking=True)
        other_slices_t = [ox_t, op_t, omin_t, omax_t, ot_t, oe_t, oval_t]

    # Hand-role disentangled D4 mirror augmentation:
    # role_id: 0 = RH_real, 1 = LH_real, 2 = RH_mirrored, 3 = LH_mirrored
    is_lh_orig = (bhs < 0).long()
    hand_role_ids = is_lh_orig.clone()
    if model.training:
        if flip_hand_p > 0.0:
            do_flip = torch.rand(B, device=device) < float(flip_hand_p)
            flip_sign = torch.where(do_flip, -1.0, 1.0).to(bx.dtype)
            bx = bx.clone()
            bx[:, :, 3] = bx[:, :, 3] * flip_sign[:, None]
            if disentangle_hand_role:
                # Mirrored hand flips its apparent hand_sign AND sets mirrored bit (+2)
                hand_role_ids = torch.where(do_flip, 2 + (1 - is_lh_orig), is_lh_orig)
            else:
                hand_role_ids = torch.zeros_like(is_lh_orig)
        if drop_other_p > 0.0 and bx.shape[-1] > 165:
            drop_m = torch.rand(B, 1, 1, device=device) < float(drop_other_p)
            bx = bx.clone()
            bx[:, :, 158:166] = bx[:, :, 158:166].masked_fill(drop_m, 0.0)
            if other_slices_t is not None:
                other_slices_t[6] = other_slices_t[6].masked_fill(drop_m.squeeze(-1), False)
        if batch.get("has_tempo_jitter", False):
            ts = batch["tempo_scales"].to(device, non_blocking=True)
            bx = bx.clone()
            bx[:, :, POS_TIME_COLS] = (bx[:, :, POS_TIME_COLS] * ts[:, None, None]).clamp_(0.0, 1.0)
            bx[:, :, SIGNED_GAP_COLS] = (bx[:, :, SIGNED_GAP_COLS] * ts[:, None, None]).clamp_(-0.5, 0.5)
            bt = bt * ts[:, None]
            bdur = bdur * ts[:, None]
            if other_slices_t is not None:
                other_slices_t[4] = other_slices_t[4] * ts[:, None]
                other_slices_t[5] = other_slices_t[5] * ts[:, None]
                ox_j = other_slices_t[0].clone()
                ox_j[:, :, [7, 10, 11]] = (ox_j[:, :, [7, 10, 11]] * ts[:, None, None]).clamp_(0.0, 1.0)
                other_slices_t[0] = ox_j
        if bx.shape[-1] > 204:
            bx = bx.clone()
            reg_shift = torch.randint(-1, 2, (B, 1), device=device, dtype=bx.dtype) * (14.0 / 42.0)
            bx[:, :, 204] = (bx[:, :, 204] + reg_shift).clamp_(-2.0, 2.0)
            if other_slices_t is not None:
                ox_r = other_slices_t[0].clone()
                ox_r[:, :, 0:3] = (ox_r[:, :, 0:3] + reg_shift[:, :, None]).clamp_(-2.0, 2.0)
                other_slices_t[0] = ox_r
        if style_drop_p > 0.0:
            s_drop = torch.rand(B, device=device) < float(style_drop_p)
            bsid = torch.where(s_drop, torch.zeros_like(bsid), bsid)
    else:
        if not disentangle_hand_role:
            hand_role_ids = torch.zeros_like(is_lh_orig)

    vb = batch["vb"].to(device, non_blocking=True)
    vu = batch["vu"].to(device, non_blocking=True)
    vv = batch["vv"].to(device, non_blocking=True)
    ib = batch["ib"].to(device, non_blocking=True)
    iu = batch["iu"].to(device, non_blocking=True)
    iv = batch["iv"].to(device, non_blocking=True)
    hb = batch["hb"].to(device, non_blocking=True)
    hu = batch["hu"].to(device, non_blocking=True)
    hv = batch["hv"].to(device, non_blocking=True)
    all_valid = bool(batch.get("all_valid", False))
    lengths_cpu = batch.get("lengths")

    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
        out = model.forward_v4(
            bx,
            bpos,
            bmid,
            bt,
            bdur,
            bsl,
            bval,
            voice_edges=(vb, vu, vv),
            held_edges=(hb, hu, hv),
            style_ids=bsid,
            hand_role_ids=hand_role_ids,
            other_slices=(tuple(other_slices_t) if other_slices_t is not None else None),
            anatomy_vec=b_anat,
            lengths=lengths_cpu,
            all_valid=all_valid,
        )

    h = out["h"]
    crf_f = out["crf_logits"].float()
    slice_unary = out["slice_unary"]
    wrist_pred = out["wrist_pred"]
    black = bx[:, :, 1]

    # 1. Exact primary 125-dim (or 25-dim) note-level partial CRF loss
    if batch.get("has_labels", True):
        if crf_f.shape[-1] == 125:
            loss_crf = partial_crf_125_loss(crf_f, by, bval, noise=bns, sample_weights=bw, all_valid=all_valid)
        else:
            loss_crf = partial_crf_25_loss(crf_f, by, bval, noise=bns, sample_weights=bw, all_valid=all_valid)
    else:
        loss_crf = crf_f.sum() * 0.0

    # Helper to compute physics-informed pairwise edge logits & supervised CE loss
    def _eval_edges(head: nn.Module, eb, eu, ev, is_same_sl: bool, is_held: bool):
        if len(eb) == 0:
            return None, crf_f.sum() * 0.0
        rel = compute_pair_rel_features(
            bpos[eb, eu], bpos[eb, ev], bmid[eb, eu], bmid[eb, ev],
            bt[eb, eu], bt[eb, ev], black[eb, eu], black[eb, ev], dur_u=bdur[eb, eu],
        )
        phi_e = None
        if model.physics_engine is not None and model.use_physics:
            sm = torch.full((len(eb),), 1.0 if is_same_sl else 0.0, device=device)
            hm = torch.full((len(eb),), 1.0 if is_held else 0.0, device=device)
            phi_e = model.physics_engine.compute_pair_physics(
                bpos[eb, eu], bpos[eb, ev], bmid[eb, eu], bmid[eb, ev],
                black[eb, eu], black[eb, ev], bt[eb, eu], bt[eb, ev],
                dur_u=bdur[eb, eu], same_slice_mask=sm, held_overlap_mask=hm,
                anatomy_vec=b_anat, batch_idx=eb,
            )
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            lg25 = head(h[eb, eu], h[eb, ev], rel, phi_phys=phi_e)
        lg25_f = lg25.float()

        # Pairwise CE supervision on labeled pairs (with detached unary proxy so pair head learns pure synergy + constraints)
        yu, yv = by[eb, eu], by[eb, ev]
        pm = (yu > 0) & (yv > 0)
        ce_loss = crf_f.sum() * 0.0
        if pm.any():
            if crf_f.shape[-1] == 125:
                u_prox = torch.logsumexp(crf_f.detach().view(*crf_f.shape[:2], 5, 5, 5), dim=(2, 3))
            else:
                u_prox = torch.logsumexp(crf_f.detach().view(*crf_f.shape[:2], 5, 5), dim=2)
            u_prox = u_prox - u_prox.mean(dim=-1, keepdim=True)
            joint = (u_prox[eb[pm], eu[pm], :, None] + u_prox[eb[pm], ev[pm], None, :]).view(-1, 25) + lg25_f[pm]
            tgt = (yu[pm] - 1) * 5 + (yv[pm] - 1)
            ce = F.cross_entropy(joint, tgt, reduction="none", label_smoothing=0.005)
            pw = bw[eb[pm]]
            ce_loss = (ce * pw).sum() / pw.sum().clamp_min(1.0)
        return (eb, eu, ev, lg25_f), ce_loss

    v_pack, loss_voice = _eval_edges(model.voice_pair_head, vb, vu, vv, is_same_sl=False, is_held=False)
    i_pack, loss_intra = _eval_edges(model.intra_pair_head, ib, iu, iv, is_same_sl=True, is_held=False)
    h_pack, loss_held = _eval_edges(model.held_pair_head, hb, hu, hv, is_same_sl=False, is_held=True)

    # 2. Exact 10-State Monotonic Slice-Level Chord-Lattice CRF Loss (end-to-end into backbone + pair heads!)
    loss_slice = crf_f.sum() * 0.0
    if slice_unary is not None and slice_lattice_weight > 0 and batch.get("has_labels", True):
        loss_slice = partial_slice_lattice_crf_loss(
            slice_unary.float(),
            bsl,
            bval,
            by,
            noise=bns,
            sample_weights=bw,
            intra_edge_scores=i_pack,
            voice_edge_scores=v_pack,
            held_edge_scores=h_pack,
        )

    # 3. Continuous 3D MuJoCo Wrist Trajectory Auxiliary Loss
    #    - When `use_wrist_feedback` is active: slice-shared D4-equivariant [delta_wx, wy] position loss
    #      (dead yaw=0 dropped) + time-normalized 1st-order wrist velocity loss L_vel on adjacent labeled slices!
    #    - Otherwise: backward-compatible note-level WristTrajectoryHead loss.
    loss_wrist = crf_f.sum() * 0.0
    sl_w_preds = out.get("slice_wrist_preds")
    sl_geom = out.get("sl_geom")
    if sl_w_preds is not None and sl_geom is not None and model.physics_engine is not None and wrist_aux_weight > 0:
        sl_idx, sl_pos, sl_t, sl_valid, _ = sl_geom
        M = sl_pos.shape[1]
        tgt_sl_w, sl_lbl_m = model.physics_engine.compute_slice_target_wrist_pose(
            bpos, black, by, sl_idx, sl_pos, M
        )
        sl_lbl_m = sl_lbl_m & sl_valid
        if sl_lbl_m.any():
            w_sl_tok = bw[:, None] * sl_lbl_m.float()
            w_sl_den = w_sl_tok.sum().clamp_min(1.0)
            tgt_wx_abs = sl_pos.float() * 0.5 + tgt_sl_w[..., 0]
            tgt_wy = tgt_sl_w[..., 1]
            has_vel = (wrist_vel_weight > 0.0) and (M > 1)
            if has_vel:
                pair_m = sl_lbl_m[:, 1:] & sl_lbl_m[:, :-1]
                dt_sl = (sl_t[:, 1:] - sl_t[:, :-1]).float().clamp_min(0.05) + 0.10
                tgt_vx = (tgt_wx_abs[:, 1:] - tgt_wx_abs[:, :-1]) / dt_sl / 10.0
                tgt_vy = (tgt_wy[:, 1:] - tgt_wy[:, :-1]) / dt_sl / 10.0
                w_pair = bw[:, None] * pair_m.float()
                w_pair_den = w_pair.sum().clamp_min(1.0)
            else:
                pair_m = None
            acc_w = crf_f.sum() * 0.0
            for wp in sl_w_preds:
                wp_f = wp.float()
                pos_err = F.smooth_l1_loss(wp_f, tgt_sl_w.float(), reduction="none").mean(dim=-1)
                p_loss = (pos_err * w_sl_tok).sum() / w_sl_den
                if has_vel and pair_m is not None and pair_m.any():
                    pred_wx_abs = sl_pos.float() * 0.5 + wp_f[..., 0]
                    pred_wy = wp_f[..., 1]
                    pred_vx = (pred_wx_abs[:, 1:] - pred_wx_abs[:, :-1]) / dt_sl / 10.0
                    pred_vy = (pred_wy[:, 1:] - pred_wy[:, :-1]) / dt_sl / 10.0
                    v_err = 0.5 * (
                        F.smooth_l1_loss(pred_vx, tgt_vx, reduction="none")
                        + F.smooth_l1_loss(pred_vy, tgt_vy, reduction="none")
                    )
                    p_loss = p_loss + float(wrist_vel_weight) * ((v_err * w_pair).sum() / w_pair_den)
                acc_w = acc_w + p_loss
            loss_wrist = acc_w / float(len(sl_w_preds))
    elif wrist_pred is not None and model.physics_engine is not None and wrist_aux_weight > 0:
        lbl_m = (by > 0) & bval
        if lbl_m.any():
            tgt_w = model.physics_engine.compute_target_wrist_pose(bpos, black, by)
            w_err = F.smooth_l1_loss(wrist_pred.float(), tgt_w.float(), reduction="none").mean(dim=-1)
            w_tok = bw[:, None] * lbl_m.float()
            loss_wrist = (w_err * w_tok).sum() / w_tok.sum().clamp_min(1.0)

    # 4. Optional teacher logit distillation (MSE, temperature-scaled KL, or hybrid KL+MSE)
    loss_distill = crf_f.sum() * 0.0
    if distill_weight > 0 and "teacher_logits" in batch:
        t_lg = batch["teacher_logits"].to(device, non_blocking=True).float()
        d_mask = batch["distill_mask"].to(device, non_blocking=True) & bval
        if bmid.shape[1] > 1:
            dt_step = bt[:, 1:] - bt[:, :-1]
            is_fast_rep = (bmid[:, 1:] == bmid[:, :-1]) & (dt_step > 1e-4) & (dt_step < 0.60)
            d_mask = d_mask.clone()
            d_mask[:, 1:] = d_mask[:, 1:] & (~is_fast_rep)
        if d_mask.any():
            if t_lg.shape[-1] == 25 and crf_f.shape[-1] == 125:
                t_lg = t_lg.view(*t_lg.shape[:2], 1, 5, 5).expand(-1, -1, 5, -1, -1).reshape(*t_lg.shape[:2], 125)
            s_cent = crf_f - crf_f.mean(dim=-1, keepdim=True)
            t_cent = t_lg - t_lg.mean(dim=-1, keepdim=True)
            if distill_loss_type in ("kl", "hybrid"):
                tau = max(0.5, float(distill_temp))
                log_ps = F.log_softmax(s_cent / tau, dim=-1)
                pt = F.softmax(t_cent / tau, dim=-1)
                log_pt = F.log_softmax(t_cent / tau, dim=-1)
                kl_tok = (pt * (log_pt - log_ps)).sum(dim=-1) * (tau * tau)
                if distill_loss_type == "hybrid":
                    mse_tok = (s_cent - t_cent).pow(2).mean(dim=-1)
                    d_tok = kl_tok + 0.15 * mse_tok
                else:
                    d_tok = kl_tok
            else:
                d_tok = (s_cent - t_cent).pow(2).mean(dim=-1)
            w_tok = bw[:, None] * d_mask.float()
            loss_distill = (d_tok * w_tok).sum() / w_tok.sum().clamp_min(1.0)

    # 4b. Counterfactual soft marginal KL distillation (exact FB marginals from counterfactual teacher)
    loss_cf_kl = crf_f.sum() * 0.0
    if cf_kl_weight > 0 and "cf_q" in batch:
        cq = batch["cf_q"].to(device, non_blocking=True).float()
        cqm = batch["cf_q_mask"].to(device, non_blocking=True) & bval
        if cqm.any():
            if crf_f.shape[-1] == 125:
                u_s = torch.logsumexp(crf_f.view(*crf_f.shape[:2], 5, 5, 5), dim=(2, 3))
            else:
                u_s = torch.logsumexp(crf_f.view(*crf_f.shape[:2], 5, 5), dim=2)
            log_ps = F.log_softmax(u_s, dim=-1)
            cq_safe = cq.clamp_min(1e-6)
            cq_safe = cq_safe / cq_safe.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            kl_tok = (cq_safe * (cq_safe.log() - log_ps)).sum(dim=-1)
            if slice_unary is not None:
                log_su = F.log_softmax(slice_unary.float(), dim=-1)
                kl_tok = 0.65 * kl_tok + 0.35 * (cq_safe * (cq_safe.log() - log_su)).sum(dim=-1)
            w_tok = bw[:, None] * cqm.float()
            loss_cf_kl = (kl_tok * w_tok).sum() / w_tok.sum().clamp_min(1.0)

    # 4c. Physical monotonicity regularization (Plan §5.3):
    # As flex decreases below 1.0, log-probability of over-limit 3-4/4-5 transitions & fast oscillations
    # must be monotonically non-increasing relative to the standard [1.0, 1.0, 1.0] reference.
    loss_mono = crf_f.sum() * 0.0
    if (
        mono_reg_weight > 0
        and b_anat is not None
        and b_is_cf is not None
        and b_is_cf.any()
        and model.physics_engine is not None
    ):
        cf_idx = torch.where(b_is_cf)[0]
        guard_25, osc_125 = model.physics_engine.compute_ulnar_guardrail_energies(
            bpos[cf_idx], bmid[cf_idx], black[cf_idx], bt[cf_idx], bdur[cf_idx], bsl[cf_idx], bval[cf_idx], b_anat[cf_idx]
        )
        m_g = (guard_25 > 0.5) & bval[cf_idx].unsqueeze(-1)
        m_o = (osc_125 > 0.5) & bval[cf_idx].unsqueeze(-1)
        if m_g.any() or m_o.any():
            # Compute detached reference CRF potentials at standard anatomy [1.0, 1.0, 1.0]
            # (fast: reuses same backbone inputs on the counterfactual subset only)
            with torch.no_grad():
                std_anat = torch.ones_like(b_anat[cf_idx])
                # Map edge indices for subset cf_idx cleanly via simple lookup table
                idx_map = torch.full((B,), -1, dtype=torch.long, device=device)
                idx_map[cf_idx] = torch.arange(len(cf_idx), device=device)
                vm_s = idx_map[vb] >= 0
                hm_s = idx_map[hb] >= 0
                lens_cf = lengths_cpu[cf_idx.cpu()] if lengths_cpu is not None else None
                os_cf = tuple(t[cf_idx] for t in other_slices_t) if other_slices_t is not None else None
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    out_std = model.forward_v4(
                        bx[cf_idx], bpos[cf_idx], bmid[cf_idx], bt[cf_idx], bdur[cf_idx], bsl[cf_idx], bval[cf_idx],
                        voice_edges=(idx_map[vb[vm_s]], vu[vm_s], vv[vm_s]),
                        held_edges=(idx_map[hb[hm_s]], hu[hm_s], hv[hm_s]),
                        style_ids=bsid[cf_idx],
                        hand_role_ids=hand_role_ids[cf_idx],
                        other_slices=os_cf,
                        anatomy_vec=std_anat,
                        lengths=lens_cf,
                        all_valid=all_valid,
                    )
                crf_std = out_std["crf_logits"].float()
            crf_cf = crf_f[cf_idx]
            if crf_cf.shape[-1] == 125:
                lp25_cf = F.log_softmax(torch.logsumexp(crf_cf.view(*crf_cf.shape[:2], 5, 5, 5), dim=2).reshape(*crf_cf.shape[:2], 25), dim=-1)
                lp25_std = F.log_softmax(torch.logsumexp(crf_std.view(*crf_std.shape[:2], 5, 5, 5), dim=2).reshape(*crf_std.shape[:2], 25), dim=-1)
            else:
                lp25_cf = F.log_softmax(crf_cf, dim=-1)
                lp25_std = F.log_softmax(crf_std, dim=-1)
            if m_g.any():
                viol_g = F.relu(lp25_cf - lp25_std + 0.05).pow(2)
                loss_mono = loss_mono + viol_g[m_g].mean()
            if m_o.any() and crf_cf.shape[-1] == 125:
                lp125_cf = F.log_softmax(crf_cf, dim=-1)
                lp125_std = F.log_softmax(crf_std, dim=-1)
                viol_o = F.relu(lp125_cf - lp125_std + 0.05).pow(2)
                loss_mono = loss_mono + viol_o[m_o].mean()

    # 5. Regularization
    reg = float(logit_l2) * crf_f.pow(2).mean() if logit_l2 > 0 else crf_f.sum() * 0.0
    if trigram_l2 > 0 and crf_f.shape[-1] == 125:
        crf_5d = crf_f.view(*crf_f.shape[:2], 5, 5, 5)
        trig_var = crf_5d - crf_5d.mean(dim=2, keepdim=True)
        reg = reg + float(trigram_l2) * trig_var[bval].pow(2).mean()

    total = (
        loss_crf
        + slice_lattice_weight * loss_slice
        + pair_weight * (loss_voice + loss_intra)
        + held_pair_weight * loss_held
        + wrist_aux_weight * loss_wrist
        + distill_weight * loss_distill
        + cf_kl_weight * loss_cf_kl
        + mono_reg_weight * loss_mono
        + reg
    )
    info = {
        "crf": float(loss_crf.detach().item()),
        "slice": float(loss_slice.detach().item()),
        "pair": float((loss_voice + loss_intra).detach().item()),
        "held": float(loss_held.detach().item()),
        "wrist": float(loss_wrist.detach().item()),
        "cf_kl": float(loss_cf_kl.detach().item()),
        "mono": float(loss_mono.detach().item()),
    }
    return total, info


@torch.no_grad()
def predict_v4_sequence(
    model: V4FingeringBase,
    enc: dict,
    device: torch.device,
    *,
    style_id: int = 2,
    disentangle_hand_role: bool = True,
    tta_weight: float = 0.0,
    anatomy_vec: tuple[float, float, float] | None = None,
    max_chunk: int = 1024,
    overlap: int = 160,
) -> dict[str, np.ndarray]:
    """Run full-sequence V4 inference (handling arbitrarily long pieces via smooth window stitching)."""
    model.eval()
    n = len(enc["x"])
    out_dim = 125 if model.crf_order == 2 else 25
    if n == 0:
        return {"h": np.zeros((0, model.repr_dim), np.float32), "crf_logits": np.zeros((0, out_dim), np.float32)}

    if "held_u" not in enc:
        hu, hv = extract_held_edges(enc["t_sec"], enc["dur_sec"], enc["slice_ids"])
        enc = {**enc, "held_u": hu, "held_v": hv}

    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    hs_orig = 1 if int(enc.get("hand_sign", 1)) >= 0 else -1
    is_lh = 1 if hs_orig < 0 else 0

    def _run_chunk(sub: dict, flip: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        ln = len(sub["x"])
        bx = torch.from_numpy(np.asarray(sub["x"], dtype=np.float32)).unsqueeze(0).to(device)
        if flip:
            bx = bx.clone()
            bx[:, :, 3] = -bx[:, :, 3]
        bpos = torch.from_numpy(sub["pos"]).unsqueeze(0).to(device)
        bmid = torch.from_numpy(sub["midis"]).unsqueeze(0).to(device)
        bt = torch.from_numpy(sub["t_sec"]).unsqueeze(0).to(device)
        bdur = torch.from_numpy(sub["dur_sec"]).unsqueeze(0).to(device)
        bsl = torch.from_numpy(sub["slice_ids"]).unsqueeze(0).to(device)
        bval = torch.ones((1, ln), dtype=torch.bool, device=device)

        vu = torch.from_numpy(sub["voice_u"].astype(np.int64, copy=False)).to(device)
        vv = torch.from_numpy(sub["voice_v"].astype(np.int64, copy=False)).to(device)
        vb = torch.zeros_like(vu)
        hu = torch.from_numpy(sub["held_u"].astype(np.int64, copy=False)).to(device)
        hv = torch.from_numpy(sub["held_v"].astype(np.int64, copy=False)).to(device)
        hb = torch.zeros_like(hu)

        sid_t = torch.tensor([style_id], dtype=torch.long, device=device)
        if disentangle_hand_role:
            rid_val = (2 + (1 - is_lh)) if flip else is_lh
        else:
            rid_val = 0
        rid_t = torch.tensor([rid_val], dtype=torch.long, device=device)

        other_sl_t = None
        if model.use_slice_argi and sub.get("other_x") is not None and len(sub["other_x"]) > 0:
            mo = len(sub["other_x"])
            other_sl_t = (
                torch.from_numpy(np.asarray(sub["other_x"], dtype=np.float32)).unsqueeze(0).to(device),
                torch.from_numpy(sub["other_pos"]).unsqueeze(0).to(device),
                torch.from_numpy(sub["other_min_pos"]).unsqueeze(0).to(device),
                torch.from_numpy(sub["other_max_pos"]).unsqueeze(0).to(device),
                torch.from_numpy(sub["other_t_sec"]).unsqueeze(0).to(device),
                torch.from_numpy(sub["other_end_sec"]).unsqueeze(0).to(device),
                torch.ones((1, mo), dtype=torch.bool, device=device),
            )

        anat_t = (
            torch.tensor([anatomy_vec], dtype=torch.float32, device=device)
            if anatomy_vec is not None
            else None
        )
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            o = model.forward_v4(
                bx, bpos, bmid, bt, bdur, bsl, bval,
                voice_edges=(vb, vu, vv),
                held_edges=(hb, hu, hv),
                style_ids=sid_t,
                hand_role_ids=rid_t,
                other_slices=other_sl_t,
                anatomy_vec=anat_t,
                all_valid=True,
            )
        h_np = o["h"][0].float().cpu().numpy()
        lg_np = o["crf_logits"][0].float().cpu().numpy()
        su_np = o["slice_unary"][0].float().cpu().numpy() if o["slice_unary"] is not None else None
        return h_np, lg_np, su_np

    if n <= max_chunk:
        h0, lg0, su0 = _run_chunk(enc, flip=False)
        if tta_weight > 0.0:
            h1, lg1, su1 = _run_chunk(enc, flip=True)
            h_out = (1.0 - tta_weight) * h0 + tta_weight * h1
            lg_out = (1.0 - tta_weight) * lg0 + tta_weight * lg1
            su_out = ((1.0 - tta_weight) * su0 + tta_weight * su1) if (su0 is not None and su1 is not None) else su0
        else:
            h_out, lg_out, su_out = h0, lg0, su0
    else:
        stride = max_chunk - 2 * overlap
        h_sum = np.zeros((n, model.repr_dim), dtype=np.float32)
        lg_sum = np.zeros((n, out_dim), dtype=np.float32)
        su_sum = np.zeros((n, 5), dtype=np.float32) if model.slice_unary_head is not None else None
        w_sum = np.zeros((n, 1), dtype=np.float32)
        st = 0
        while st < n:
            en = min(n, st + max_chunk)
            sub = _slice_v4(enc, st, en)
            hc, lgc, suc = _run_chunk(sub, flip=False)
            if tta_weight > 0.0:
                hc1, lgc1, suc1 = _run_chunk(sub, flip=True)
                hc = (1.0 - tta_weight) * hc + tta_weight * hc1
                lgc = (1.0 - tta_weight) * lgc + tta_weight * lgc1
                if suc is not None and suc1 is not None:
                    suc = (1.0 - tta_weight) * suc + tta_weight * suc1
            ln = en - st
            w = np.ones((ln, 1), dtype=np.float32)
            if st > 0 and overlap > 0:
                ramp = np.linspace(0.05, 1.0, min(overlap, ln), dtype=np.float32)[:, None]
                w[: len(ramp)] *= ramp
            if en < n and overlap > 0:
                ramp = np.linspace(1.0, 0.05, min(overlap, ln), dtype=np.float32)[:, None]
                w[-len(ramp) :] *= ramp
            h_sum[st:en] += hc * w
            lg_sum[st:en] += lgc * w
            if su_sum is not None and suc is not None:
                su_sum[st:en] += suc * w
            w_sum[st:en] += w
            if en == n:
                break
            st += stride
        h_out = h_sum / np.maximum(1e-6, w_sum)
        lg_out = lg_sum / np.maximum(1e-6, w_sum)
        su_out = (su_sum / np.maximum(1e-6, w_sum)) if su_sum is not None else None

    return {"h": h_out, "crf_logits": lg_out, "slice_unary": su_out}


@torch.no_grad()
def evaluate_v4_split(
    model: V4FingeringBase,
    items: list[dict],
    device: torch.device,
    *,
    style_id: int = 2,
    disentangle_hand_role: bool = True,
    tta_weight: float = 0.0,
    temps: tuple[float, ...] = (1.0, 1.15, 1.25, 1.35, 1.5, 1.7),
) -> dict[str, float]:
    """Evaluate calibrated NLL, marginal acc, Viterbi acc, chord violations, and held-steal rate."""
    model.eval()
    preds_cache = []
    raw_nll = raw_mh = raw_vh = cnt = 0
    held_steals = held_tot = chord_viol = chord_tot = 0

    for item in items:
        enc = item["orig"] if "orig" in item else item
        y = enc["y"]
        known = y > 0
        if not known.any():
            continue
        out = predict_v4_sequence(
            model, enc, device, style_id=style_id, disentangle_hand_role=disentangle_hand_role, tta_weight=tta_weight
        )
        lg = out["crf_logits"]
        preds_cache.append((lg, y))
        if lg.shape[-1] == 125:
            q = crf_125_marginals_np(lg)[0]
            v = crf_125_viterbi_np(lg)
        else:
            q = crf_25_marginals_np(lg)
            v = crf_25_viterbi_np(lg)
        pred_m = q.argmax(1) + 1
        raw_nll -= float(q[known, y[known] - 1].sum())
        raw_mh += int((pred_m[known] == y[known]).sum())
        raw_vh += int((v[known] == y[known]).sum())
        cnt += int(known.sum())

        # Structural diagnostics: chord monotonicity & held-finger steals
        sids = enc["slice_ids"]
        _, st_arr = np.unique(sids, return_index=True)
        en_arr = np.append(st_arr[1:], len(sids))
        for st, en in zip(st_arr, en_arr):
            if en - st >= 2:
                chord_tot += 1
                ps = pred_m[st:en]
                if len(set(ps.tolist())) < (en - st) or any(ps[i] >= ps[i + 1] for i in range(en - st - 1)):
                    chord_viol += 1
        hu = enc.get("held_u")
        hv = enc.get("held_v")
        if hu is not None and len(hu) > 0:
            midis = enc["midis"]
            for u, vv_i in zip(hu, hv):
                if known[vv_i]:
                    held_tot += 1
                    if pred_m[u] == pred_m[vv_i] and midis[u] != midis[vv_i]:
                        held_steals += 1

    best_nll, best_t, best_mh = 1e9, 1.0, 0
    for temp in temps:
        inv_t = 1.0 / temp
        nt = mh_t = 0.0
        for lg, y in preds_cache:
            known = y > 0
            q = crf_125_marginals_np(lg * inv_t)[0] if lg.shape[-1] == 125 else crf_25_marginals_np(lg * inv_t)
            nt -= float(q[known, y[known] - 1].sum())
            mh_t += int((q.argmax(1)[known] + 1 == y[known]).sum())
        if nt < best_nll:
            best_nll, best_t, best_mh = nt, temp, int(mh_t)

    denom = max(1, cnt)
    return {
        "raw_nll": raw_nll / denom,
        "raw_marg": raw_mh / denom,
        "raw_vit": raw_vh / denom,
        "cal_nll": best_nll / denom,
        "temperature": best_t,
        "cal_marg": best_mh / denom,
        "chord_viol_rate": chord_viol / max(1, chord_tot),
        "held_steal_rate": held_steals / max(1, held_tot),
        "count": cnt,
    }


def parse_args() -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, nargs="+", required=True)
    cli.add_argument("--teacher-logits-pt", type=Path, nargs="*", default=None)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--arch", type=str, required=True, choices=["phys_slice_bilstm", "polygraph_bilstm", "hier_slice_note", "hybrid_conformer"])
    cli.add_argument("--d-model", type=int, default=384)
    cli.add_argument("--d-slice", type=int, default=256)
    cli.add_argument("--n-layers", type=int, default=3)
    cli.add_argument("--n-heads", type=int, default=6)
    cli.add_argument("--dropout", type=float, default=0.35)
    cli.add_argument("--drop-path", type=float, default=0.08)
    cli.add_argument("--local-window", type=int, default=64)
    cli.add_argument("--crf-order", type=int, default=2)
    cli.add_argument("--no-physics", action="store_true")
    cli.add_argument("--no-style-film", action="store_true")
    cli.add_argument("--no-wrist-aux", action="store_true")
    cli.add_argument("--no-slice-lattice", action="store_true")
    cli.add_argument("--no-hand-role", action="store_true")
    cli.add_argument("--same-slice-barrier", type=float, default=0.0)
    cli.add_argument("--use-trigram-physics", action="store_true")
    cli.add_argument("--use-chord-trigram", action="store_true")
    cli.add_argument("--use-wrist-feedback", action="store_true")
    cli.add_argument("--use-slice-argi", action="store_true")
    cli.add_argument("--use-anatomy-film", action="store_true")
    cli.add_argument("--use-ulnar-trigram", action="store_true")
    cli.add_argument("--ulnar-cf-pt", type=Path, default=None, help="Offline counterfactual teacher .pt for dual-track ulnar training")
    cli.add_argument("--cf-prob", type=float, default=0.50)
    cli.add_argument("--cf-weight", type=float, default=0.85)
    cli.add_argument("--cf-kl-weight", type=float, default=0.35)
    cli.add_argument("--mono-reg-weight", type=float, default=0.25)
    cli.add_argument("--init-from", type=Path, default=None, help="Warm-start checkpoint (supports zero-padded trigram expansion)")
    cli.add_argument("--anatomy-lr-mult", type=float, default=1.0, help="LR multiplier for anatomy_film & physics potential modules")
    cli.add_argument("--other-slices-cache", type=Path, default=None)
    cli.add_argument("--wrist-vel-weight", type=float, default=0.5)
    cli.add_argument("--max-hands-per-source", type=str, nargs="*", default=None)
    cli.add_argument("--window", type=int, default=256)
    cli.add_argument("--batch-size", type=int, default=48)
    cli.add_argument("--epochs", type=int, default=16)
    cli.add_argument("--anneal-epochs", type=int, default=4)
    cli.add_argument("--lr", type=float, default=1.5e-3)
    cli.add_argument("--warmup-epochs", type=float, default=1.0)
    cli.add_argument("--weight-decay", type=float, default=1e-2)
    cli.add_argument("--ema-alpha", type=float, default=0.03)
    cli.add_argument("--flip-hand-p", type=float, default=0.35)
    cli.add_argument("--style-drop-p", type=float, default=0.15)
    cli.add_argument("--drop-other-p", type=float, default=0.15)
    cli.add_argument("--eval-style-id", type=int, default=2, help="Source-agnostic fixed style ID queried on all eval sets (2=engraved_general, 0=generic)")
    cli.add_argument("--eval-tta-weight", type=float, default=0.0)
    cli.add_argument("--slice-lattice-weight", type=float, default=0.25)
    cli.add_argument("--pair-weight", type=float, default=0.15)
    cli.add_argument("--held-pair-weight", type=float, default=0.20)
    cli.add_argument("--wrist-aux-weight", type=float, default=0.10)
    cli.add_argument("--distill-weight", type=float, default=0.0)
    cli.add_argument("--final-distill-weight", type=float, default=-1.0, help="If >=0, linearly anneal distill-weight to this value over anneal-epochs")
    cli.add_argument("--distill-loss", type=str, default="mse", choices=["mse", "kl", "hybrid"])
    cli.add_argument("--distill-temp", type=float, default=1.5)
    cli.add_argument("--lh-weight", type=float, default=1.0)
    cli.add_argument("--source-weights", type=str, nargs="*", default=None)
    cli.add_argument("--final-source-weights", type=str, nargs="*", default=None)
    cli.add_argument("--source-noises", type=str, nargs="*", default=None)
    cli.add_argument("--seed", type=int, default=4001)
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--num-workers", type=int, default=2)
    return cli.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(4)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    sw_start = _parse_kv_float(args.source_weights)
    sw_end = _parse_kv_float(args.final_source_weights)
    s_noises = _parse_kv_float(args.source_noises)
    max_hands = {k: int(v) for k, v in _parse_kv_float(args.max_hands_per_source).items()}
    active_srcs = set(sw_start) | set(sw_end)

    train_all: list[dict] = []
    seen_names: set[str] = set()
    dev_items: list[dict] = []
    gdev_items: list[dict] = []
    for cpath in args.cache:
        c = torch.load(cpath, map_location="cpu", weights_only=False)
        for it in c["train"]:
            nm = it["meta"]["name"]
            if nm in seen_names:
                continue
            seen_names.add(nm)
            train_all.append(it)
        if not dev_items and "dev" in c:
            dev_items = c["dev"]
        if not gdev_items and "gated_dev" in c:
            gdev_items = c["gated_dev"]

    if active_srcs:
        train_items = [
            it for it in train_all
            if sw_start.get(it["meta"].get("source", ""), 0.0) > 0
            or sw_end.get(it["meta"].get("source", ""), 0.0) > 0
        ]
    else:
        train_items = train_all
        sw_start = {it["meta"].get("source", "unknown"): 1.0 for it in train_items}

    if args.other_slices_cache and args.other_slices_cache.exists():
        os_map = torch.load(args.other_slices_cache, map_location="cpu", weights_only=False)
        n_attached = 0
        for lst in (train_items, dev_items, gdev_items):
            for it in lst:
                nm = it["meta"]["name"]
                d0 = os_map.get((nm, False))
                if d0 is not None:
                    it["orig"].update(d0)
                    n_attached += 1
                if "rev" in it:
                    d1 = os_map.get((nm, True))
                    if d1 is not None:
                        it["rev"].update(d1)
        print(f"Attached {n_attached:,} opposite-hand slice tables from {args.other_slices_cache}", flush=True)

    teacher_dict = None
    if args.teacher_logits_pt:
        teacher_dict = {}
        for tp in args.teacher_logits_pt:
            part = torch.load(tp, map_location="cpu", weights_only=False)
            teacher_dict.update(part)
            print(f"Loaded {len(part)} teacher logits from {tp}", flush=True)

    ulnar_cf_pack = None
    if args.ulnar_cf_pt and args.ulnar_cf_pt.exists():
        ulnar_cf_pack = torch.load(args.ulnar_cf_pt, map_location="cpu", weights_only=False)
        print(
            f"Loaded counterfactual ulnar teachers from {args.ulnar_cf_pt}: "
            f"{len(ulnar_cf_pack['data']):,} hands x {len(ulnar_cf_pack['profiles'])} profiles",
            flush=True,
        )

    use_physics = not args.no_physics
    use_style_film = not args.no_style_film
    use_wrist_aux = not args.no_wrist_aux
    use_slice_lattice = not args.no_slice_lattice
    disentangle_hand_role = not args.no_hand_role

    model = build_v4_model(
        arch=args.arch,
        in_dim=F_DIM,
        d_model=args.d_model,
        d_slice=args.d_slice,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
        drop_path=args.drop_path,
        local_window=args.local_window,
        crf_order=args.crf_order,
        use_physics=use_physics,
        use_style_film=use_style_film,
        use_hand_role=disentangle_hand_role,
        use_wrist_aux=use_wrist_aux,
        use_slice_lattice=use_slice_lattice,
        same_slice_barrier=args.same_slice_barrier,
        use_trigram_physics=args.use_trigram_physics,
        use_chord_trigram=args.use_chord_trigram,
        use_wrist_feedback=args.use_wrist_feedback,
        use_slice_argi=args.use_slice_argi,
        use_anatomy_film=args.use_anatomy_film,
        use_ulnar_trigram=args.use_ulnar_trigram,
    ).to(device)

    if args.init_from is not None:
        init_ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        src_sd = init_ck["state_dict"]
        dst_sd = model.state_dict()
        loaded_n = 0
        padded_keys = []
        for k, v in src_sd.items():
            if k not in dst_sd or k.startswith("physics_engine."):
                continue
            tgt = dst_sd[k]
            if v.shape == tgt.shape:
                dst_sd[k] = v.to(tgt.device, dtype=tgt.dtype)
                loaded_n += 1
            elif k.startswith("trigram_phys_pot.") and v.ndim == tgt.ndim and all(s <= t for s, t in zip(v.shape, tgt.shape)):
                expanded = torch.zeros_like(tgt)
                slices = tuple(slice(0, s) for s in v.shape)
                expanded[slices] = v.to(tgt.device, dtype=tgt.dtype)
                dst_sd[k] = expanded
                padded_keys.append(k)
                loaded_n += 1
        model.load_state_dict(dst_sd, strict=True)
        print(f"Warm-started {loaded_n} tensors from {args.init_from} (zero-padded: {padded_keys})", flush=True)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lbl_cnt = sum(int((it["orig"]["y"] > 0).sum()) for it in train_items)
    srcs = sorted({it["meta"].get("source") for it in train_items})
    print(
        f"[V4 {args.arch} d={args.d_model} L={args.n_layers} H={args.n_heads} params={n_params/1e6:.2f}M "
        f"phys={use_physics} ctrig={args.use_chord_trigram} anat={args.use_anatomy_film} utrig={args.use_ulnar_trigram} "
        f"wfb={args.use_wrist_feedback}(vel={args.wrist_vel_weight}) argi={args.use_slice_argi} style={use_style_film} "
        f"wrist={use_wrist_aux} slat={use_slice_lattice} dloss={args.distill_loss} "
        f"role={disentangle_hand_role} win={args.window} flip={args.flip_hand_p:.2f} seed={args.seed} gpu={args.gpu}] "
        f"hands={len(train_items)} labels={lbl_cnt:,} sources={srcs}",
        flush=True,
    )

    ema = deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    anat_prefixes = ("anatomy_film.", "physics_pot.", "trigram_phys_pot.")
    decay_base, nodecay_base, decay_anat, nodecay_anat = [], [], [], []
    for name_p, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_anat_p = name_p.startswith(anat_prefixes)
        if p.ndim >= 2:
            (decay_anat if is_anat_p else decay_base).append(p)
        else:
            (nodecay_anat if is_anat_p else nodecay_base).append(p)
    param_groups = []
    if decay_base:
        param_groups.append({"params": decay_base, "weight_decay": args.weight_decay, "lr_mult": 1.0})
    if nodecay_base:
        param_groups.append({"params": nodecay_base, "weight_decay": 0.0, "lr_mult": 1.0})
    if decay_anat:
        param_groups.append({"params": decay_anat, "weight_decay": args.weight_decay, "lr_mult": float(args.anatomy_lr_mult)})
    if nodecay_anat:
        param_groups.append({"params": nodecay_anat, "weight_decay": 0.0, "lr_mult": float(args.anatomy_lr_mult)})
    opt = torch.optim.AdamW(param_groups, lr=args.lr)
    ema_pairs = list(zip(ema.parameters(), model.parameters()))

    best_score = -1e9
    best_state = None
    best_metrics = {}
    t0 = time.time()
    global_step = 0
    est_total_steps = 0

    for ep in range(1, args.epochs + 1):
        ep_sw = dict(sw_start)
        ep_dw = float(args.distill_weight)
        if args.anneal_epochs > 0:
            a_start = max(1, args.epochs - args.anneal_epochs + 1)
            if ep >= a_start:
                frac = (ep - a_start + 1) / float(args.anneal_epochs)
                if sw_end:
                    for s, w_e in sw_end.items():
                        ep_sw[s] = sw_start.get(s, 0.0) + frac * (w_e - sw_start.get(s, 0.0))
                if args.final_distill_weight >= 0.0:
                    ep_dw = float(args.distill_weight) + frac * (float(args.final_distill_weight) - float(args.distill_weight))

        model.train()
        windows = prepare_v4_windows(
            train_items,
            rng,
            ep_sw,
            window=args.window,
            source_noises=s_noises,
            teacher_dict=teacher_dict,
            lh_weight=args.lh_weight,
            max_hands_per_source=max_hands,
            ulnar_cf_pack=ulnar_cf_pack,
            cf_prob=args.cf_prob,
            cf_weight=args.cf_weight,
        )
        steps_ep = max(1, (len(windows) + args.batch_size - 1) // args.batch_size)
        if est_total_steps == 0:
            est_total_steps = max(1, args.epochs * steps_ep)
        warmup_steps = int(args.warmup_epochs * steps_ep)

        loss_acc = 0.0
        comp_acc = {"crf": 0.0, "slice": 0.0, "pair": 0.0, "held": 0.0, "wrist": 0.0, "cf_kl": 0.0, "mono": 0.0}
        steps = 0
        for batch in _iter_prefetched(windows, args.batch_size, pin_memory=(device.type == "cuda"), num_workers=args.num_workers):
            if global_step < warmup_steps and warmup_steps > 0:
                lr_m = (global_step + 1) / float(warmup_steps)
            else:
                prog = min(1.0, max(0.0, (global_step - warmup_steps) / float(max(1, est_total_steps - warmup_steps))))
                lr_m = 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = args.lr * lr_m * pg.get("lr_mult", 1.0)

            loss, info = compute_v4_loss(
                model,
                batch,
                device,
                use_amp,
                flip_hand_p=args.flip_hand_p,
                disentangle_hand_role=disentangle_hand_role,
                style_drop_p=args.style_drop_p if use_style_film else 0.0,
                drop_other_p=args.drop_other_p,
                slice_lattice_weight=args.slice_lattice_weight if use_slice_lattice else 0.0,
                pair_weight=args.pair_weight,
                held_pair_weight=args.held_pair_weight,
                wrist_aux_weight=args.wrist_aux_weight if (use_wrist_aux or args.use_wrist_feedback) else 0.0,
                wrist_vel_weight=args.wrist_vel_weight if args.use_wrist_feedback else 0.0,
                distill_weight=ep_dw,
                distill_loss_type=args.distill_loss,
                distill_temp=args.distill_temp,
                cf_kl_weight=args.cf_kl_weight if ulnar_cf_pack is not None else 0.0,
                mono_reg_weight=args.mono_reg_weight if ulnar_cf_pack is not None else 0.0,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            global_step += 1
            with torch.no_grad():
                for pe, pm in ema_pairs:
                    pe.lerp_(pm, args.ema_alpha)
            loss_acc += float(loss.item())
            for k in comp_acc:
                comp_acc[k] += info[k]
            steps += 1

        # Source-agnostic evaluation on dev_v2 (and periodically gated_dev)
        eval_sid = args.eval_style_id if use_style_film else 0
        m_dev = evaluate_v4_split(
            ema, dev_items, device, style_id=eval_sid, disentangle_hand_role=disentangle_hand_role, tta_weight=args.eval_tta_weight
        )
        score = m_dev["cal_marg"] - 0.06 * m_dev["cal_nll"]
        is_best = score > best_score
        g_str = ""
        m_gdev = None
        if gdev_items and (is_best or ep == args.epochs or ep % 4 == 0):
            # Strictly evaluate gated_dev with the SAME source-agnostic style_id!
            m_gdev = evaluate_v4_split(
                ema, gdev_items, device, style_id=eval_sid, disentangle_hand_role=disentangle_hand_role, tta_weight=args.eval_tta_weight,
                temps=(m_dev["temperature"],),
            )
            g_str = f" | gated31: nll={m_gdev['cal_nll']:.4f} marg={m_gdev['cal_marg']:.2%} hsteal={m_gdev['held_steal_rate']:.2%}"

        elapsed = time.time() - t0
        tag = "*" if is_best else " "
        cf_str = (
            f" cfkl={comp_acc['cf_kl']/max(1,steps):.3f} mono={comp_acc['mono']/max(1,steps):.4f}"
            if ulnar_cf_pack is not None
            else ""
        )
        print(
            f"{tag} ep{ep:02d}/{args.epochs} ({elapsed:.0f}s) loss={loss_acc/max(1,steps):.4f} "
            f"[crf={comp_acc['crf']/max(1,steps):.3f} sl={comp_acc['slice']/max(1,steps):.3f} "
            f"hld={comp_acc['held']/max(1,steps):.3f} wr={comp_acc['wrist']/max(1,steps):.3f}{cf_str}] | "
            f"dev: nll={m_dev['cal_nll']:.4f}(T={m_dev['temperature']:.2f}) marg={m_dev['cal_marg']:.2%} "
            f"vit={m_dev['raw_vit']:.2%} cv={m_dev['chord_viol_rate']:.2%} hs={m_dev['held_steal_rate']:.2%}{g_str}",
            flush=True,
        )
        if is_best:
            best_score = score
            best_state = deepcopy(ema.state_dict())
            best_metrics = {"epoch": ep, "score": score, "dev": m_dev, "gated31": m_gdev}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "v4.0",
            "config": {
                "arch": args.arch,
                "in_dim": F_DIM,
                "d_model": args.d_model,
                "d_slice": args.d_slice,
                "n_layers": args.n_layers,
                "n_heads": args.n_heads,
                "dropout": args.dropout,
                "drop_path": args.drop_path,
                "local_window": args.local_window,
                "crf_order": args.crf_order,
                "use_physics": use_physics,
                "use_style_film": use_style_film,
                "use_wrist_aux": use_wrist_aux,
                "use_slice_lattice": use_slice_lattice,
                "disentangle_hand_role": disentangle_hand_role,
                "same_slice_barrier": float(args.same_slice_barrier),
                "use_trigram_physics": bool(args.use_trigram_physics),
                "use_chord_trigram": bool(args.use_chord_trigram),
                "use_wrist_feedback": bool(args.use_wrist_feedback),
                "use_slice_argi": bool(args.use_slice_argi),
                "use_anatomy_film": bool(args.use_anatomy_film),
                "use_ulnar_trigram": bool(args.use_ulnar_trigram),
                "supports_anatomy": bool(args.use_anatomy_film or args.use_ulnar_trigram),
                "eval_style_id": args.eval_style_id if use_style_film else 0,
                "eval_tta_weight": args.eval_tta_weight,
            },
            "state_dict": best_state,
            "temperature": best_metrics["dev"]["temperature"],
            "metrics": best_metrics,
            "seed": args.seed,
            "source_weights": sw_start,
            "final_source_weights": sw_end,
        },
        args.output,
    )
    print(f"Saved V4 best checkpoint -> {args.output}: dev_marg={best_metrics['dev']['cal_marg']:.2%}, dev_nll={best_metrics['dev']['cal_nll']:.4f}", flush=True)


if __name__ == "__main__":
    main()
