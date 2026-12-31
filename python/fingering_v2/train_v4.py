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
import hashlib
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
from chord_lattice_2nd import decode_slice_lattice_2nd_np, partial_slice_lattice_2nd_crf_loss  # noqa: E402
from crf import (  # noqa: E402
    crf_25_marginals_np,
    crf_25_viterbi_np,
    crf_125_marginals_np,
    crf_125_viterbi_np,
    partial_crf_25_loss,
    partial_crf_125_bag_loss,
    partial_crf_125_loss,
)
from features import F_DIM, SEM_METER_KEY_IDX, SEM_SLUR_VOICE_IDX  # noqa: E402
from models.heads import compute_pair_rel_features  # noqa: E402
from models.slice_argi import OTHER_SLICE_DIM, slice_other_hand_for_window  # noqa: E402
from models.v4_architectures import V4FingeringBase, build_v4_model  # noqa: E402

HEALTHY_GPUS = {0, 1, 2, 3, 4, 6, 7}
POS_TIME_COLS = [2, 9, 37, 73, 74, 87, 88, 222, 228]
SIGNED_GAP_COLS = [11, 39, 114, 130]


def _sem_cols_for_mode(sem_mode: str) -> tuple[tuple[int, ...], bool]:
    m = str(sem_mode).lower()
    if m == "meter_key":
        return SEM_METER_KEY_IDX, False
    if m == "slur_voice":
        return SEM_SLUR_VOICE_IDX, True
    if m == "all":
        return tuple(range(24)), True
    return (), False


def _rebuild_voice_edges_with_ids(enc: dict, voice_ids_ord: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    starts = enc["slice_starts"]
    ends = enc["slice_ends"]
    midis = enc["midis"]
    nsl = len(starts)
    vu: list[int] = []
    vv: list[int] = []
    for s_idx in range(nsl - 1):
        st0, en0 = int(starts[s_idx]), int(ends[s_idx])
        st1, en1 = int(starts[s_idx + 1]), int(ends[s_idx + 1])
        k0, k1 = en0 - st0, en1 - st1
        if k0 == 1 and k1 == 1:
            vu.append(st0)
            vv.append(st1)
            continue
        both_chords = k0 >= 2 and k1 >= 2
        m0_min, m0_max = int(midis[st0:en0].min()), int(midis[st0:en0].max())
        m1_min, m1_max = int(midis[st1:en1].min()), int(midis[st1:en1].max())
        disjoint = both_chords and (m1_max <= m0_min or m1_min >= m0_max)
        for j in range(k1):
            best_i = -1
            vj = int(voice_ids_ord[st1 + j])
            if vj > 0:
                same_v = [i for i in range(k0) if int(voice_ids_ord[st0 + i]) == vj]
                if same_v:
                    best_i = min(same_v, key=lambda i: abs(int(midis[st0 + i]) - int(midis[st1 + j])))
            if best_i < 0:
                if both_chords and k0 == k1:
                    best_i = j
                elif disjoint:
                    best_i = round(j * (k0 - 1) / max(1, k1 - 1))
                else:
                    best_i = int(np.argmin(np.abs(midis[st0:en0] - midis[st1 + j])))
            vu.append(st0 + best_i)
            vv.append(st1 + j)
    return np.asarray(vu, dtype=np.int64), np.asarray(vv, dtype=np.int64)


def _attach_score_semantics(items: list[dict], sem_dict: dict[str, dict], sem_mode: str) -> tuple[int, int]:
    cols, use_voice_edges = _sem_cols_for_mode(sem_mode)
    if not cols:
        return 0, len(items)
    c_idx = np.asarray(cols, dtype=np.int64)
    matched = 0
    for it in items:
        nm = it["meta"]["name"]
        rec = sem_dict.get(nm)
        orig = it["orig"]
        n = len(orig["x"])
        sem_sub = np.zeros((n, len(cols)), dtype=np.float16)
        if rec is not None and len(rec["sem"]) == n:
            ord_idx = orig["order"]
            sem_sub = rec["sem"][ord_idx][:, c_idx].astype(np.float16, copy=False)
            matched += 1
            if use_voice_edges and "voice_ids" in rec and len(rec["voice_ids"]) == n:
                vids_ord = rec["voice_ids"][ord_idx]
                vu, vv = _rebuild_voice_edges_with_ids(orig, vids_ord)
                orig["voice_u"] = vu
                orig["voice_v"] = vv
        orig["x"] = np.concatenate([orig["x"][:, :F_DIM], sem_sub], axis=-1)
        if "rev" in it:
            rev = it["rev"]
            z_rev = np.zeros((len(rev["x"]), len(cols)), dtype=np.float16)
            rev["x"] = np.concatenate([rev["x"][:, :F_DIM], z_rev], axis=-1)
    return matched, len(items)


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
    if "clamped_q" in enc and enc["clamped_q"] is not None:
        sub["clamped_q"] = enc["clamped_q"][start:end]
        cqp = enc["clamped_qp"][start:end].copy()
        if len(cqp) > 0:
            cqp[-1] = 0.0
        sub["clamped_qp"] = cqp
        sub["clamped_dens"] = enc.get("clamped_dens", 1.0)
    if "y_bag" in enc and enc["y_bag"] is not None:
        sub["y_bag"] = enc["y_bag"][:, start:end]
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
    x_dim = int(items[0][0]["x"].shape[-1])

    x = torch.zeros((B, T, x_dim), dtype=torch.float32)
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
    has_clamped = any(it[0].get("clamped_q") is not None for it in items)
    clamped_q = torch.zeros((B, T, 5), dtype=torch.float32) if has_clamped else None
    clamped_qp = torch.zeros((B, T, 5, 5), dtype=torch.float32) if has_clamped else None
    clamped_mask = torch.zeros((B, T), dtype=torch.bool) if has_clamped else None
    clamped_dens = torch.ones(B, dtype=torch.float32) if has_clamped else None
    has_bag = any(it[0].get("y_bag") is not None for it in items)
    if has_bag:
        k_max = max((int(it[0]["y_bag"].shape[0]) if it[0].get("y_bag") is not None else 1) for it in items)
        y_bag = torch.zeros((B, k_max, T), dtype=torch.long)
        bag_k = torch.ones(B, dtype=torch.long)
    else:
        y_bag = None
        bag_k = None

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
        if clamped_q is not None and clamped_qp is not None and clamped_mask is not None and clamped_dens is not None:
            cq_e = enc.get("clamped_q")
            if cq_e is not None:
                clamped_q[b, :n] = torch.from_numpy(np.asarray(cq_e, dtype=np.float32))
                cqp_e = enc.get("clamped_qp")
                if cqp_e is not None and len(cqp_e) == n:
                    clamped_qp[b, :n] = torch.from_numpy(np.asarray(cqp_e, dtype=np.float32))
                clamped_mask[b, :n] = True
                clamped_dens[b] = float(enc.get("clamped_dens", 1.0))
        if y_bag is not None and bag_k is not None:
            yb_e = enc.get("y_bag")
            if yb_e is not None and len(yb_e) >= 1:
                kb = int(yb_e.shape[0])
                y_bag[b, :kb, :n] = torch.from_numpy(np.asarray(yb_e, dtype=np.int64))
                bag_k[b] = kb
            else:
                y_bag[b, 0, :n] = y[b, :n]
                bag_k[b] = 1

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
    if clamped_q is not None and clamped_qp is not None and clamped_mask is not None and clamped_dens is not None:
        out["clamped_q"] = clamped_q
        out["clamped_qp"] = clamped_qp
        out["clamped_mask"] = clamped_mask
        out["clamped_dens"] = clamped_dens
    if y_bag is not None and bag_k is not None:
        out["y_bag"] = y_bag
        out["bag_k"] = bag_k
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
    clamped_dict: dict[str, dict] | None = None,
    bag_dict: dict[str, np.ndarray] | None = None,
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
        c_rec = clamped_dict.get(name) if clamped_dict is not None else None
        b_arr = bag_dict.get(name) if bag_dict is not None else None

        can_rev = allow_reverse and ("rev" in item)
        rev_p = 0.20 if (t_lg is not None or c_rec is not None or b_arr is not None) else 0.40
        use_rev = can_rev and (rng.random() < rev_p)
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
            c_rec = None
            b_arr = None
        if t_lg is not None and len(t_lg) == len(enc["x"]):
            enc["teacher_logits"] = t_lg
        if c_rec is not None and len(c_rec["q"]) == len(enc["x"]):
            n_c = len(enc["x"])
            enc["clamped_q"] = c_rec["q"]
            qp_pad = np.zeros((n_c, 5, 5), dtype=np.float16)
            if n_c > 1 and len(c_rec["qp"]) == n_c - 1:
                qp_pad[: n_c - 1] = c_rec["qp"]
            enc["clamped_qp"] = qp_pad
            enc["clamped_dens"] = float(c_rec.get("dens", 1.0))
        if b_arr is not None and b_arr.shape[1] == len(enc["x"]):
            enc["y_bag"] = b_arr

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
    clamped_edge_weight: float = 0.0,
    clamped_intra: bool = True,
    clamped_crf_kl_weight: float = 0.0,
    clamped_max_dens: float = 0.60,
    metadata_drop_p: float = 0.0,
    shift_gate_weight: float = 0.10,
    wta_tau: float = 0.5,
    router_ce_weight: float = 0.05,
    mode_balance_weight: float = 0.02,
    slice_trans2_l2: float = 1e-3,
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
        if metadata_drop_p > 0.0 and bx.shape[-1] > F_DIM:
            m_drop = torch.rand(B, 1, 1, device=device) < float(metadata_drop_p)
            bx = bx.clone()
            bx[:, :, F_DIM:] = bx[:, :, F_DIM:].masked_fill(m_drop, 0.0)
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
    slice_trans2 = out.get("slice_trans2")
    wrist_pred = out["wrist_pred"]
    mode_crf_logits = out.get("mode_crf_logits")
    mode_router_logits = out.get("mode_router_logits")
    black = bx[:, :, 1]

    # 1. Exact primary 125-dim (or 25-dim) note-level partial CRF loss (supports multi-ref Bag-CRF & K-mode WTA)
    loss_router = crf_f.sum() * 0.0
    loss_mode_bal = crf_f.sum() * 0.0
    if batch.get("has_labels", True):
        if mode_crf_logits is not None and mode_router_logits is not None:
            K = mode_crf_logits.shape[1]
            losses_k: list[torch.Tensor] = []
            cnts_k: list[torch.Tensor] = []
            for k_i in range(K):
                lg_k = mode_crf_logits[:, k_i].float()
                if lg_k.shape[-1] == 125:
                    if "y_bag" in batch and "bag_k" in batch:
                        by_bag = batch["y_bag"].to(device, non_blocking=True)
                        b_bag_k = batch["bag_k"].to(device, non_blocking=True)
                        lk, ck = partial_crf_125_bag_loss(
                            lg_k, by_bag, b_bag_k, bval, noise=bns, all_valid=all_valid, return_per_example=True
                        )
                    else:
                        lk, ck = partial_crf_125_loss(
                            lg_k, by, bval, noise=bns, all_valid=all_valid, return_per_example=True
                        )
                else:
                    lk, ck = partial_crf_25_loss(
                        lg_k, by, bval, noise=bns, all_valid=all_valid, return_per_example=True
                    )
                losses_k.append(lk)
                cnts_k.append(ck)
            L_stack = torch.stack(losses_k, dim=1)  # (B, K)
            per_ex_cnt = cnts_k[0]
            L_per_tok = L_stack / per_ex_cnt.clamp_min(1.0).unsqueeze(1)
            q_wta = F.softmax(-L_per_tok.detach() / max(0.05, float(wta_tau)), dim=-1)
            per_ex_loss = (q_wta * L_stack).sum(dim=-1)
            w_eff = bw.float().view(B) * (per_ex_cnt > 0).float()
            loss_crf = (per_ex_loss * w_eff).sum() / (per_ex_cnt * w_eff).sum().clamp_min(1.0)

            best_k_gt = L_per_tok.detach().argmin(dim=-1)
            has_lbl_b = per_ex_cnt > 0
            if has_lbl_b.any():
                r_ce = F.cross_entropy(mode_router_logits.float(), best_k_gt, reduction="none")
                loss_router = (r_ce * w_eff).sum() / w_eff.sum().clamp_min(1.0)
            p_bar = F.softmax(mode_router_logits.float(), dim=-1).mean(dim=0).clamp_min(1e-6)
            loss_mode_bal = (p_bar * (p_bar * float(K)).log()).sum()
            crf_f = mode_crf_logits[torch.arange(B, device=device), best_k_gt].float()
        elif crf_f.shape[-1] == 125:
            if "y_bag" in batch and "bag_k" in batch:
                by_bag = batch["y_bag"].to(device, non_blocking=True)
                b_bag_k = batch["bag_k"].to(device, non_blocking=True)
                loss_crf = partial_crf_125_bag_loss(
                    crf_f, by_bag, b_bag_k, bval, noise=bns, sample_weights=bw, all_valid=all_valid
                )
            else:
                loss_crf = partial_crf_125_loss(crf_f, by, bval, noise=bns, sample_weights=bw, all_valid=all_valid)
        else:
            loss_crf = partial_crf_25_loss(crf_f, by, bval, noise=bns, sample_weights=bw, all_valid=all_valid)
    else:
        loss_crf = crf_f.sum() * 0.0

    b_cq = batch["clamped_q"].to(device, non_blocking=True).float() if "clamped_q" in batch else None
    b_cqp = batch["clamped_qp"].to(device, non_blocking=True).float() if "clamped_qp" in batch else None
    b_cmask = batch["clamped_mask"].to(device, non_blocking=True) if "clamped_mask" in batch else None
    b_cdens = batch["clamped_dens"].to(device, non_blocking=True).float() if "clamped_dens" in batch else None

    # Helper to compute physics-informed pairwise edge logits & supervised (+ anchor-clamped soft) CE loss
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

        yu, yv = by[eb, eu], by[eb, ev]
        pm = (yu > 0) & (yv > 0)
        use_soft = (clamped_edge_weight > 0.0) and (b_cq is not None) and (b_cmask is not None) and (clamped_intra or not is_same_sl)
        sm_c = ((~pm) & b_cmask[eb, eu] & b_cmask[eb, ev]) if use_soft else None

        ce_loss = crf_f.sum() * 0.0
        if pm.any() or (sm_c is not None and sm_c.any()):
            if crf_f.shape[-1] == 125:
                u_prox = torch.logsumexp(crf_f.detach().view(*crf_f.shape[:2], 5, 5, 5), dim=(2, 3))
            else:
                u_prox = torch.logsumexp(crf_f.detach().view(*crf_f.shape[:2], 5, 5), dim=2)
            u_prox = u_prox - u_prox.mean(dim=-1, keepdim=True)

            loss_num = crf_f.sum() * 0.0
            loss_den = crf_f.new_tensor(0.0)
            if pm.any():
                joint = (u_prox[eb[pm], eu[pm], :, None] + u_prox[eb[pm], ev[pm], None, :]).view(-1, 25) + lg25_f[pm]
                tgt = (yu[pm] - 1) * 5 + (yv[pm] - 1)
                ce = F.cross_entropy(joint, tgt, reduction="none", label_smoothing=0.005)
                pw = bw[eb[pm]]
                loss_num = loss_num + (ce * pw).sum()
                loss_den = loss_den + pw.sum()

            if sm_c is not None and sm_c.any():
                ebs, eus, evs = eb[sm_c], eu[sm_c], ev[sm_c]
                qu = b_cq[ebs, eus]
                qv = b_cq[ebs, evs]
                e_conf = qu.amax(dim=-1) * qv.amax(dim=-1)
                hi = e_conf >= 0.70
                if hi.any():
                    ebs, eus, evs = ebs[hi], eus[hi], evs[hi]
                    qu, qv, e_conf = qu[hi], qv[hi], e_conf[hi]
                    q_out = qu[:, :, None] * qv[:, None, :]  # (E_hi, 5, 5)
                    if is_held:
                        diff_m = (bmid[ebs, eus] != bmid[ebs, evs]).view(-1, 1, 1)
                        not_eye = (1.0 - torch.eye(5, device=device, dtype=torch.float32)).unsqueeze(0)
                        q_out = torch.where(diff_m, q_out * not_eye, q_out)
                    elif is_same_sl:
                        tri_u = torch.triu(torch.ones((5, 5), device=device, dtype=torch.float32), diagonal=1).unsqueeze(0)
                        q_out = q_out * tri_u
                    q_out = q_out / q_out.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
                    if b_cqp is not None:
                        is_adj = (evs == eus + 1) & (b_cqp[ebs, eus].sum(dim=(-2, -1)) > 0.5)
                        q_tgt = torch.where(is_adj[:, None, None], b_cqp[ebs, eus], q_out).reshape(-1, 25)
                    else:
                        q_tgt = q_out.reshape(-1, 25)
                    q_tgt = q_tgt / q_tgt.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                    joint_s = (u_prox[ebs, eus, :, None] + u_prox[ebs, evs, None, :]).view(-1, 25) + lg25_f[sm_c][hi]
                    ce_s = -(q_tgt * F.log_softmax(joint_s, dim=-1)).sum(dim=-1)
                    sw_e = bw[ebs] * (float(clamped_edge_weight) * e_conf.pow(2))
                    loss_num = loss_num + (ce_s * sw_e).sum()
                    loss_den = loss_den + sw_e.sum()

            if float(loss_den.item()) > 0.0:
                ce_loss = loss_num / loss_den.clamp_min(1.0)
        return (eb, eu, ev, lg25_f), ce_loss

    v_pack, loss_voice = _eval_edges(model.voice_pair_head, vb, vu, vv, is_same_sl=False, is_held=False)
    i_pack, loss_intra = _eval_edges(model.intra_pair_head, ib, iu, iv, is_same_sl=True, is_held=False)
    h_pack, loss_held = _eval_edges(model.held_pair_head, hb, hu, hv, is_same_sl=False, is_held=True)

    # 2. Exact 10-State Monotonic Slice-Level Chord-Lattice CRF Loss (1st-order or exact 2nd-order)
    loss_slice = crf_f.sum() * 0.0
    if slice_unary is not None and slice_lattice_weight > 0 and batch.get("has_labels", True):
        if slice_trans2 is not None:
            loss_slice = partial_slice_lattice_2nd_crf_loss(
                slice_unary.float(),
                bsl,
                bval,
                by,
                trans2=slice_trans2,
                noise=bns,
                sample_weights=bw,
                intra_edge_scores=i_pack,
                voice_edge_scores=v_pack,
                held_edge_scores=h_pack,
            )
        else:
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

    # 3. Continuous 3D MuJoCo Wrist Trajectory Auxiliary Loss (+ W2.2 HandFrameShiftGate BCE)
    loss_wrist = crf_f.sum() * 0.0
    loss_shift = crf_f.sum() * 0.0
    sl_w_preds = out.get("slice_wrist_preds")
    sl_geom = out.get("sl_geom")
    shift_logits_list = out.get("shift_logits")
    need_sl_wrist_tgt = (
        sl_geom is not None
        and model.physics_engine is not None
        and (
            (sl_w_preds is not None and wrist_aux_weight > 0)
            or (shift_logits_list is not None and shift_gate_weight > 0)
        )
    )
    if need_sl_wrist_tgt:
        sl_idx, sl_pos, sl_t, sl_valid, sl_cnt = sl_geom
        M = sl_pos.shape[1]
        tgt_sl_w, sl_lbl_m = model.physics_engine.compute_slice_target_wrist_pose(
            bpos, black, by, sl_idx, sl_pos, M
        )
        sl_lbl_m = sl_lbl_m & sl_valid
        sl_w_conf = sl_lbl_m.float()
        if clamped_edge_weight > 0.0 and b_cq is not None and b_cmask is not None:
            b_idx_w = (black > 0.5).long()
            sw_tbl = model.physics_engine.single_wrist_rel[:, b_idx_w, :].permute(1, 2, 0, 3).float()  # (B, T, 5, 4)
            wx_soft_n = bpos.float() * 0.5 + (b_cq * (sw_tbl[..., 0] / (23.5 / 1000.0))).sum(dim=-1)
            wy_soft_n = (b_cq * ((sw_tbl[..., 1] - 0.24) / 0.05)).sum(dim=-1)
            conf_n = b_cq.amax(dim=-1) * (bval & b_cmask).float()
            cm_f = (bval & b_cmask).float()
            sl_cm = bpos.new_zeros((B, M), dtype=torch.float32)
            sl_wx_s = bpos.new_zeros((B, M), dtype=torch.float32)
            sl_wy_s = bpos.new_zeros((B, M), dtype=torch.float32)
            sl_cf = bpos.new_zeros((B, M), dtype=torch.float32)
            sl_cm.scatter_add_(1, sl_idx, cm_f)
            sl_wx_s.scatter_add_(1, sl_idx, wx_soft_n * cm_f)
            sl_wy_s.scatter_add_(1, sl_idx, wy_soft_n * cm_f)
            sl_cf.scatter_add_(1, sl_idx, conf_n)
            denom_s = sl_cm.clamp_min(1.0)
            sl_conf_mean = sl_cf / denom_s
            sl_soft_ok = (~sl_lbl_m) & sl_valid & (sl_cm > 0.5) & (sl_conf_mean >= 0.78)
            if sl_soft_ok.any():
                soft_dwx = (sl_wx_s / denom_s - sl_pos.float() * 0.5).clamp(-4.0, 4.0)
                soft_wy = (sl_wy_s / denom_s).clamp(-3.0, 3.0)
                tgt_soft_w = torch.stack([soft_dwx, soft_wy], dim=-1)
                tgt_sl_w = torch.where(sl_lbl_m.unsqueeze(-1), tgt_sl_w, tgt_soft_w)
                sl_w_conf = torch.where(
                    sl_lbl_m,
                    torch.ones_like(sl_conf_mean),
                    float(clamped_edge_weight) * sl_conf_mean.pow(2) * sl_soft_ok.float(),
                )
                sl_lbl_m = sl_lbl_m | sl_soft_ok
        if sl_lbl_m.any():
            w_sl_tok = bw[:, None] * sl_w_conf
            w_sl_den = w_sl_tok.sum().clamp_min(1.0)
            tgt_wx_abs = sl_pos.float() * 0.5 + tgt_sl_w[..., 0]
            tgt_wy = tgt_sl_w[..., 1]
            pair_m = (sl_lbl_m[:, 1:] & sl_lbl_m[:, :-1]) if M > 1 else None
            if sl_w_preds is not None and wrist_aux_weight > 0:
                has_vel = (wrist_vel_weight > 0.0) and (M > 1)
                if has_vel and pair_m is not None:
                    dt_sl = (sl_t[:, 1:] - sl_t[:, :-1]).float().clamp_min(0.05) + 0.10
                    tgt_vx = (tgt_wx_abs[:, 1:] - tgt_wx_abs[:, :-1]) / dt_sl / 10.0
                    tgt_vy = (tgt_wy[:, 1:] - tgt_wy[:, :-1]) / dt_sl / 10.0
                    w_pair = bw[:, None] * torch.minimum(sl_w_conf[:, 1:], sl_w_conf[:, :-1]) * pair_m.float()
                    w_pair_den = w_pair.sum().clamp_min(1.0)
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
            if shift_logits_list is not None and shift_gate_weight > 0 and pair_m is not None and pair_m.any():
                tgt_shift = ((tgt_wx_abs[:, 1:] - tgt_wx_abs[:, :-1]).abs() > 0.75).float()
                w_sh = bw[:, None] * torch.minimum(sl_w_conf[:, 1:], sl_w_conf[:, :-1]) * pair_m.float()
                w_sh_den = w_sh.sum().clamp_min(1.0)
                acc_sh = crf_f.sum() * 0.0
                for sh_lg in shift_logits_list:
                    bce = F.binary_cross_entropy_with_logits(sh_lg.float(), tgt_shift, reduction="none")
                    acc_sh = acc_sh + (bce * w_sh).sum() / w_sh_den
                loss_shift = acc_sh / float(len(shift_logits_list))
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

    # 4a. Anchor-Clamped Soft-EM CRF KL on unlabeled notes of partial-label sources (<60% density)
    loss_clamped_kl = crf_f.sum() * 0.0
    if clamped_crf_kl_weight > 0.0 and b_cq is not None and b_cmask is not None and b_cdens is not None:
        partial_src_m = (b_cdens < float(clamped_max_dens)).unsqueeze(1)  # (B, 1)
        conf_tok = b_cq.amax(dim=-1)
        u_em_mask = (by == 0) & bval & b_cmask & partial_src_m & (conf_tok >= 0.80)
        if u_em_mask.any():
            if crf_f.shape[-1] == 125:
                u_s = torch.logsumexp(crf_f.view(*crf_f.shape[:2], 5, 5, 5), dim=(2, 3))
            else:
                u_s = torch.logsumexp(crf_f.view(*crf_f.shape[:2], 5, 5), dim=2)
            log_ps = F.log_softmax(u_s, dim=-1)
            q_safe = b_cq.clamp_min(1e-6)
            q_safe = q_safe / q_safe.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            kl_u = (q_safe * (q_safe.log() - log_ps)).sum(dim=-1)
            if slice_unary is not None:
                log_su = F.log_softmax(slice_unary.float(), dim=-1)
                kl_u = 0.70 * kl_u + 0.30 * (q_safe * (q_safe.log() - log_su)).sum(dim=-1)
            w_u = bw[:, None] * conf_tok.pow(2) * u_em_mask.float()
            loss_clamped_kl = loss_clamped_kl + (kl_u * w_u).sum() / w_u.sum().clamp_min(1.0)
        if b_cqp is not None and crf_f.shape[1] > 1:
            p_conf = conf_tok[:, :-1] * conf_tok[:, 1:]
            p_unlbl = (by[:, :-1] == 0) | (by[:, 1:] == 0)
            p_valid = bval[:, :-1] & bval[:, 1:] & b_cmask[:, :-1] & b_cmask[:, 1:] & partial_src_m
            p_em_mask = p_unlbl & p_valid & (p_conf >= 0.75) & (b_cqp[:, :-1].sum(dim=(-2, -1)) > 0.5)
            if p_em_mask.any():
                if crf_f.shape[-1] == 125:
                    p25_s = torch.logsumexp(crf_f[:, 1:].view(B, -1, 5, 5, 5), dim=2).reshape(B, -1, 25)
                else:
                    p25_s = crf_f[:, 1:]
                log_pp = F.log_softmax(p25_s, dim=-1)
                qp_safe = b_cqp[:, :-1].reshape(B, -1, 25).clamp_min(1e-6)
                qp_safe = qp_safe / qp_safe.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                kl_p = (qp_safe * (qp_safe.log() - log_pp)).sum(dim=-1)
                w_p = bw[:, None] * p_conf.pow(2) * p_em_mask.float()
                loss_clamped_kl = loss_clamped_kl + 0.5 * ((kl_p * w_p).sum() / w_p.sum().clamp_min(1.0))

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
    if slice_trans2 is not None and slice_trans2_l2 > 0:
        reg = reg + float(slice_trans2_l2) * slice_trans2.float().pow(2).mean()

    total = (
        loss_crf
        + slice_lattice_weight * loss_slice
        + pair_weight * (loss_voice + loss_intra)
        + held_pair_weight * loss_held
        + wrist_aux_weight * loss_wrist
        + shift_gate_weight * loss_shift
        + router_ce_weight * loss_router
        + mode_balance_weight * loss_mode_bal
        + distill_weight * loss_distill
        + clamped_crf_kl_weight * loss_clamped_kl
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
        "shift": float(loss_shift.detach().item()),
        "router": float(loss_router.detach().item()),
        "clamped_kl": float(loss_clamped_kl.detach().item()),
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

    def _run_chunk(sub: dict, flip: bool) -> dict[str, np.ndarray | None]:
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
        return {
            "h": o["h"][0].float().cpu().numpy(),
            "lg": o["crf_logits"][0].float().cpu().numpy(),
            "su": o["slice_unary"][0].float().cpu().numpy() if o["slice_unary"] is not None else None,
            "st2": o["slice_trans2"][0].float().cpu().numpy() if o.get("slice_trans2") is not None else None,
            "m_lg": o["mode_crf_logits"][0].float().cpu().numpy() if o.get("mode_crf_logits") is not None else None,
            "r_lg": o["mode_router_logits"][0].float().cpu().numpy() if o.get("mode_router_logits") is not None else None,
        }

    st2_out = None
    if n <= max_chunk:
        c0 = _run_chunk(enc, flip=False)
        if tta_weight > 0.0:
            c1 = _run_chunk(enc, flip=True)
            h_out = (1.0 - tta_weight) * c0["h"] + tta_weight * c1["h"]
            if c0["m_lg"] is not None and c1["m_lg"] is not None and c0["r_lg"] is not None and c1["r_lg"] is not None:
                r_mix = (1.0 - tta_weight) * c0["r_lg"] + tta_weight * c1["r_lg"]
                k_star = int(np.argmax(r_mix))
                lg_out = (1.0 - tta_weight) * c0["m_lg"][k_star] + tta_weight * c1["m_lg"][k_star]
            else:
                lg_out = (1.0 - tta_weight) * c0["lg"] + tta_weight * c1["lg"]
            su_out = ((1.0 - tta_weight) * c0["su"] + tta_weight * c1["su"]) if (c0["su"] is not None and c1["su"] is not None) else c0["su"]
            st2_out = ((1.0 - tta_weight) * c0["st2"] + tta_weight * c1["st2"]) if (c0["st2"] is not None and c1["st2"] is not None) else c0["st2"]
        else:
            h_out, lg_out, su_out, st2_out = c0["h"], c0["lg"], c0["su"], c0["st2"]
    else:
        stride = max_chunk - 2 * overlap
        h_sum = np.zeros((n, model.repr_dim), dtype=np.float32)
        lg_sum = np.zeros((n, out_dim), dtype=np.float32)
        su_sum = np.zeros((n, 5), dtype=np.float32) if model.slice_unary_head is not None else None
        has_modes = model.multi_mode_head is not None
        m_lg_sum = np.zeros((model.num_modes, n, out_dim), dtype=np.float32) if has_modes else None
        r_lg_sum = np.zeros((model.num_modes,), dtype=np.float32) if has_modes else None
        w_sum = np.zeros((n, 1), dtype=np.float32)

        sids_all = enc["slice_ids"]
        _, sl_starts_all = np.unique(sids_all, return_index=True)
        n_slices_all = len(sl_starts_all)
        note_to_sl = np.searchsorted(sl_starts_all, np.arange(n), side="right") - 1
        st2_sum = np.zeros((n_slices_all, 10, 10, 10), dtype=np.float32) if model.slice_lattice_2nd_head is not None else None
        st2_wsum = np.zeros((n_slices_all, 1, 1, 1), dtype=np.float32) if st2_sum is not None else None

        st = 0
        while st < n:
            # Snap chunk boundaries to slice boundaries when 2nd-order slice lattice is active
            if st2_sum is not None and st > 0:
                st = int(sl_starts_all[note_to_sl[st]])
            en = min(n, st + max_chunk)
            if st2_sum is not None and en < n:
                sl_en = int(note_to_sl[en])
                if sl_starts_all[sl_en] > st:
                    en = int(sl_starts_all[sl_en])
            sub = _slice_v4(enc, st, en)
            c0 = _run_chunk(sub, flip=False)
            hc, lgc, suc, st2c, mlc, rlc = c0["h"], c0["lg"], c0["su"], c0["st2"], c0["m_lg"], c0["r_lg"]
            if tta_weight > 0.0:
                c1 = _run_chunk(sub, flip=True)
                hc = (1.0 - tta_weight) * hc + tta_weight * c1["h"]
                lgc = (1.0 - tta_weight) * lgc + tta_weight * c1["lg"]
                if suc is not None and c1["su"] is not None:
                    suc = (1.0 - tta_weight) * suc + tta_weight * c1["su"]
                if st2c is not None and c1["st2"] is not None:
                    st2c = (1.0 - tta_weight) * st2c + tta_weight * c1["st2"]
                if mlc is not None and c1["m_lg"] is not None:
                    mlc = (1.0 - tta_weight) * mlc + tta_weight * c1["m_lg"]
                if rlc is not None and c1["r_lg"] is not None:
                    rlc = (1.0 - tta_weight) * rlc + tta_weight * c1["r_lg"]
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
            if m_lg_sum is not None and mlc is not None and r_lg_sum is not None and rlc is not None:
                m_lg_sum[:, st:en] += mlc * w[None, :, :]
                r_lg_sum += rlc * float(ln)
            if su_sum is not None and suc is not None:
                su_sum[st:en] += suc * w
            if st2_sum is not None and st2_wsum is not None and st2c is not None:
                sl0 = int(note_to_sl[st])
                m_c = st2c.shape[0]
                wsl = np.ones((m_c, 1, 1, 1), dtype=np.float32)
                if st > 0 and m_c > 4:
                    wsl[: min(24, m_c), 0, 0, 0] *= np.linspace(0.05, 1.0, min(24, m_c), dtype=np.float32)
                if en < n and m_c > 4:
                    wsl[-min(24, m_c) :, 0, 0, 0] *= np.linspace(1.0, 0.05, min(24, m_c), dtype=np.float32)
                st2_sum[sl0 : sl0 + m_c] += st2c * wsl
                st2_wsum[sl0 : sl0 + m_c] += wsl
            w_sum[st:en] += w
            if en == n:
                break
            st += max(1, stride)
        h_out = h_sum / np.maximum(1e-6, w_sum)
        if m_lg_sum is not None and r_lg_sum is not None:
            k_glob = int(np.argmax(r_lg_sum))
            lg_out = m_lg_sum[k_glob] / np.maximum(1e-6, w_sum)
        else:
            lg_out = lg_sum / np.maximum(1e-6, w_sum)
        su_out = (su_sum / np.maximum(1e-6, w_sum)) if su_sum is not None else None
        st2_out = (st2_sum / np.maximum(1e-6, st2_wsum)) if (st2_sum is not None and st2_wsum is not None) else None

    return {"h": h_out, "crf_logits": lg_out, "slice_unary": su_out, "slice_trans2": st2_out}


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
    sl2_cache = []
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
        if model.use_slice_lattice_2nd and out.get("slice_unary") is not None and out.get("slice_trans2") is not None:
            h_t = torch.from_numpy(out["h"]).to(device)
            bpos_e = torch.from_numpy(enc["pos"]).to(device)
            bmid_e = torch.from_numpy(enc["midis"]).to(device)
            bt_e = torch.from_numpy(enc["t_sec"]).to(device)
            bdur_e = torch.from_numpy(enc["dur_sec"]).to(device)
            blk_e = torch.from_numpy(enc["x"][:, 1]).to(device)
            def _sc_e(head, eu_np, ev_np, is_sl, is_h):
                if len(eu_np) == 0:
                    return np.zeros((0, 25), dtype=np.float64)
                eu_t = torch.from_numpy(eu_np.astype(np.int64, copy=False)).to(device)
                ev_t = torch.from_numpy(ev_np.astype(np.int64, copy=False)).to(device)
                rel_e = compute_pair_rel_features(
                    bpos_e[eu_t], bpos_e[ev_t], bmid_e[eu_t], bmid_e[ev_t],
                    bt_e[eu_t], bt_e[ev_t], blk_e[eu_t], blk_e[ev_t], dur_u=bdur_e[eu_t],
                )
                phi_e = None
                if model.physics_engine is not None and model.use_physics:
                    sm_e = torch.full((len(eu_t),), 1.0 if is_sl else 0.0, device=device)
                    hm_e = torch.full((len(eu_t),), 1.0 if is_h else 0.0, device=device)
                    phi_e = model.physics_engine.compute_pair_physics(
                        bpos_e[eu_t], bpos_e[ev_t], bmid_e[eu_t], bmid_e[ev_t],
                        blk_e[eu_t], blk_e[ev_t], bt_e[eu_t], bt_e[ev_t],
                        dur_u=bdur_e[eu_t], same_slice_mask=sm_e, held_overlap_mask=hm_e,
                    )
                return head(h_t[eu_t], h_t[ev_t], rel_e, phi_phys=phi_e).float().cpu().numpy().astype(np.float64)
            sids_e = enc["slice_ids"]
            _, st_e = np.unique(sids_e, return_index=True)
            en_e = np.append(st_e[1:], len(sids_e))
            ip_e = _sc_e(model.intra_pair_head, enc["intra_u"], enc["intra_v"], True, False)
            vp_e = _sc_e(model.voice_pair_head, enc["voice_u"], enc["voice_v"], False, False)
            hp_e = _sc_e(model.held_pair_head, enc.get("held_u", np.zeros(0, np.int64)), enc.get("held_v", np.zeros(0, np.int64)), False, True)
            sl2_cache.append((out["slice_unary"], out["slice_trans2"], st_e, en_e, enc["intra_u"], enc["intra_v"], ip_e, enc["voice_u"], enc["voice_v"], vp_e, enc.get("held_u", np.zeros(0, np.int64)), enc.get("held_v", np.zeros(0, np.int64)), hp_e, y))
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
    res_d = {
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
    if sl2_cache:
        inv_t = 1.0 / best_t
        sl2_nll = sl2_mh = sl2_vh = bl_nll = bl_mh = 0.0
        for (lg, y), tup in zip(preds_cache, sl2_cache):
            su, st2, st_e, en_e, iu, iv, ip_e, vu, vv, vp_e, hu, hv, hp_e, _ = tup
            known = y > 0
            q_sl2, v_sl2, _ = decode_slice_lattice_2nd_np(
                su * inv_t, st_e, en_e, iu, iv, ip_e * inv_t, vu, vv, vp_e * inv_t,
                hu, hv, hp_e * inv_t, trans2=st2 * inv_t,
            )
            sl2_nll -= float(q_sl2[known, y[known] - 1].sum())
            sl2_mh += int((q_sl2.argmax(1)[known] + 1 == y[known]).sum())
            sl2_vh += int((v_sl2[known] == y[known]).sum())
            q_note = crf_125_marginals_np(lg * inv_t)[0] if lg.shape[-1] == 125 else crf_25_marginals_np(lg * inv_t)
            mix = 0.5 * q_note.astype(np.float64) + 0.5 * q_sl2.astype(np.float64)
            mx = mix.max(axis=1, keepdims=True)
            mix = mix - (mx + np.log(np.exp(mix - mx).sum(axis=1, keepdims=True)))
            bl_nll -= float(mix[known, y[known] - 1].sum())
            bl_mh += int((mix.argmax(1)[known] + 1 == y[known]).sum())
        res_d["sl2_nll"] = sl2_nll / denom
        res_d["sl2_marg"] = sl2_mh / denom
        res_d["sl2_vit"] = sl2_vh / denom
        res_d["blend_nll"] = bl_nll / denom
        res_d["blend_marg"] = bl_mh / denom
    return res_d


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
    cli.add_argument("--atlas-version", type=str, default="v1", choices=["v1", "v2"])
    cli.add_argument("--use-slice-lattice-2nd", action="store_true")
    cli.add_argument("--use-hand-frame-gate", action="store_true")
    cli.add_argument("--shift-gate-weight", type=float, default=0.10)
    cli.add_argument("--num-modes", type=int, default=1)
    cli.add_argument("--wta-tau-start", type=float, default=1.0)
    cli.add_argument("--wta-tau-end", type=float, default=0.25)
    cli.add_argument("--router-ce-weight", type=float, default=0.05)
    cli.add_argument("--mode-balance-weight", type=float, default=0.02)
    cli.add_argument("--clamped-posteriors-pt", type=Path, default=None)
    cli.add_argument("--clamped-edge-weight", type=float, default=0.0)
    cli.add_argument("--no-clamped-intra", action="store_true", help="Keep clamped soft edges on held/voice/wrist only, excluding intra-chord edges")
    cli.add_argument("--clamped-crf-kl-weight", type=float, default=0.0)
    cli.add_argument("--final-clamped-crf-kl-weight", type=float, default=-1.0)
    cli.add_argument("--clamped-max-dens", type=float, default=0.60)
    cli.add_argument("--score-semantics-pt", type=Path, default=None)
    cli.add_argument("--sem-mode", type=str, default="none", choices=["none", "meter_key", "slur_voice", "all"])
    cli.add_argument("--metadata-drop-p", type=float, default=0.0)
    cli.add_argument("--bag-multi-ref-pt", type=Path, default=None)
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
    cli.add_argument("--num-folds", type=int, default=0, help="If >1, run piece-grouped K-fold OOF training holding out --fold-idx")
    cli.add_argument("--fold-idx", type=int, default=0)
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--num-workers", type=int, default=2)
    return cli.parse_args()


def main() -> None:
    args = parse_args()
    if args.gpu >= 0:
        assert args.gpu in HEALTHY_GPUS, f"GPU {args.gpu} is faulty and strictly forbidden (allowed: {sorted(HEALTHY_GPUS)})"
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

    if args.num_folds > 1:
        def _piece_fold(it: dict) -> int:
            meta = it["meta"]
            pk = str(meta.get("piece_id") or "")
            if not pk:
                nm = str(meta.get("name", ""))
                for suf in ("-RH", "-LH", "_RH", "_LH"):
                    if nm.endswith(suf):
                        nm = nm[: -len(suf)]
                        break
                pk = nm
            return int(hashlib.sha256(pk.encode("utf-8")).hexdigest()[:8], 16) % args.num_folds

        n_before = len(train_items)
        train_items = [it for it in train_items if _piece_fold(it) != args.fold_idx]
        print(
            f"[K-Fold OOF] fold {args.fold_idx}/{args.num_folds}: kept {len(train_items)}/{n_before} train hands "
            f"(held out {n_before - len(train_items)} hands strictly by piece_id)",
            flush=True,
        )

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

    clamped_dict = None
    if args.clamped_posteriors_pt and args.clamped_posteriors_pt.exists():
        clamped_dict = torch.load(args.clamped_posteriors_pt, map_location="cpu", weights_only=False)
        print(f"Loaded {len(clamped_dict):,} anchor-clamped posteriors from {args.clamped_posteriors_pt}", flush=True)

    bag_dict = None
    if args.bag_multi_ref_pt and args.bag_multi_ref_pt.exists():
        bag_dict = torch.load(args.bag_multi_ref_pt, map_location="cpu", weights_only=False)
        print(f"Loaded {len(bag_dict):,} multi-reference Bag-CRF hands from {args.bag_multi_ref_pt}", flush=True)

    sem_cols, _ = _sem_cols_for_mode(args.sem_mode)
    in_dim = F_DIM + len(sem_cols)
    if sem_cols:
        if not args.score_semantics_pt or not args.score_semantics_pt.exists():
            raise FileNotFoundError(f"--sem-mode {args.sem_mode} requires --score-semantics-pt")
        sem_dict = torch.load(args.score_semantics_pt, map_location="cpu", weights_only=False)
        m_tr, t_tr = _attach_score_semantics(train_items, sem_dict, args.sem_mode)
        m_dv, t_dv = _attach_score_semantics(dev_items, sem_dict, args.sem_mode)
        m_gd, t_gd = _attach_score_semantics(gdev_items, sem_dict, args.sem_mode)
        print(
            f"Attached score semantics ({args.sem_mode}, in_dim={in_dim}, drop_p={args.metadata_drop_p}): "
            f"train={m_tr}/{t_tr}, dev={m_dv}/{t_dv}, gated_dev={m_gd}/{t_gd}",
            flush=True,
        )

    use_physics = not args.no_physics
    use_style_film = not args.no_style_film
    use_wrist_aux = not args.no_wrist_aux
    use_slice_lattice = not args.no_slice_lattice
    disentangle_hand_role = not args.no_hand_role

    model = build_v4_model(
        arch=args.arch,
        in_dim=in_dim,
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
        atlas_version=args.atlas_version,
        use_slice_lattice_2nd=args.use_slice_lattice_2nd,
        use_hand_frame_gate=args.use_hand_frame_gate,
        num_modes=args.num_modes,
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
            elif (
                (k.startswith("trigram_phys_pot.") or k.startswith("in_proj.0."))
                and v.ndim == tgt.ndim
                and all(s <= t for s, t in zip(v.shape, tgt.shape))
            ):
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
        f"wrist={use_wrist_aux} slat={use_slice_lattice}(2nd={args.use_slice_lattice_2nd}) hfg={args.use_hand_frame_gate} "
        f"K={args.num_modes} atlas={args.atlas_version} dloss={args.distill_loss} "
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
        ep_ckl = float(args.clamped_crf_kl_weight)
        if args.anneal_epochs > 0:
            a_start = max(1, args.epochs - args.anneal_epochs + 1)
            if ep >= a_start:
                frac = (ep - a_start + 1) / float(args.anneal_epochs)
                if sw_end:
                    for s, w_e in sw_end.items():
                        ep_sw[s] = sw_start.get(s, 0.0) + frac * (w_e - sw_start.get(s, 0.0))
                if args.final_distill_weight >= 0.0:
                    ep_dw = float(args.distill_weight) + frac * (float(args.final_distill_weight) - float(args.distill_weight))
                if args.final_clamped_crf_kl_weight >= 0.0:
                    ep_ckl = float(args.clamped_crf_kl_weight) + frac * (float(args.final_clamped_crf_kl_weight) - float(args.clamped_crf_kl_weight))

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
            clamped_dict=clamped_dict,
            bag_dict=bag_dict,
        )
        steps_ep = max(1, (len(windows) + args.batch_size - 1) // args.batch_size)
        if est_total_steps == 0:
            est_total_steps = max(1, args.epochs * steps_ep)
        warmup_steps = int(args.warmup_epochs * steps_ep)

        loss_acc = 0.0
        comp_acc = {"crf": 0.0, "slice": 0.0, "pair": 0.0, "held": 0.0, "wrist": 0.0, "shift": 0.0, "router": 0.0, "clamped_kl": 0.0, "cf_kl": 0.0, "mono": 0.0}
        ep_wta_tau = float(args.wta_tau_start) + ((ep - 1) / float(max(1, args.epochs - 1))) * (float(args.wta_tau_end) - float(args.wta_tau_start))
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
                slice_lattice_weight=args.slice_lattice_weight if (use_slice_lattice or args.use_slice_lattice_2nd) else 0.0,
                pair_weight=args.pair_weight,
                held_pair_weight=args.held_pair_weight,
                wrist_aux_weight=args.wrist_aux_weight if (use_wrist_aux or args.use_wrist_feedback) else 0.0,
                wrist_vel_weight=args.wrist_vel_weight if args.use_wrist_feedback else 0.0,
                distill_weight=ep_dw,
                distill_loss_type=args.distill_loss,
                distill_temp=args.distill_temp,
                cf_kl_weight=args.cf_kl_weight if ulnar_cf_pack is not None else 0.0,
                mono_reg_weight=args.mono_reg_weight if ulnar_cf_pack is not None else 0.0,
                clamped_edge_weight=args.clamped_edge_weight if clamped_dict is not None else 0.0,
                clamped_intra=(not args.no_clamped_intra),
                clamped_crf_kl_weight=ep_ckl if clamped_dict is not None else 0.0,
                clamped_max_dens=args.clamped_max_dens,
                metadata_drop_p=args.metadata_drop_p if in_dim > F_DIM else 0.0,
                shift_gate_weight=args.shift_gate_weight if args.use_hand_frame_gate else 0.0,
                wta_tau=ep_wta_tau,
                router_ce_weight=args.router_ce_weight if args.num_modes > 1 else 0.0,
                mode_balance_weight=args.mode_balance_weight if args.num_modes > 1 else 0.0,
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
        if "blend_marg" in m_dev:
            score = max(score, m_dev["blend_marg"] - 0.06 * m_dev["blend_nll"])
        is_best = score > best_score
        g_str = ""
        m_gdev = None
        if gdev_items and (is_best or ep == args.epochs or ep % 4 == 0):
            # Strictly evaluate gated_dev with the SAME source-agnostic style_id!
            m_gdev = evaluate_v4_split(
                ema, gdev_items, device, style_id=eval_sid, disentangle_hand_role=disentangle_hand_role, tta_weight=args.eval_tta_weight,
                temps=(m_dev["temperature"],),
            )
            g_sl2 = f" sl2={m_gdev['sl2_marg']:.2%}/bl={m_gdev['blend_marg']:.2%}" if "sl2_marg" in m_gdev else ""
            g_str = f" | gated31: nll={m_gdev['cal_nll']:.4f} marg={m_gdev['cal_marg']:.2%}{g_sl2} hsteal={m_gdev['held_steal_rate']:.2%}"

        elapsed = time.time() - t0
        tag = "*" if is_best else " "
        cf_str = (
            f" cfkl={comp_acc['cf_kl']/max(1,steps):.3f} mono={comp_acc['mono']/max(1,steps):.4f}"
            if ulnar_cf_pack is not None
            else ""
        )
        sl2_str = (
            f" sl2={m_dev['sl2_marg']:.2%}(nll={m_dev['sl2_nll']:.4f},v={m_dev['sl2_vit']:.2%}) bl={m_dev['blend_marg']:.2%}"
            if "sl2_marg" in m_dev
            else ""
        )
        print(
            f"{tag} ep{ep:02d}/{args.epochs} ({elapsed:.0f}s) loss={loss_acc/max(1,steps):.4f} "
            f"[crf={comp_acc['crf']/max(1,steps):.3f} sl={comp_acc['slice']/max(1,steps):.3f} "
            f"hld={comp_acc['held']/max(1,steps):.3f} wr={comp_acc['wrist']/max(1,steps):.3f}{cf_str}] | "
            f"dev: nll={m_dev['cal_nll']:.4f}(T={m_dev['temperature']:.2f}) marg={m_dev['cal_marg']:.2%} "
            f"vit={m_dev['raw_vit']:.2%}{sl2_str} cv={m_dev['chord_viol_rate']:.2%} hs={m_dev['held_steal_rate']:.2%}{g_str}",
            flush=True,
        )
        if is_best:
            best_score = score
            best_state = deepcopy(ema.state_dict())
            best_metrics = {"epoch": ep, "score": score, "dev": m_dev, "gated31": m_gdev}

    # If semantic channels are active, also log pure-MIDI (zeroed semantic) dev_v2 compatibility check!
    if in_dim > F_DIM and best_state is not None:
        ema.load_state_dict(best_state)
        zero_dev = []
        for it in dev_items:
            z_orig = dict(it["orig"])
            zx = z_orig["x"].copy()
            zx[:, F_DIM:] = 0
            z_orig["x"] = zx
            zero_dev.append({**it, "orig": z_orig})
        eval_sid = args.eval_style_id if use_style_film else 0
        m_midi = evaluate_v4_split(
            ema, zero_dev, device, style_id=eval_sid, disentangle_hand_role=disentangle_hand_role,
            tta_weight=args.eval_tta_weight, temps=(best_metrics["dev"]["temperature"],),
        )
        best_metrics["dev_pure_midi"] = m_midi
        print(
            f"  [Pure-MIDI zero-sem check] dev_v2: nll={m_midi['cal_nll']:.4f} "
            f"marg={m_midi['cal_marg']:.2%} vit={m_midi['raw_vit']:.2%}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "v4.0",
            "config": {
                "arch": args.arch,
                "in_dim": in_dim,
                "sem_mode": args.sem_mode,
                "atlas_version": args.atlas_version,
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
                "use_slice_lattice_2nd": bool(args.use_slice_lattice_2nd),
                "use_hand_frame_gate": bool(args.use_hand_frame_gate),
                "num_modes": int(args.num_modes),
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
