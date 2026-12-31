"""Lightweight ONNX Runtime + PyTorch fallback inference engine for V2.9 structured piano fingering.

Supports:
- Lightweight ONNX Runtime inference (`onnxruntime` + `numpy`, zero `torch` import at runtime)
  with CPUExecutionProvider (Apple Silicon AMX/NEON & x86 AVX) or optional CoreMLExecutionProvider
  (Apple Silicon GPU / Neural Engine on macOS via `FINGERING_ORT_PROVIDER=coreml`).
- Automatic fallback to PyTorch (`mps` / `cpu` / `cuda`) when ONNX artifacts or `onnxruntime`
  are unavailable, or when `FINGERING_BACKEND=torch` is explicitly set.
- On-demand one-shot CLI execution (`python3 server/fingering_service.py --oneshot ...`) with
  streaming per-model loading in ONNX mode so peak RAM holds only one model at a time and exits
  with zero resident memory overhead.
- Optional FastAPI HTTP server (`uvicorn server.fingering_service:app`) when `fastapi` and
  `uvicorn` are installed.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V2_PY_DIR = ROOT / "python" / "fingering_v2"
if str(V2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(V2_PY_DIR))

from crf_np import (  # noqa: E402
    apply_motif_pooling_np,
    compute_pair_rel_features_np,
    crf_25_marginals_np,
    crf_25_marginals_with_pairs_np,
    crf_25_transition_matrices_np,
    crf_125_marginals_np,
    crf_125_transition_matrices_np,
    crf_bethe_mi_np,
    extract_held_edges_np,
    lift_25_to_125_np,
    to_pmi_matrix_np,
)
from features import encode_sequence  # noqa: E402

CACHE_CAPACITY = 6
DEFAULT_WINDOW = 2048
DEFAULT_STRIDE = 1024

_to_pmi_matrix = to_pmi_matrix_np


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _default_cpu_threads() -> int:
    for key in ("FINGERING_ORT_THREADS", "TORCH_NUM_THREADS", "OMP_NUM_THREADS"):
        raw = (os.environ.get(key) or "").strip()
        if raw.isdigit() and int(raw) > 0:
            return int(raw)
    # Keep thread pools compact for 2M-param sequence models to avoid OpenMP/arena memory bloat.
    return min(4, max(1, os.cpu_count() or 4))


def select_device() -> Any:
    """Select PyTorch device: MPS/CPU by default for low-memory interactive inference; opt into CUDA."""
    import torch

    forced = (os.environ.get("FINGERING_DEVICE") or "").strip().lower()
    if forced:
        return torch.device(forced)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _configure_cpu_threads(device: Any) -> None:
    if getattr(device, "type", str(device)) != "cpu":
        return
    if os.environ.get("TORCH_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS"):
        return
    import torch

    target = _default_cpu_threads()
    try:
        torch.set_num_threads(target)
    except RuntimeError:
        pass


def resolve_model_dir(model_dir: Path | str | None = None) -> Path:
    return Path(model_dir or os.environ.get("FINGERING_MODEL_DIR") or (ROOT / "models" / "local-service"))


def resolve_onnx_bundle(model_dir: Path) -> tuple[Path, dict[str, Any]] | None:
    """Locate a valid, up-to-date ONNX manifest inside `model_dir` or `model_dir/onnx`."""
    candidates: list[tuple[Path, Path | None]] = []
    direct_manifest = model_dir / "manifest.json"
    nested_dir = model_dir / "onnx"
    nested_manifest = nested_dir / "manifest.json"

    if direct_manifest.exists():
        try:
            direct_data = json.loads(direct_manifest.read_text(encoding="utf-8"))
        except Exception:
            direct_data = None
        if isinstance(direct_data, dict) and direct_data.get("format") == "onnx-v1":
            candidates.append((model_dir, None))
        elif nested_manifest.exists():
            candidates.append((nested_dir, direct_manifest))
    elif nested_manifest.exists():
        candidates.append((nested_dir, None))

    for onnx_dir, source_manifest_path in candidates:
        mpath = onnx_dir / "manifest.json"
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or data.get("format") != "onnx-v1":
            continue
        if source_manifest_path is not None and source_manifest_path.exists():
            expected_sha = data.get("source_manifest_sha256")
            if expected_sha:
                actual_sha = hashlib.sha256(source_manifest_path.read_bytes()).hexdigest()
                if actual_sha != expected_sha:
                    # Source PyTorch manifest changed since ONNX export; avoid serving stale weights.
                    continue
        models = data.get("models")
        if not isinstance(models, list) or not models:
            continue
        all_exist = True
        for entry in models:
            bb = entry.get("file")
            pr = entry.get("pair_file")
            if not bb or not (onnx_dir / bb).exists():
                all_exist = False
                break
            if pr and not (onnx_dir / pr).exists():
                all_exist = False
                break
        if all_exist:
            return onnx_dir, data
    return None


def resolve_backend(model_dir: Path) -> str:
    """Return 'onnx' or 'torch' based on `FINGERING_BACKEND`, installed runtimes, and available artifacts."""
    forced = (os.environ.get("FINGERING_BACKEND") or "auto").strip().lower()
    if forced in ("onnx", "ort", "onnxruntime"):
        return "onnx"
    if forced in ("torch", "pytorch"):
        return "torch"
    if forced != "auto":
        raise ValueError(f"Unsupported FINGERING_BACKEND={forced!r} (expected 'auto', 'onnx', or 'torch')")

    if _has_module("onnxruntime") and resolve_onnx_bundle(model_dir) is not None:
        return "onnx"
    if _has_module("torch"):
        return "torch"
    if _has_module("onnxruntime"):
        return "onnx"
    raise RuntimeError(
        "Neither `onnxruntime` nor `torch` is installed. "
        "Install lightweight runtime with `pip install onnxruntime numpy` or PyTorch with `pip install torch numpy`."
    )


def _resolve_ort_providers(onnx_dir: Path) -> tuple[list[Any], str]:
    """Build ONNX Runtime execution provider list and human-readable device tag."""
    import onnxruntime as ort

    avail = set(ort.get_available_providers())
    requested = (os.environ.get("FINGERING_ORT_PROVIDER") or "auto").strip().lower()

    if requested in ("coreml", "coreml-gpu", "coreml-ane", "mps", "gpu"):
        if "CoreMLExecutionProvider" in avail:
            cache_dir = onnx_dir / ".coreml-cache"
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                cache_dir = None
            compute_units = "CPUAndGPU" if requested in ("coreml-gpu", "mps", "gpu") else "ALL"
            opts: dict[str, str] = {
                "ModelFormat": "MLProgram",
                "MLComputeUnits": compute_units,
                "RequireStaticInputShapes": "0",
            }
            if cache_dir is not None:
                opts["ModelCacheDirectory"] = str(cache_dir)
            tag = "onnx:coreml-gpu" if compute_units == "CPUAndGPU" else "onnx:coreml"
            return [("CoreMLExecutionProvider", opts), "CPUExecutionProvider"], tag
        # Graceful fallback on non-macOS hosts
        return ["CPUExecutionProvider"], "onnx:cpu"

    # Default ('auto' or 'cpu'): CPUExecutionProvider gives minimal cold-start latency,
    # zero CoreML shape-recompilation stalls on dynamic sequence lengths, and tiny peak RAM.
    return ["CPUExecutionProvider"], "onnx:cpu"


def _make_ort_session_options(oneshot: bool = False) -> Any:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = _default_cpu_threads()
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_mem_pattern = True
    # In one-shot mode, disabling the pre-allocated CPU memory arena minimizes peak RSS
    # when streaming multiple models sequentially.
    so.enable_cpu_mem_arena = not oneshot
    try:
        so.log_severity_level = 3  # errors only
    except Exception:
        pass
    return so


def _quantize_anatomy_val(val: Any, lo: float, hi: float, default: float = 1.0) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(f):
        return default
    f = max(lo, min(hi, f))
    return round(round(f * 20.0) / 20.0, 2)


def normalize_anatomy(raw: Any) -> tuple[float, float, float]:
    """Normalize optional per-hand anatomy `{spanScale, flex34, flex45}` quantized to 0.05 steps."""
    if raw is None:
        return (1.0, 1.0, 1.0)
    if isinstance(raw, dict):
        s = _quantize_anatomy_val(raw.get("spanScale", raw.get("span_scale", 1.0)), 0.70, 1.30, 1.0)
        f34 = _quantize_anatomy_val(raw.get("flex34", 1.0), 0.0, 1.0, 1.0)
        f45 = _quantize_anatomy_val(raw.get("flex45", 1.0), 0.0, 1.0, 1.0)
        return (s, f34, f45)
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        s = _quantize_anatomy_val(raw[0], 0.70, 1.30, 1.0)
        f34 = _quantize_anatomy_val(raw[1], 0.0, 1.0, 1.0)
        f45 = _quantize_anatomy_val(raw[2], 0.0, 1.0, 1.0)
        return (s, f34, f45)
    return (1.0, 1.0, 1.0)


@dataclass
class HandRequestData:
    hand: str
    sec: float
    notes: list[list[float]]
    anchors: list[int] | None = None
    other_hand_notes: list[list[float]] | None = None
    anatomy: tuple[float, float, float] = (1.0, 1.0, 1.0)
    sem_features: list[list[float]] | None = None
    voice_ids: list[int] | None = None


def parse_hand_request(raw: Any) -> HandRequestData:
    if isinstance(raw, HandRequestData):
        return raw
    if hasattr(raw, "hand") and hasattr(raw, "sec") and hasattr(raw, "notes"):
        raw_sem = getattr(raw, "sem_features", None)
        raw_vid = getattr(raw, "voice_ids", None)
        return HandRequestData(
            hand=str(raw.hand),
            sec=float(raw.sec),
            notes=list(raw.notes),
            anchors=list(raw.anchors) if raw.anchors is not None else None,
            other_hand_notes=list(raw.other_hand_notes) if raw.other_hand_notes is not None else None,
            anatomy=normalize_anatomy(getattr(raw, "anatomy", None)),
            sem_features=list(raw_sem) if raw_sem is not None else None,
            voice_ids=list(raw_vid) if raw_vid is not None else None,
        )
    if not isinstance(raw, dict):
        raise ValueError("Each hand entry must be a JSON object")
    hand = str(raw.get("hand") or "")
    if hand not in ("RH", "LH"):
        raise ValueError(f"Invalid hand value: {hand!r} (expected 'RH' or 'LH')")
    sec = float(raw.get("sec", 0))
    if not (sec > 0):
        raise ValueError(f"Invalid sec value: {sec!r} (expected > 0)")
    notes = raw.get("notes")
    if not isinstance(notes, list):
        raise ValueError("Hand 'notes' must be a list")
    anchors = raw.get("anchors")
    other_hand_notes = raw.get("other_hand_notes")
    sem_f = raw.get("sem_features")
    v_ids = raw.get("voice_ids")
    return HandRequestData(
        hand=hand,
        sec=sec,
        notes=notes,
        anchors=anchors if isinstance(anchors, list) else None,
        other_hand_notes=other_hand_notes if isinstance(other_hand_notes, list) else None,
        anatomy=normalize_anatomy(raw.get("anatomy")),
        sem_features=sem_f if isinstance(sem_f, list) else None,
        voice_ids=v_ids if isinstance(v_ids, list) else None,
    )


def _sha_json(obj: Any) -> str:
    payload = json.dumps(obj, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _parse_structured_weights(sw: Any) -> dict[str, float]:
    if isinstance(sw, dict):
        out = {
            "unary": float(sw.get("unary", 1.0)),
            "transition": float(sw.get("transition", 0.4)),
            "intraChord": float(sw.get("intraChord", 0.6)),
            "chordTuple": float(sw.get("chordTuple", 0.0)),
            "ergonomic": float(sw.get("ergonomic", 0.05)),
        }
        if "heldPair" in sw:
            out["heldPair"] = float(sw.get("heldPair", 0.0))
        return out
    return {
        "unary": 1.0,
        "transition": 0.4,
        "intraChord": 0.6,
        "chordTuple": 0.0,
        "ergonomic": 0.05,
    }


def _held_mean_field_refine_np(
    log_q: np.ndarray,
    held_u: np.ndarray,
    held_v: np.ndarray,
    held_pmi: np.ndarray,
    midis: np.ndarray,
    anchors: np.ndarray | None = None,
    alpha: float = 0.25,
    n_iters: int = 2,
) -> np.ndarray:
    """Pure-NumPy damped mean-field refinement over multi-slice held-overlap edges."""
    if alpha <= 0.0 or len(held_u) == 0:
        return log_q
    lq = log_q.astype(np.float64).copy()
    mats = held_pmi.astype(np.float64).reshape(-1, 5, 5)
    diff_pitch = midis[held_u] != midis[held_v]
    for _ in range(n_iters):
        p = np.exp(lq - lq.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        delta = np.zeros_like(lq)
        for i in range(len(held_u)):
            u, v = int(held_u[i]), int(held_v[i])
            mat = mats[i]
            delta[v] += p[u] @ mat
            delta[u] += mat @ p[v]
            if diff_pitch[i]:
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


def _finalize_hand_potentials(
    enc: dict[str, np.ndarray],
    lg_total: np.ndarray,
    vp_total: np.ndarray,
    ip_total: np.ndarray,
    ens_order: int,
    anc_ord: np.ndarray | None,
    motif_pool: float,
    ar_blender: Any | None = None,
    hp_total: np.ndarray | None = None,
    hp_w_sum: float = 0.0,
    held_mf_alpha: float = 0.0,
    transition_mode: str = "legacy",
    aux_voice_weight: float = 0.15,
) -> dict[str, Any]:
    n = len(enc["x"])
    order = enc["order"]
    inv_order = np.argsort(order)
    voice_u, voice_v = enc["voice_u"], enc["voice_v"]
    intra_u, intra_v = enc["intra_u"], enc["intra_v"]
    held_u = enc.get("held_u", np.zeros(0, dtype=np.int64))
    held_v = enc.get("held_v", np.zeros(0, dtype=np.int64))

    if motif_pool > 0.0:
        lg_total = apply_motif_pooling_np(lg_total, enc["pos"], enc["slice_ids"], motif_pool)

    if ens_order == 2:
        marg_ord, pair_lp_ord = crf_125_marginals_np(lg_total, anchors=anc_ord)
        if transition_mode == "bethe":
            crf_tr_mat = crf_bethe_mi_np(marg_ord, pair_lp_ord)
        else:
            crf_tr_mat = to_pmi_matrix_np(crf_125_transition_matrices_np(lg_total).reshape(-1, 25))
    else:
        if transition_mode == "bethe":
            marg_ord, pair_lp_ord = crf_25_marginals_with_pairs_np(lg_total, anchors=anc_ord)
            crf_tr_mat = crf_bethe_mi_np(marg_ord, pair_lp_ord)
        else:
            marg_ord = crf_25_marginals_np(lg_total, anchors=anc_ord)
            crf_tr_mat = to_pmi_matrix_np(crf_25_transition_matrices_np(lg_total).reshape(-1, 25))

    if held_mf_alpha > 0.0 and hp_total is not None and hp_w_sum > 0.0 and len(held_u) > 0:
        marg_ord = _held_mean_field_refine_np(
            marg_ord,
            held_u,
            held_v,
            hp_total / hp_w_sum,
            enc["midis"],
            anchors=anc_ord,
            alpha=held_mf_alpha,
        )

    marg_orig = marg_ord[inv_order]
    if ar_blender is not None:
        marg_orig = ar_blender(marg_orig, inv_order)

    tr_by_edge = {
        (int(order[t]), int(order[t + 1])): crf_tr_mat[t]
        for t in range(max(0, n - 1))
    }

    voice_pairs = []
    seen_vp: set[tuple[int, int]] = set()
    if transition_mode == "bethe":
        for t in range(n - 1):
            uo, vo = int(order[t]), int(order[t + 1])
            voice_pairs.append([uo, vo, tr_by_edge[(uo, vo)].round(4).tolist()])
            seen_vp.add((uo, vo))
        if aux_voice_weight > 0.0:
            for idx, (u, v) in enumerate(zip(voice_u, voice_v)):
                uo, vo = int(order[u]), int(order[v])
                if (uo, vo) not in seen_vp:
                    mat = float(aux_voice_weight) * vp_total[idx]
                    voice_pairs.append([uo, vo, mat.round(4).tolist()])
                    seen_vp.add((uo, vo))
    else:
        for idx, (u, v) in enumerate(zip(voice_u, voice_v)):
            uo, vo = int(order[u]), int(order[v])
            mat = vp_total[idx]
            if (uo, vo) in tr_by_edge:
                mat = 0.5 * mat + 0.5 * tr_by_edge[(uo, vo)]
            voice_pairs.append([uo, vo, mat.round(4).tolist()])
            seen_vp.add((uo, vo))
        for t in range(n - 1):
            uo, vo = int(order[t]), int(order[t + 1])
            if (uo, vo) not in seen_vp:
                voice_pairs.append([uo, vo, tr_by_edge[(uo, vo)].round(4).tolist()])

    intra_pairs = [
        [int(order[u]), int(order[v]), ip_total[idx].round(4).tolist()]
        for idx, (u, v) in enumerate(zip(intra_u, intra_v))
    ]
    held_pairs = (
        [
            [int(order[u]), int(order[v]), (hp_total[idx] / hp_w_sum).round(4).tolist()]
            for idx, (u, v) in enumerate(zip(held_u, held_v))
        ]
        if hp_total is not None and hp_w_sum > 0.0 and len(held_u) > 0
        else []
    )

    marg_list = marg_orig.round(5).tolist()
    res: dict[str, Any] = {
        "unary": marg_list,
        "marg_log_probs": marg_list,
        "voice_pairs": voice_pairs,
        "intra_pairs": intra_pairs,
    }
    if held_pairs:
        res["held_pairs"] = held_pairs
    return res


def _precompute_pair_rel_np(enc: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute voice, intra-chord, and held-overlap 18-dim pair relative features once per hand."""
    black = enc["x"][:, 1]
    pos = enc["pos"]
    midis = enc["midis"]
    t_sec = enc["t_sec"]
    dur_sec = enc["dur_sec"]
    voice_u, voice_v = enc["voice_u"], enc["voice_v"]
    intra_u, intra_v = enc["intra_u"], enc["intra_v"]
    held_u = enc.get("held_u", np.zeros(0, dtype=np.int64))
    held_v = enc.get("held_v", np.zeros(0, dtype=np.int64))

    if len(voice_u) > 0:
        v_rel = compute_pair_rel_features_np(
            pos[voice_u], pos[voice_v], midis[voice_u], midis[voice_v],
            t_sec[voice_u], t_sec[voice_v], black[voice_u], black[voice_v],
            dur_u=dur_sec[voice_u],
        )
    else:
        v_rel = np.zeros((0, 18), dtype=np.float32)

    if len(intra_u) > 0:
        i_rel = compute_pair_rel_features_np(
            pos[intra_u], pos[intra_v], midis[intra_u], midis[intra_v],
            t_sec[intra_u], t_sec[intra_v], black[intra_u], black[intra_v],
            dur_u=dur_sec[intra_u],
        )
    else:
        i_rel = np.zeros((0, 18), dtype=np.float32)

    if len(held_u) > 0:
        h_rel = compute_pair_rel_features_np(
            pos[held_u], pos[held_v], midis[held_u], midis[held_v],
            t_sec[held_u], t_sec[held_v], black[held_u], black[held_v],
            dur_u=dur_sec[held_u],
        )
    else:
        h_rel = np.zeros((0, 18), dtype=np.float32)

    return v_rel, i_rel, h_rel


def _slice_edges_for_window(
    eu: np.ndarray,
    ev: np.ndarray,
    st: int,
    en: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(eu) > 0:
        mask = (eu >= st) & (eu < en) & (ev >= st) & (ev < en)
        su = (eu[mask] - st).astype(np.int64, copy=False)
        sv = (ev[mask] - st).astype(np.int64, copy=False)
    else:
        su = np.zeros(0, dtype=np.int64)
        sv = np.zeros(0, dtype=np.int64)
    if len(su) == 0:
        return np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.float32)
    return np.ascontiguousarray(su), np.ascontiguousarray(sv), np.ones(len(su), dtype=np.float32)


_SEM_METER_KEY_IDX = (0, 1, 2, 3, 4, 5, 6, 7, 22, 23)
_SEM_SLUR_VOICE_IDX = (8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21)
_SEM_ALL_IDX = tuple(range(24))


def _sem_cols_for_mode_np(sem_mode: str) -> tuple[int, ...]:
    m = str(sem_mode or "none").lower()
    if m == "meter_key":
        return _SEM_METER_KEY_IDX
    if m == "slur_voice":
        return _SEM_SLUR_VOICE_IDX
    if m == "all":
        return _SEM_ALL_IDX
    return ()


def _rebuild_voice_edges_np(enc: dict[str, np.ndarray], voice_ids_ord: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Refine sequential voice edges using explicit MusicXML `<voice>` ids (pure NumPy)."""
    sids = enc["slice_ids"]
    pos = enc["pos"]
    n = len(sids)
    if n <= 1:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    _, st = np.unique(sids, return_index=True)
    en = np.append(st[1:], n)
    vu: list[int] = []
    vv: list[int] = []
    for s in range(len(st) - 1):
        a0, a1 = int(st[s]), int(en[s])
        b0, b1 = int(st[s + 1]), int(en[s + 1])
        ka, kb = a1 - a0, b1 - b0
        if ka == 1 and kb == 1:
            vu.append(a0); vv.append(b0)
            continue
        matched_b: set[int] = set()
        for ia in range(a0, a1):
            va = int(voice_ids_ord[ia])
            same_v = [ib for ib in range(b0, b1) if int(voice_ids_ord[ib]) == va]
            if same_v:
                best_ib = min(same_v, key=lambda ib: abs(float(pos[ib] - pos[ia])))
                vu.append(ia); vv.append(best_ib); matched_b.add(best_ib)
        for ib in range(b0, b1):
            if ib not in matched_b:
                best_ia = min(range(a0, a1), key=lambda ia: abs(float(pos[ib] - pos[ia])))
                vu.append(best_ia); vv.append(ib)
    return np.asarray(vu, dtype=np.int64), np.asarray(vv, dtype=np.int64)


def _prepare_x_for_dim(enc: dict[str, np.ndarray], in_dim: int, sem_mode: str = "none") -> np.ndarray:
    """Slice or attach 24D semantic channels (zero-padded for pure MIDI) to match model `in_dim`."""
    x_full = enc["x"]
    if x_full.shape[-1] == in_dim:
        return x_full
    base = x_full[:, :240]
    if in_dim <= 240:
        return base[:, :in_dim]
    extra = in_dim - 240
    sem24 = enc.get("sem24")
    cols = _sem_cols_for_mode_np(sem_mode)
    if sem24 is not None and len(sem24) == len(base):
        if cols and len(cols) == extra:
            sub = sem24[:, np.asarray(cols, dtype=np.int64)].astype(np.float32, copy=False)
        else:
            sub = sem24[:, :extra].astype(np.float32, copy=False)
    else:
        sub = np.zeros((len(base), extra), dtype=np.float32)
    return np.concatenate([base, sub], axis=-1)


_S2_SINGLE_WRIST_CACHE: dict[str, np.ndarray] = {}


def _get_single_wrist_rel_np(atlas_version: str = "v1") -> np.ndarray:
    """Load `(5, 2, 4)` single_wrist_rel directly from .npz atlas (zero PyTorch dependency)."""
    if atlas_version not in _S2_SINGLE_WRIST_CACHE:
        fname = "mujoco_physics_atlas_v2.npz" if str(atlas_version).lower() == "v2" else "mujoco_physics_atlas.npz"
        p = V2_PY_DIR / fname
        if not p.exists():
            p = V2_PY_DIR / "mujoco_physics_atlas.npz"
        with np.load(p) as data:
            _S2_SINGLE_WRIST_CACHE[atlas_version] = np.asarray(data["single_wrist_rel"], dtype=np.float32)
    return _S2_SINGLE_WRIST_CACHE[atlas_version]


def _compute_stage2_features_np(
    probs: np.ndarray,
    enc: dict[str, np.ndarray],
    partner_probs: np.ndarray | None = None,
    partner_enc: dict[str, np.ndarray] | None = None,
    atlas_version: str = "v2",
) -> np.ndarray:
    """Pure-NumPy 66D Stage-2 dual-hand + 3D-MuJoCo-wrist + motif consensus features (bit-exact to PyTorch version)."""
    n = len(probs)
    out = np.zeros((n, 66), dtype=np.float32)
    if n == 0:
        return out
    p = np.asarray(probs, dtype=np.float32)
    pos = np.asarray(enc["pos"], dtype=np.float32)
    t_sec = np.asarray(enc["t_sec"], dtype=np.float32)
    dur_sec = np.asarray(enc["dur_sec"], dtype=np.float32)
    slice_ids = np.asarray(enc["slice_ids"], dtype=np.int64)
    black = (np.asarray(enc["x"][:, 1], dtype=np.float32) > 0.5).astype(np.int64)

    out[:, 10:15] = p
    if n > 1:
        out[1:, 5:10] = p[:-1]
        out[:-1, 15:20] = p[1:]
    if n > 2:
        out[2:, 0:5] = p[:-2]
        out[:-2, 20:25] = p[2:]
    p_safe = np.clip(p, 1e-6, 1.0)
    out[:, 25] = -(p_safe * np.log(p_safe)).sum(axis=1) / np.log(5.0)
    part_s = np.sort(p, axis=1)
    out[:, 26] = part_s[:, -1] - part_s[:, -2]

    end_sec = t_sec + dur_sec
    _, starts = np.unique(slice_ids, return_index=True)
    ends = np.append(starts[1:], n)
    active: list[tuple[float, np.ndarray]] = []
    used = np.zeros(5, dtype=np.float32)
    last_pos_num = np.zeros(5, dtype=np.float32)
    last_t_num = np.zeros(5, dtype=np.float32)
    for st, en in zip(starts, ends):
        tk = float(t_sec[st])
        active = [(et, pf) for et, pf in active if et > tk + 0.015]
        if active:
            not_held = np.ones(5, dtype=np.float32)
            for _, pf in active:
                not_held *= np.clip(1.0 - pf, 0.0, 1.0)
            out[st:en, 27:32] = (1.0 - not_held)[None, :]
        safe_u = np.maximum(used, 1e-4)
        mean_pos = np.where(used > 1e-3, last_pos_num / safe_u, 0.0)
        mean_t = np.where(used > 1e-3, last_t_num / safe_u, 0.0)
        for t in range(int(st), int(en)):
            for f in range(5):
                base = 32 + f * 3
                if used[f] > 1e-3:
                    out[t, base + 0] = min(1.0, float(used[f]))
                    out[t, base + 1] = float(np.clip((mean_pos[f] - pos[t]) / 14.0, -2.0, 2.0))
                    out[t, base + 2] = float(np.log1p(max(0.0, t_sec[t] - mean_t[f])))
        for t in range(int(st), int(en)):
            pt = p[t]
            used = used * (1.0 - pt) + pt
            last_pos_num = last_pos_num * (1.0 - pt) + pt * pos[t]
            last_t_num = last_t_num * (1.0 - pt) + pt * t_sec[t]
            active.append((float(end_sec[t]), pt))

    sw = _get_single_wrist_rel_np(atlas_version)
    wx_rel_wk_tbl = sw[:, :, 0] / 0.0235
    wy_norm_tbl = (sw[:, :, 1] - 0.24) / 0.05
    wx_rel_t = (p * wx_rel_wk_tbl[:, black].T).sum(axis=1)
    wx_abs_t = pos * 0.5 + wx_rel_t
    wy_t = (p * wy_norm_tbl[:, black].T).sum(axis=1)

    sl_cnt = (ends - starts).astype(np.float32)
    sl_wx = np.add.reduceat(wx_abs_t, starts) / sl_cnt
    sl_wy = np.add.reduceat(wy_t, starts) / sl_cnt
    sl_t0 = t_sec[starts]
    m_sl = len(starts)
    dwx_p = np.zeros(m_sl, dtype=np.float32)
    dwx_n = np.zeros(m_sl, dtype=np.float32)
    dwy_p = np.zeros(m_sl, dtype=np.float32)
    vel_p = np.zeros(m_sl, dtype=np.float32)
    acc = np.zeros(m_sl, dtype=np.float32)
    if m_sl > 1:
        dx = np.diff(sl_wx)
        dy = np.diff(sl_wy)
        dt = np.maximum(0.05, np.diff(sl_t0))
        dwx_p[1:] = dx
        dwx_n[:-1] = dx
        dwy_p[1:] = dy
        vel_p[1:] = dx / (dt + 0.08)
        if m_sl > 2:
            vel_n = np.zeros(m_sl, dtype=np.float32)
            vel_n[:-1] = dx / (dt + 0.08)
            acc = vel_n - vel_p
    sl_local = np.repeat(np.arange(m_sl, dtype=np.int64), ends - starts)
    out[:, 47] = np.clip(wx_rel_t / 3.0, -2.0, 2.0)
    out[:, 48] = np.clip(wy_t, -2.0, 2.0)
    out[:, 49] = np.clip(dwx_p[sl_local] / 7.0, -2.0, 2.0)
    out[:, 50] = np.clip(dwx_n[sl_local] / 7.0, -2.0, 2.0)
    out[:, 51] = np.clip(vel_p[sl_local] / 15.0, -3.0, 3.0)
    out[:, 52] = np.clip(acc[sl_local] / 20.0, -3.0, 3.0)
    out[:, 53] = np.clip(dwy_p[sl_local] / 2.0, -2.0, 2.0)

    if n >= 4:
        groups: dict[tuple[int, int, int], list[int]] = {}
        for i in range(1, n - 2):
            if slice_ids[i - 1] < slice_ids[i] < slice_ids[i + 1] < slice_ids[i + 2]:
                key = (
                    int(round(float(pos[i] - pos[i - 1]) * 2.0)),
                    int(round(float(pos[i + 1] - pos[i]) * 2.0)),
                    int(round(float(pos[i + 2] - pos[i + 1]) * 2.0)),
                )
                groups.setdefault(key, []).append(i)
        for idxs in groups.values():
            if len(idxs) >= 2:
                sum_p = p[idxs].sum(axis=0)
                cnt_m = len(idxs) - 1
                conf = min(1.0, cnt_m / 4.0)
                for idx in idxs:
                    out[idx, 54:59] = (sum_p - p[idx]) / cnt_m
                    out[idx, 59] = conf

    if partner_probs is not None and partner_enc is not None and len(partner_probs) > 0:
        pt_o = np.asarray(partner_enc["t_sec"], dtype=np.float32)
        pp_o = np.asarray(partner_probs, dtype=np.float32)
        j_left = np.searchsorted(pt_o, t_sec - 0.08, side="left")
        j_right = np.searchsorted(pt_o, t_sec + 0.08, side="right")
        for i in range(n):
            a, b = int(j_left[i]), int(j_right[i])
            if b > a:
                out[i, 60:65] = pp_o[a:b].mean(axis=0)
                out[i, 65] = 1.0
    return out


def _run_stage2_onnx(
    s2_sess: Any,
    s2_entry: dict[str, Any],
    enc: dict[str, np.ndarray],
    s2_feat: np.ndarray,
    anatomy: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    in_dim = int(s2_entry.get("in_dim", 240))
    sem_mode = str(s2_entry.get("sem_mode", "none"))
    x_full = _prepare_x_for_dim(enc, in_dim, sem_mode=sem_mode)
    in_names = list(s2_entry.get("inputs", []))
    n = len(x_full)
    anat_arr = np.array([anatomy], dtype=np.float32) if "anatomy" in in_names else None

    def _run_win(st: int, en: int) -> np.ndarray:
        feeds: dict[str, np.ndarray] = {
            "x": np.ascontiguousarray(x_full[st:en], dtype=np.float32)[None, :, :],
            "s2_feat": np.ascontiguousarray(s2_feat[st:en], dtype=np.float32)[None, :, :],
            "pos": np.ascontiguousarray(enc["pos"][st:en], dtype=np.float32)[None, :],
            "midis": np.ascontiguousarray(enc["midis"][st:en], dtype=np.int64)[None, :],
            "t_sec": np.ascontiguousarray(enc["t_sec"][st:en], dtype=np.float32)[None, :],
            "dur_sec": np.ascontiguousarray(enc["dur_sec"][st:en], dtype=np.float32)[None, :],
            "slice_ids": np.ascontiguousarray(enc["slice_ids"][st:en] - enc["slice_ids"][st], dtype=np.int64)[None, :],
        }
        if anat_arr is not None:
            feeds["anatomy"] = anat_arr
        return s2_sess.run(None, feeds)[0][0].astype(np.float32)

    if n <= 1024:
        return _run_win(0, n)
    res = np.zeros((n, 125), dtype=np.float32)
    w_sum = np.zeros((n, 1), dtype=np.float32)
    st = 0
    while st < n:
        en = min(n, st + 1024)
        rl = _run_win(st, en)
        ln = en - st
        w = np.ones((ln, 1), dtype=np.float32)
        if st > 0:
            w[: min(160, ln)] *= np.linspace(0.05, 1.0, min(160, ln), dtype=np.float32)[:, None]
        if en < n:
            w[-min(160, ln) :] *= np.linspace(1.0, 0.05, min(160, ln), dtype=np.float32)[:, None]
        res[st:en] += rl * w
        w_sum[st:en] += w
        if en == n:
            break
        st += 1024 - 320
    return res / np.maximum(1e-6, w_sum)


def _predict_full_sequence_onnx(
    sess: Any,
    entry: dict[str, Any],
    enc: dict[str, np.ndarray],
    tta: bool,
    window: int = DEFAULT_WINDOW,
    stride: int = DEFAULT_STRIDE,
    anatomy: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Sliding-window overlap-averaged ONNX inference matching PyTorch V2/V4 sequence inference."""
    n = len(enc["x"])
    in_dim = int(entry["in_dim"])
    repr_dim = int(entry["repr_dim"])
    out_dim = 125 if int(entry.get("crf_order", 1)) == 2 else 25
    input_names: list[str] = list(entry.get("inputs", ["x"]))
    is_v4_inputs = "hand_role_id" in input_names

    if is_v4_inputs:
        window = 1024
        overlap = 160
        stride = window - 2 * overlap
        tta = False
    else:
        overlap = 64

    if n <= window:
        starts = [0]
    else:
        starts = list(range(0, n - window + 1, stride))
        if starts[-1] + window < n:
            starts.append(n - window)

    h_sum = np.zeros((n, repr_dim), dtype=np.float64)
    l_sum = np.zeros((n, out_dim), dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)

    hs_orig = 1 if int(enc.get("hand_sign", 1)) >= 0 else -1
    rid_arr = np.array([1 if hs_orig < 0 else 0], dtype=np.int64)
    if is_v4_inputs and "held_u" not in enc:
        hu_e, hv_e = extract_held_edges_np(enc["t_sec"], enc["dur_sec"], enc["slice_ids"])
    else:
        hu_e, hv_e = enc.get("held_u", np.zeros(0, dtype=np.int64)), enc.get("held_v", np.zeros(0, dtype=np.int64))

    x_model_full = _prepare_x_for_dim(enc, in_dim, sem_mode=str(entry.get("sem_mode", "none")))
    for st in starts:
        en = min(n, st + window)
        L = en - st
        x_slice = np.ascontiguousarray(x_model_full[st:en], dtype=np.float32)
        if tta:
            x_flip = x_slice.copy()
            x_flip[:, 3] = -x_flip[:, 3]
            x_in = np.stack([x_slice, x_flip], axis=0)
        else:
            x_in = x_slice[None, :, :]

        feeds: dict[str, np.ndarray] = {"x": x_in}
        if "pos" in input_names:
            feeds["pos"] = np.ascontiguousarray(enc["pos"][st:en], dtype=np.float32)[None, :]
        if "midis" in input_names:
            feeds["midis"] = np.ascontiguousarray(enc["midis"][st:en], dtype=np.int64)[None, :]
        if "t_sec" in input_names:
            feeds["t_sec"] = np.ascontiguousarray(enc["t_sec"][st:en], dtype=np.float32)[None, :]
        if "dur_sec" in input_names:
            feeds["dur_sec"] = np.ascontiguousarray(enc["dur_sec"][st:en], dtype=np.float32)[None, :]
        if "slice_ids" in input_names:
            sl_slice = enc["slice_ids"][st:en] - enc["slice_ids"][st]
            feeds["slice_ids"] = np.ascontiguousarray(sl_slice, dtype=np.int64)[None, :]
        if "hand_role_id" in input_names:
            feeds["hand_role_id"] = rid_arr
        if "voice_u" in input_names:
            vu_s, vv_s, vw_s = _slice_edges_for_window(enc["voice_u"], enc["voice_v"], st, en)
            feeds["voice_u"], feeds["voice_v"], feeds["voice_w"] = vu_s, vv_s, vw_s
        if "held_u" in input_names:
            hu_s, hv_s, hw_s = _slice_edges_for_window(hu_e, hv_e, st, en)
            feeds["held_u"], feeds["held_v"], feeds["held_w"] = hu_s, hv_s, hw_s
        if "anatomy" in input_names:
            feeds["anatomy"] = np.array([anatomy], dtype=np.float32)

        h_out, lg_out = sess.run(None, feeds)

        h_np = h_out[0] if not tta else 0.5 * (h_out[0] + h_out[1])
        lg_f = lg_out.astype(np.float32, copy=False)
        lg_f = lg_f - lg_f.mean(axis=-1, keepdims=True)
        lg_np = lg_f[0] if not tta else 0.5 * (lg_f[0] + lg_f[1])

        if len(starts) == 1:
            lg_np = lg_np - lg_np.mean(axis=-1, keepdims=True)
            return h_np.astype(np.float32, copy=False), lg_np.astype(np.float32, copy=False)

        w = np.ones(L, dtype=np.float64)
        fade = min(overlap, L) if is_v4_inputs else min(64, L // 4)
        lo_w = 0.05 if is_v4_inputs else 0.2
        if st > 0 and fade > 0:
            w[:fade] = np.linspace(lo_w, 1.0, fade)
        if en < n and fade > 0:
            w[-fade:] = np.linspace(1.0, lo_w, fade)

        h_sum[st:en] += h_np * w[:, None]
        l_sum[st:en] += lg_np * w[:, None]
        cnt[st:en] += w

    h_avg = (h_sum / cnt[:, None]).astype(np.float32)
    l_avg = (l_sum / cnt[:, None]).astype(np.float32)
    l_avg = l_avg - l_avg.mean(axis=-1, keepdims=True)
    return h_avg, l_avg


def _score_pairs_onnx(
    pair_sess: Any,
    h_np: np.ndarray,
    enc: dict[str, np.ndarray],
    v_rel: np.ndarray,
    i_rel: np.ndarray,
    temp: float,
    pair_mode: str = "v2",
    anatomy: tuple[float, float, float] = (1.0, 1.0, 1.0),
    h_rel: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Score voice, intra-chord, and held-overlap pairs using legacy V2 or V4/V5 physics pair ONNX graphs."""
    voice_u, voice_v = enc["voice_u"], enc["voice_v"]
    intra_u, intra_v = enc["intra_u"], enc["intra_v"]
    held_u = enc.get("held_u", np.zeros(0, dtype=np.int64))
    held_v = enc.get("held_v", np.zeros(0, dtype=np.int64))
    nv = len(voice_u)
    ni = len(intra_u)
    nh = len(held_u) if h_rel is not None else 0
    if nv == 0 and ni == 0 and nh == 0:
        return None, None, None

    if pair_mode.startswith("v4_physics"):
        pos = np.asarray(enc["pos"], dtype=np.float32)
        midis = np.asarray(enc["midis"], dtype=np.int64)
        blk = np.asarray(enc["x"][:, 1], dtype=np.float32)
        t_sec = np.asarray(enc["t_sec"], dtype=np.float32)
        dur_sec = np.asarray(enc["dur_sec"], dtype=np.float32)
        in_names = {inp.name for inp in pair_sess.get_inputs()}
        want_anat = ("anatomy" in in_names)
        want_dur = ("dur_u" in in_names)
        want_held = ("is_held" in in_names)

        def _run_v4_edges(
            eu: np.ndarray, ev: np.ndarray, rel: np.ndarray, is_intra_val: float, is_held_val: float
        ) -> np.ndarray:
            feeds: dict[str, np.ndarray] = {
                "h_u": np.ascontiguousarray(h_np[eu], dtype=np.float32),
                "h_v": np.ascontiguousarray(h_np[ev], dtype=np.float32),
                "rel": np.ascontiguousarray(rel, dtype=np.float32),
                "pos_u": np.ascontiguousarray(pos[eu], dtype=np.float32),
                "pos_v": np.ascontiguousarray(pos[ev], dtype=np.float32),
                "midi_u": np.ascontiguousarray(midis[eu], dtype=np.int64),
                "midi_v": np.ascontiguousarray(midis[ev], dtype=np.int64),
                "blk_u": np.ascontiguousarray(blk[eu], dtype=np.float32),
                "blk_v": np.ascontiguousarray(blk[ev], dtype=np.float32),
                "t_u": np.ascontiguousarray(t_sec[eu], dtype=np.float32),
                "t_v": np.ascontiguousarray(t_sec[ev], dtype=np.float32),
                "is_intra": np.array([is_intra_val], dtype=np.float32),
            }
            if want_dur:
                feeds["dur_u"] = np.ascontiguousarray(dur_sec[eu], dtype=np.float32)
            if want_held:
                feeds["is_held"] = np.array([is_held_val], dtype=np.float32)
            if want_anat:
                feeds["anatomy"] = np.array([anatomy], dtype=np.float32)
            lg = pair_sess.run(None, feeds)[0]
            return to_pmi_matrix_np(lg) / float(temp)

        vp = _run_v4_edges(voice_u, voice_v, v_rel, 0.0, 0.0) if nv > 0 else None
        ip = _run_v4_edges(intra_u, intra_v, i_rel, 1.0, 0.0) if ni > 0 else None
        hp = _run_v4_edges(held_u, held_v, h_rel, 0.0, 1.0) if (want_held and nh > 0 and h_rel is not None) else None
        return vp, ip, hp

    if nv == 0 and ni == 0:
        return None, None, None
    if nv > 0 and ni > 0:
        all_u = np.concatenate([voice_u, intra_u])
        all_v = np.concatenate([voice_v, intra_v])
        all_rel = np.concatenate([v_rel, i_rel], axis=0)
    elif nv > 0:
        all_u, all_v, all_rel = voice_u, voice_v, v_rel
    else:
        all_u, all_v, all_rel = intra_u, intra_v, i_rel

    logits = pair_sess.run(
        None,
        {
            "h_u": np.ascontiguousarray(h_np[all_u], dtype=np.float32),
            "h_v": np.ascontiguousarray(h_np[all_v], dtype=np.float32),
            "rel": np.ascontiguousarray(all_rel, dtype=np.float32),
        },
    )[0]
    pmi = to_pmi_matrix_np(logits) / float(temp)
    vp = pmi[:nv] if nv > 0 else None
    ip = pmi[nv:] if ni > 0 else None
    return vp, ip, None


class OnnxEnsembleServiceState:
    """Lightweight ONNX Runtime ensemble state (zero PyTorch dependency)."""

    def __init__(self, model_dir: Path, oneshot: bool = False):
        self.model_dir = model_dir
        self.oneshot = oneshot
        self.onnx_dir: Path = model_dir
        self.manifest: dict[str, Any] = {}
        self.model_entries: list[dict[str, Any]] = []
        self.base_models: list[tuple[Any, Any | None, dict[str, Any], float, float]] = []
        self.stage2_entry: dict[str, Any] | None = None
        self.stage2_sess: Any | None = None
        self.refiners: list[Any] = []
        self.ar_models: list[Any] = []
        self.use_tta: bool = True
        self.use_marginals: bool = True
        self.motif_pool: float = 0.0
        self.held_mf_alpha: float = 0.0
        self.transition_mode: str = "legacy"
        self.aux_voice_weight: float = 0.15
        self.structured_weights: dict[str, float] = _parse_structured_weights(None)
        self.device: str = "onnx:cpu"
        self.backend: str = "onnx"
        self._providers: list[Any] = ["CPUExecutionProvider"]
        self._lock = threading.Lock()
        self._feat_cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self._pred_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def _load_manifest(self) -> None:
        bundle = resolve_onnx_bundle(self.model_dir)
        if bundle is None:
            raise FileNotFoundError(
                f"Missing valid ONNX model bundle in {self.model_dir} (expected manifest.json or onnx/manifest.json). "
                "Run `python3 scripts/fingering/export_onnx.py` first."
            )
        self.onnx_dir, self.manifest = bundle
        self.use_tta = bool(self.manifest.get("use_tta", True))
        self.use_marginals = bool(self.manifest.get("use_marginals", True))
        self.motif_pool = float(self.manifest.get("motif_pool", 0.0))
        self.held_mf_alpha = float(self.manifest.get("held_mf_alpha", 0.0))
        self.transition_mode = str(self.manifest.get("transition_mode", "legacy"))
        self.aux_voice_weight = float(self.manifest.get("aux_voice_weight", 0.15))
        self.structured_weights = _parse_structured_weights(self.manifest.get("structured_weights"))
        self.model_entries = list(self.manifest.get("models", []))
        self.stage2_entry = self.manifest.get("stage2_refiner")
        if not self.model_entries:
            raise RuntimeError(f"No ONNX models listed in {self.onnx_dir / 'manifest.json'}")
        self._providers, self.device = _resolve_ort_providers(self.onnx_dir)

    def _open_session(self, path: Path) -> Any:
        import onnxruntime as ort

        so = _make_ort_session_options(oneshot=self.oneshot)
        try:
            return ort.InferenceSession(str(path), sess_options=so, providers=self._providers)
        except Exception:
            if self._providers != ["CPUExecutionProvider"]:
                self._providers = ["CPUExecutionProvider"]
                self.device = "onnx:cpu"
                return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
            raise

    def load(self) -> None:
        self._load_manifest()
        self.base_models.clear()
        for entry in self.model_entries:
            bb_sess = self._open_session(self.onnx_dir / entry["file"])
            pr_file = entry.get("pair_file")
            pr_sess = self._open_session(self.onnx_dir / pr_file) if pr_file else None
            w = float(entry.get("weight", 1.0))
            temp = float(entry.get("temperature", 1.0))
            self.base_models.append((bb_sess, pr_sess, entry, w, temp))
        self.stage2_sess = (
            self._open_session(self.onnx_dir / self.stage2_entry["file"])
            if isinstance(self.stage2_entry, dict) and self.stage2_entry.get("file")
            else None
        )
        gc.collect()

    def _get_or_encode(self, hand_req: HandRequestData) -> tuple[str, dict[str, np.ndarray], np.ndarray | None]:
        score_key = _sha_json(
            [
                hand_req.hand, round(hand_req.sec, 8), hand_req.notes, hand_req.other_hand_notes,
                hand_req.sem_features, hand_req.voice_ids,
            ]
        )
        with self._lock:
            cached = self._feat_cache.get(score_key)
            if cached is not None:
                self._feat_cache.move_to_end(score_key)
                base_enc = cached
            else:
                base_enc = None

        if base_enc is None:
            ex = {
                "name": f"req-{hand_req.hand}",
                "hand": hand_req.hand,
                "sec": hand_req.sec,
                "notes": hand_req.notes,
                "other_hand_notes": hand_req.other_hand_notes,
            }
            base_enc = encode_sequence(ex)
            hu_e, hv_e = extract_held_edges_np(base_enc["t_sec"], base_enc["dur_sec"], base_enc["slice_ids"])
            base_enc["held_u"] = hu_e
            base_enc["held_v"] = hv_e
            order0 = base_enc["order"]
            n0 = len(order0)
            if hand_req.sem_features is not None and len(hand_req.sem_features) == n0:
                base_enc["sem24"] = np.asarray(hand_req.sem_features, dtype=np.float32)[order0]
            if hand_req.voice_ids is not None and len(hand_req.voice_ids) == n0:
                vu_c, vv_c = _rebuild_voice_edges_np(base_enc, np.asarray(hand_req.voice_ids, dtype=np.int64)[order0])
                base_enc["voice_u"] = vu_c
                base_enc["voice_v"] = vv_c
            with self._lock:
                self._feat_cache[score_key] = base_enc
                if len(self._feat_cache) > CACHE_CAPACITY:
                    self._feat_cache.popitem(last=False)

        order = base_enc["order"]
        n = len(order)
        anc = (
            np.asarray(hand_req.anchors, dtype=np.int64)[order]
            if hand_req.anchors is not None and len(hand_req.anchors) == n
            else None
        )
        return score_key, base_enc, anc

    def predict_hand(self, hand_req: HandRequestData) -> tuple[dict[str, Any], bool]:
        if not hand_req.notes:
            return {"unary": [], "marg_log_probs": [], "voice_pairs": [], "intra_pairs": []}, True

        score_key, enc, anc_ord = self._get_or_encode(hand_req)
        anc_key = _sha_json(hand_req.anchors or [])
        anat_key = _sha_json(list(hand_req.anatomy))
        full_key = f"{score_key}:{anc_key}:{anat_key}"

        with self._lock:
            hit = self._pred_cache.get(full_key)
            if hit is not None:
                self._pred_cache.move_to_end(full_key)
                return hit, True

        n = len(enc["x"])
        ens_order = 2 if any(int(entry.get("crf_order", 1)) == 2 for _, _, entry, _, _ in self.base_models) else 1
        lg_total = np.zeros((n, 125 if ens_order == 2 else 25), dtype=np.float32)
        voice_u, voice_v = enc["voice_u"], enc["voice_v"]
        intra_u, intra_v = enc["intra_u"], enc["intra_v"]
        held_u = enc.get("held_u", np.zeros(0, dtype=np.int64))
        vp_total = np.zeros((len(voice_u), 25), dtype=np.float32)
        ip_total = np.zeros((len(intra_u), 25), dtype=np.float32)
        hp_total = np.zeros((len(held_u), 25), dtype=np.float32)
        hp_w_sum = 0.0
        v_rel, i_rel, h_rel = _precompute_pair_rel_np(enc)

        w_sum = sum(w for _, _, _, w, _ in self.base_models)
        for bb_sess, pr_sess, entry, w, temp in self.base_models:
            wn = w / w_sum
            m_tta = self.use_tta and bool(entry.get("use_tta_default", True))
            h_np, lg_np = _predict_full_sequence_onnx(
                bb_sess, entry, enc, tta=m_tta, anatomy=hand_req.anatomy
            )
            scaled = lg_np / temp
            if ens_order == 2 and scaled.shape[-1] == 25:
                scaled = lift_25_to_125_np(scaled)
            lg_total += wn * scaled
            if pr_sess is not None:
                pmode = str(entry.get("pair_mode", "v2"))
                vp, ip, hp = _score_pairs_onnx(
                    pr_sess, h_np, enc, v_rel, i_rel, temp,
                    pair_mode=pmode, anatomy=hand_req.anatomy, h_rel=h_rel,
                )
                if vp is not None:
                    vp_total += wn * vp
                if ip is not None:
                    ip_total += wn * ip
                if hp is not None:
                    hp_total += wn * hp
                    hp_w_sum += wn

        result = _finalize_hand_potentials(
            enc, lg_total, vp_total, ip_total, ens_order, anc_ord, self.motif_pool,
            hp_total=hp_total, hp_w_sum=hp_w_sum,
            held_mf_alpha=self.held_mf_alpha,
            transition_mode=self.transition_mode,
            aux_voice_weight=self.aux_voice_weight,
        )
        with self._lock:
            self._pred_cache[full_key] = result
            if len(self._pred_cache) > CACHE_CAPACITY:
                self._pred_cache.popitem(last=False)
        return result, False

    def predict_hands(self, hands: list[Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        parsed_hands = [parse_hand_request(raw_req) for raw_req in hands]
        if self.stage2_sess is None or not isinstance(self.stage2_entry, dict):
            results_by_hand: dict[str, Any] = {}
            cache_hits = 0
            for h_req in parsed_hands:
                res, hit = self.predict_hand(h_req)
                results_by_hand[h_req.hand] = res
                if hit:
                    cache_hits += 1
            return {
                "hands": results_by_hand,
                "use_marginals": self.use_marginals,
                "structured_weights": self.structured_weights,
                "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "cache_hits": cache_hits,
                "device": self.device,
                "backend": "onnx",
                "precision": self.manifest.get("precision", "fp32"),
                "version": self.manifest.get("version", "v2.9"),
            }

        # Dual-hand Stage-1 + Stage-2 ONNX path
        results_by_hand = {}
        staged: dict[str, dict[str, Any]] = {}
        ens_order = 2 if any(int(entry.get("crf_order", 1)) == 2 for _, _, entry, _, _ in self.base_models) else 1
        w_sum = sum(w for _, _, _, w, _ in self.base_models)
        for h_req in parsed_hands:
            if not h_req.notes:
                results_by_hand[h_req.hand] = {"unary": [], "marg_log_probs": [], "voice_pairs": [], "intra_pairs": []}
                continue
            _, enc, anc_ord = self._get_or_encode(h_req)
            n = len(enc["x"])
            lg_total = np.zeros((n, 125 if ens_order == 2 else 25), dtype=np.float32)
            voice_u, voice_v = enc["voice_u"], enc["voice_v"]
            intra_u, intra_v = enc["intra_u"], enc["intra_v"]
            held_u = enc.get("held_u", np.zeros(0, dtype=np.int64))
            vp_total = np.zeros((len(voice_u), 25), dtype=np.float32)
            ip_total = np.zeros((len(intra_u), 25), dtype=np.float32)
            hp_total = np.zeros((len(held_u), 25), dtype=np.float32)
            hp_w_sum = 0.0
            v_rel, i_rel, h_rel = _precompute_pair_rel_np(enc)
            for bb_sess, pr_sess, entry, w, temp in self.base_models:
                wn = w / w_sum
                m_tta = self.use_tta and bool(entry.get("use_tta_default", True))
                h_np, lg_np = _predict_full_sequence_onnx(bb_sess, entry, enc, tta=m_tta, anatomy=h_req.anatomy)
                scaled = lg_np / temp
                if ens_order == 2 and scaled.shape[-1] == 25:
                    scaled = lift_25_to_125_np(scaled)
                lg_total += wn * scaled
                if pr_sess is not None:
                    vp, ip, hp = _score_pairs_onnx(
                        pr_sess, h_np, enc, v_rel, i_rel, temp,
                        pair_mode=str(entry.get("pair_mode", "v2")), anatomy=h_req.anatomy, h_rel=h_rel,
                    )
                    if vp is not None: vp_total += wn * vp
                    if ip is not None: ip_total += wn * ip
                    if hp is not None: hp_total += wn * hp; hp_w_sum += wn
            lg_total -= lg_total.mean(axis=-1, keepdims=True)
            probs = np.exp(crf_125_marginals_np(lg_total)[0]).astype(np.float32)
            staged[h_req.hand] = {
                "req": h_req, "enc": enc, "anc_ord": anc_ord, "lg_total": lg_total,
                "vp_total": vp_total, "ip_total": ip_total, "hp_total": hp_total, "hp_w_sum": hp_w_sum,
                "probs": probs,
            }
        s2_alpha = float(self.stage2_entry.get("alpha", 1.0))
        s2_atlas = str(self.stage2_entry.get("atlas_version", "v2"))
        for hand_name, item in staged.items():
            opp = "LH" if hand_name == "RH" else "RH"
            partner = staged.get(opp)
            s2_feat = _compute_stage2_features_np(
                item["probs"], item["enc"],
                partner["probs"] if partner else None,
                partner["enc"] if partner else None,
                atlas_version=s2_atlas,
            )
            res_lg = _run_stage2_onnx(self.stage2_sess, self.stage2_entry, item["enc"], s2_feat, anatomy=item["req"].anatomy)
            lg_fin = item["lg_total"] + s2_alpha * res_lg
            results_by_hand[hand_name] = _finalize_hand_potentials(
                item["enc"], lg_fin, item["vp_total"], item["ip_total"], ens_order, item["anc_ord"],
                self.motif_pool, hp_total=item["hp_total"], hp_w_sum=item["hp_w_sum"],
                held_mf_alpha=self.held_mf_alpha, transition_mode=self.transition_mode,
                aux_voice_weight=self.aux_voice_weight,
            )
        return {
            "hands": results_by_hand,
            "use_marginals": self.use_marginals,
            "structured_weights": self.structured_weights,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "cache_hits": 0,
            "device": self.device,
            "backend": "onnx",
            "precision": self.manifest.get("precision", "fp32"),
            "version": self.manifest.get("version", "v2.9"),
        }

    def predict_hands_streaming(self, hands: list[Any]) -> tuple[dict[str, Any], float]:
        """One-shot streaming inference: loads one ONNX model at a time across all hands, then releases it.

        Minimizes peak memory footprint while loading each model from disk exactly once.
        """
        t_wall0 = time.perf_counter()
        t_load_total = 0.0
        t_load0 = time.perf_counter()
        self._load_manifest()
        t_load_total += time.perf_counter() - t_load0

        parsed_hands = [parse_hand_request(raw) for raw in hands]
        results_by_hand: dict[str, Any] = {}
        active_hands: list[dict[str, Any]] = []

        ens_order = 2 if any(int(entry.get("crf_order", 1)) == 2 for entry in self.model_entries) else 1
        out_dim = 125 if ens_order == 2 else 25

        for h_req in parsed_hands:
            if not h_req.notes:
                results_by_hand[h_req.hand] = {
                    "unary": [],
                    "marg_log_probs": [],
                    "voice_pairs": [],
                    "intra_pairs": [],
                }
                continue
            _, enc, anc_ord = self._get_or_encode(h_req)
            n = len(enc["x"])
            v_rel, i_rel, h_rel = _precompute_pair_rel_np(enc)
            held_u = enc.get("held_u", np.zeros(0, dtype=np.int64))
            active_hands.append(
                {
                    "req": h_req,
                    "enc": enc,
                    "anc_ord": anc_ord,
                    "v_rel": v_rel,
                    "i_rel": i_rel,
                    "h_rel": h_rel,
                    "lg_total": np.zeros((n, out_dim), dtype=np.float32),
                    "vp_total": np.zeros((len(enc["voice_u"]), 25), dtype=np.float32),
                    "ip_total": np.zeros((len(enc["intra_u"]), 25), dtype=np.float32),
                    "hp_total": np.zeros((len(held_u), 25), dtype=np.float32),
                    "hp_w_sum": 0.0,
                }
            )

        if active_hands:
            w_sum = sum(float(entry.get("weight", 1.0)) for entry in self.model_entries)
            any_pairs = any(
                len(h["enc"]["voice_u"]) + len(h["enc"]["intra_u"]) + len(h["enc"].get("held_u", ())) > 0
                for h in active_hands
            )

            for entry in self.model_entries:
                w = float(entry.get("weight", 1.0))
                wn = w / w_sum
                temp = float(entry.get("temperature", 1.0))
                m_tta = self.use_tta and bool(entry.get("use_tta_default", True))

                tl0 = time.perf_counter()
                bb_sess = self._open_session(self.onnx_dir / entry["file"])
                t_load_total += time.perf_counter() - tl0

                hs_per_hand: list[np.ndarray] = []
                for h_item in active_hands:
                    h_np, lg_np = _predict_full_sequence_onnx(
                        bb_sess, entry, h_item["enc"], tta=m_tta, anatomy=h_item["req"].anatomy
                    )
                    scaled = lg_np / temp
                    if ens_order == 2 and scaled.shape[-1] == 25:
                        scaled = lift_25_to_125_np(scaled)
                    h_item["lg_total"] += wn * scaled
                    hs_per_hand.append(h_np)

                del bb_sess

                pr_file = entry.get("pair_file")
                if pr_file and any_pairs:
                    tl1 = time.perf_counter()
                    pr_sess = self._open_session(self.onnx_dir / pr_file)
                    t_load_total += time.perf_counter() - tl1

                    pmode = str(entry.get("pair_mode", "v2"))
                    for h_item, h_np in zip(active_hands, hs_per_hand):
                        enc = h_item["enc"]
                        vp, ip, hp = _score_pairs_onnx(
                            pr_sess,
                            h_np,
                            enc,
                            h_item["v_rel"],
                            h_item["i_rel"],
                            temp,
                            pair_mode=pmode,
                            anatomy=h_item["req"].anatomy,
                            h_rel=h_item["h_rel"],
                        )
                        if vp is not None:
                            h_item["vp_total"] += wn * vp
                        if ip is not None:
                            h_item["ip_total"] += wn * ip
                        if hp is not None:
                            h_item["hp_total"] += wn * hp
                            h_item["hp_w_sum"] += wn
                    del pr_sess

                del hs_per_hand

            if isinstance(self.stage2_entry, dict) and self.stage2_entry.get("file") and ens_order == 2:
                tl2 = time.perf_counter()
                s2_sess = self._open_session(self.onnx_dir / self.stage2_entry["file"])
                t_load_total += time.perf_counter() - tl2
                s2_alpha = float(self.stage2_entry.get("alpha", 1.0))
                s2_atlas = str(self.stage2_entry.get("atlas_version", "v2"))
                by_h = {h["req"].hand: h for h in active_hands}
                for h_item in active_hands:
                    h_item["lg_total"] -= h_item["lg_total"].mean(axis=-1, keepdims=True)
                    h_item["s1_probs"] = np.exp(crf_125_marginals_np(h_item["lg_total"])[0]).astype(np.float32)
                for h_item in active_hands:
                    opp = "LH" if h_item["req"].hand == "RH" else "RH"
                    partner = by_h.get(opp)
                    s2_feat = _compute_stage2_features_np(
                        h_item["s1_probs"], h_item["enc"],
                        partner["s1_probs"] if partner else None,
                        partner["enc"] if partner else None,
                        atlas_version=s2_atlas,
                    )
                    res_lg = _run_stage2_onnx(s2_sess, self.stage2_entry, h_item["enc"], s2_feat, anatomy=h_item["req"].anatomy)
                    h_item["lg_total"] = h_item["lg_total"] + s2_alpha * res_lg
                del s2_sess

            for h_item in active_hands:
                results_by_hand[h_item["req"].hand] = _finalize_hand_potentials(
                    h_item["enc"],
                    h_item["lg_total"],
                    h_item["vp_total"],
                    h_item["ip_total"],
                    ens_order,
                    h_item["anc_ord"],
                    self.motif_pool,
                    hp_total=h_item["hp_total"],
                    hp_w_sum=h_item["hp_w_sum"],
                    held_mf_alpha=self.held_mf_alpha,
                    transition_mode=self.transition_mode,
                    aux_voice_weight=self.aux_voice_weight,
                )

        total_elapsed_ms = (time.perf_counter() - t_wall0) * 1000.0
        load_ms = round(t_load_total * 1000.0, 2)
        inference_ms = round(max(0.0, total_elapsed_ms - load_ms), 2)
        result = {
            "hands": results_by_hand,
            "use_marginals": self.use_marginals,
            "structured_weights": self.structured_weights,
            "inference_ms": inference_ms,
            "cache_hits": 0,
            "device": self.device,
            "backend": "onnx",
            "precision": self.manifest.get("precision", "fp32"),
            "version": self.manifest.get("version", "v2.9"),
        }
        return result, load_ms


class EnsembleServiceState:
    """PyTorch fallback inference engine (used when ONNX artifacts/runtime are unavailable or opted out)."""

    def __init__(self, model_dir: Path, device: Any):
        self.model_dir = model_dir
        self.device = device
        self.backend = "torch"
        self.manifest: dict[str, Any] = {}
        self.base_models: list[tuple[Any, float, float]] = []
        self.refiners: list[tuple[Any, float, float]] = []
        self.ar_models: list[tuple[Any, float, float]] = []
        self.use_tta: bool = True
        self.use_marginals: bool = True
        self.motif_pool: float = 0.0
        self.held_mf_alpha: float = 0.0
        self.transition_mode: str = "legacy"
        self.aux_voice_weight: float = 0.15
        self.ar_alpha: float = 0.25
        self.ar_beam: int = 8
        self.structured_weights: dict[str, float] = _parse_structured_weights(None)
        self._lock = threading.Lock()
        self._feat_cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self._pred_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def load(self) -> None:
        from models import ArMotorNet, IterativeMotorRefiner
        from predict_eval import load_any_checkpoint

        _configure_cpu_threads(self.device)
        manifest_path = self.model_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing model manifest: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.use_tta = bool(self.manifest.get("use_tta", True))
        self.use_marginals = bool(self.manifest.get("use_marginals", True))
        self.motif_pool = float(self.manifest.get("motif_pool", 0.0))
        self.held_mf_alpha = float(self.manifest.get("held_mf_alpha", 0.0))
        self.transition_mode = str(self.manifest.get("transition_mode", "legacy"))
        self.aux_voice_weight = float(self.manifest.get("aux_voice_weight", 0.15))
        self.ar_alpha = float(self.manifest.get("ar_alpha", 0.25))
        self.ar_beam = int(self.manifest.get("ar_beam", 8))
        self.structured_weights = _parse_structured_weights(self.manifest.get("structured_weights"))

        self.base_models.clear()
        self.refiners.clear()
        self.ar_models.clear()
        for entry in self.manifest.get("models", []):
            ckpt_path = self.model_dir / entry["file"]
            w = float(entry.get("weight", 1.0))
            model, ckpt = load_any_checkpoint(ckpt_path, self.device)
            temp = float(entry.get("temperature", ckpt.get("temperature", 1.0)))
            if isinstance(model, IterativeMotorRefiner):
                self.refiners.append((model, w, temp))
            elif isinstance(model, ArMotorNet):
                self.ar_models.append((model, w, temp))
            else:
                self.base_models.append((model, w, temp))
        if not self.base_models:
            raise RuntimeError(f"No base models loaded from {manifest_path}")
        gc.collect()

    def _get_or_encode(self, hand_req: HandRequestData) -> tuple[str, dict[str, np.ndarray], np.ndarray | None]:
        score_key = _sha_json(
            [hand_req.hand, round(hand_req.sec, 8), hand_req.notes, hand_req.other_hand_notes]
        )
        with self._lock:
            cached = self._feat_cache.get(score_key)
            if cached is not None:
                self._feat_cache.move_to_end(score_key)
                base_enc = cached
            else:
                base_enc = None

        if base_enc is None:
            ex = {
                "name": f"req-{hand_req.hand}",
                "hand": hand_req.hand,
                "sec": hand_req.sec,
                "notes": hand_req.notes,
                "other_hand_notes": hand_req.other_hand_notes,
            }
            base_enc = encode_sequence(ex)
            hu_e, hv_e = extract_held_edges_np(base_enc["t_sec"], base_enc["dur_sec"], base_enc["slice_ids"])
            base_enc["held_u"] = hu_e
            base_enc["held_v"] = hv_e
            order0 = base_enc["order"]
            n0 = len(order0)
            if hand_req.sem_features is not None and len(hand_req.sem_features) == n0:
                base_enc["sem24"] = np.asarray(hand_req.sem_features, dtype=np.float32)[order0]
            if hand_req.voice_ids is not None and len(hand_req.voice_ids) == n0:
                vu_c, vv_c = _rebuild_voice_edges_np(base_enc, np.asarray(hand_req.voice_ids, dtype=np.int64)[order0])
                base_enc["voice_u"] = vu_c
                base_enc["voice_v"] = vv_c
            with self._lock:
                self._feat_cache[score_key] = base_enc
                if len(self._feat_cache) > CACHE_CAPACITY:
                    self._feat_cache.popitem(last=False)

        order = base_enc["order"]
        n = len(order)
        anc = (
            np.asarray(hand_req.anchors, dtype=np.int64)[order]
            if hand_req.anchors is not None and len(hand_req.anchors) == n
            else None
        )
        return score_key, base_enc, anc

    def predict_hand(self, hand_req: HandRequestData) -> tuple[dict[str, Any], bool]:
        if not hand_req.notes:
            return {"unary": [], "marg_log_probs": [], "voice_pairs": [], "intra_pairs": []}, True

        import torch
        from models import compute_motor_state_features
        from models.v4_architectures import V4FingeringBase
        from predict_eval import blend_ar_marginals_np
        from predict_eval_v4 import _score_v4_edges
        from train import predict_full_sequence
        from train_v4 import predict_v4_sequence

        score_key, enc, anc_ord = self._get_or_encode(hand_req)
        anc_key = _sha_json(hand_req.anchors or [])
        anat_key = _sha_json(list(hand_req.anatomy))
        full_key = f"{score_key}:{anc_key}:{anat_key}"

        with self._lock:
            hit = self._pred_cache.get(full_key)
            if hit is not None:
                self._pred_cache.move_to_end(full_key)
                return hit, True

        with torch.inference_mode():
            n = len(enc["x"])
            ens_order = 2 if any(getattr(m, "crf_order", 1) == 2 for m, _, _ in self.base_models + self.refiners) else 1
            lg_total = np.zeros((n, 125 if ens_order == 2 else 25), dtype=np.float32)
            voice_u, voice_v = enc["voice_u"], enc["voice_v"]
            intra_u, intra_v = enc["intra_u"], enc["intra_v"]
            held_u = enc.get("held_u", np.zeros(0, dtype=np.int64))
            held_v = enc.get("held_v", np.zeros(0, dtype=np.int64))
            vp_total = np.zeros((len(voice_u), 25), dtype=np.float32)
            ip_total = np.zeros((len(intra_u), 25), dtype=np.float32)
            hp_total = np.zeros((len(held_u), 25), dtype=np.float32)
            hp_w_sum = 0.0
            v_rel_np, i_rel_np, _ = _precompute_pair_rel_np(enc)
            v_rel_t = torch.from_numpy(v_rel_np).to(self.device) if len(voice_u) > 0 else None
            i_rel_t = torch.from_numpy(i_rel_np).to(self.device) if len(intra_u) > 0 else None
            vu_t = torch.from_numpy(voice_u).to(self.device) if len(voice_u) > 0 else None
            vv_t = torch.from_numpy(voice_v).to(self.device) if len(voice_u) > 0 else None
            iu_t = torch.from_numpy(intra_u).to(self.device) if len(intra_u) > 0 else None
            iv_t = torch.from_numpy(intra_v).to(self.device) if len(intra_u) > 0 else None
            v4_style_id = int(self.manifest.get("style_id", 0))
            has_v4 = any(isinstance(m, V4FingeringBase) for m, _, _ in self.base_models)
            if has_v4:
                black_t = torch.from_numpy(enc["x"][:, 1]).to(self.device)
                bpos_t = torch.from_numpy(enc["pos"]).to(self.device)
                bmid_t = torch.from_numpy(enc["midis"]).to(self.device)
                bt_t = torch.from_numpy(enc["t_sec"]).to(self.device)
                bdur_t = torch.from_numpy(enc["dur_sec"]).to(self.device)
                if "held_u" not in enc:
                    hu_e, hv_e = extract_held_edges_np(enc["t_sec"], enc["dur_sec"], enc["slice_ids"])
                    enc = {**enc, "held_u": hu_e, "held_v": hv_e}

            def add_pair_scores(model: Any, h_np: np.ndarray, weight: float, temp: float) -> None:
                nonlocal vp_total, ip_total, hp_total, hp_w_sum
                h_t = torch.from_numpy(h_np).to(self.device)
                if isinstance(model, V4FingeringBase):
                    supports_anat = bool(
                        getattr(model, "use_anatomy_film", False) or getattr(model, "use_ulnar_trigram", False)
                    )
                    anat_t = (
                        torch.tensor([hand_req.anatomy], dtype=torch.float32, device=self.device)
                        if supports_anat
                        else None
                    )
                    if len(voice_u) > 0:
                        vp = _score_v4_edges(model, model.voice_pair_head, h_t, bpos_t, bmid_t, bt_t, bdur_t, black_t, voice_u, voice_v, False, False, self.device, anatomy_vec=anat_t)
                        vp_total += weight * (to_pmi_matrix_np(vp) / temp)
                    if len(intra_u) > 0:
                        ip = _score_v4_edges(model, model.intra_pair_head, h_t, bpos_t, bmid_t, bt_t, bdur_t, black_t, intra_u, intra_v, True, False, self.device, anatomy_vec=anat_t)
                        ip_total += weight * (to_pmi_matrix_np(ip) / temp)
                    if len(held_u) > 0:
                        hp = _score_v4_edges(model, model.held_pair_head, h_t, bpos_t, bmid_t, bt_t, bdur_t, black_t, held_u, held_v, False, True, self.device, anatomy_vec=anat_t)
                        hp_total += weight * (to_pmi_matrix_np(hp) / temp)
                        hp_w_sum += weight
                    return
                if vu_t is not None and vv_t is not None and v_rel_t is not None:
                    vp = model.heads.score_pairs(h_t[vu_t], h_t[vv_t], v_rel_t).float().cpu().numpy()
                    vp_total += weight * (to_pmi_matrix_np(vp) / temp)
                if iu_t is not None and iv_t is not None and i_rel_t is not None:
                    ip = model.heads.score_pairs(h_t[iu_t], h_t[iv_t], i_rel_t).float().cpu().numpy()
                    ip_total += weight * (to_pmi_matrix_np(ip) / temp)

            w_sum = sum(w for _, w, _ in self.base_models)
            for model, w, temp in self.base_models:
                wn = w / w_sum
                if isinstance(model, V4FingeringBase):
                    supports_anat = bool(
                        getattr(model, "use_anatomy_film", False) or getattr(model, "use_ulnar_trigram", False)
                    )
                    m_in = int(getattr(model, "in_dim", 240))
                    enc_m = enc if enc["x"].shape[-1] == m_in else {**enc, "x": _prepare_x_for_dim(enc, m_in, sem_mode="all")}
                    v4_out = predict_v4_sequence(
                        model, enc_m, self.device,
                        style_id=v4_style_id,
                        disentangle_hand_role=bool(getattr(model, "use_hand_role", True)),
                        tta_weight=0.0,
                        anatomy_vec=(hand_req.anatomy if supports_anat else None),
                    )
                    h_np, lg_np = v4_out["h"], v4_out["crf_logits"]
                else:
                    m_tta = self.use_tta and getattr(model, "use_tta_default", True)
                    h_np, lg_np = predict_full_sequence(model, enc, self.device, tta=m_tta)
                scaled = lg_np / temp
                if ens_order == 2 and scaled.shape[-1] == 25:
                    scaled = lift_25_to_125_np(scaled)
                lg_total += wn * scaled
                add_pair_scores(model, h_np, wn, temp)

            if self.refiners:
                rw_sum = sum(w for _, w, _ in self.refiners)
                if ens_order == 2:
                    q_cur = np.exp(crf_125_marginals_np(lg_total, anchors=anc_ord)[0])
                else:
                    q_cur = np.exp(crf_25_marginals_np(lg_total, anchors=anc_ord))
                enc_ref = {
                    **enc,
                    "motor_x": compute_motor_state_features(q_cur, enc["pos"], enc["t_sec"], enc["slice_ids"]),
                }
                dl_sum = np.zeros_like(lg_total)
                for ref_m, rw, rtemp in self.refiners:
                    rwn = rw / rw_sum
                    r_tta = self.use_tta and getattr(ref_m, "use_tta_default", True)
                    h_r, dl = predict_full_sequence(ref_m, enc_ref, self.device, tta=r_tta)
                    dl_s = dl / rtemp
                    if ens_order == 2 and dl_s.shape[-1] == 25:
                        dl_s = lift_25_to_125_np(dl_s)
                    dl_sum += rwn * dl_s
                    add_pair_scores(ref_m, h_r, rwn, rtemp)
                lg_total = lg_total + dl_sum
                lg_total = lg_total - lg_total.mean(axis=-1, keepdims=True)

            ar_blender = None
            if self.ar_models and self.ar_alpha > 0.0:
                anc_orig = (
                    np.asarray(hand_req.anchors, dtype=np.int64)
                    if hand_req.anchors is not None and len(hand_req.anchors) == n
                    else None
                )

                def _blend_ar(marg_orig: np.ndarray, inv_order: np.ndarray) -> np.ndarray:
                    return blend_ar_marginals_np(
                        marg_orig,
                        self.ar_models,
                        enc,
                        self.device,
                        anc_ord,
                        anc_orig,
                        inv_order,
                        self.use_tta,
                        self.ar_alpha,
                        self.ar_beam,
                    )

                ar_blender = _blend_ar

            result = _finalize_hand_potentials(
                enc, lg_total, vp_total, ip_total, ens_order, anc_ord, self.motif_pool,
                ar_blender=ar_blender,
                hp_total=hp_total,
                hp_w_sum=hp_w_sum,
                held_mf_alpha=self.held_mf_alpha,
                transition_mode=self.transition_mode,
                aux_voice_weight=self.aux_voice_weight,
            )

        with self._lock:
            self._pred_cache[full_key] = result
            if len(self._pred_cache) > CACHE_CAPACITY:
                self._pred_cache.popitem(last=False)
        return result, False

    def predict_hands(self, hands: list[Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        results_by_hand: dict[str, Any] = {}
        cache_hits = 0
        for raw_req in hands:
            h_req = parse_hand_request(raw_req)
            res, hit = self.predict_hand(h_req)
            results_by_hand[h_req.hand] = res
            if hit:
                cache_hits += 1
        return {
            "hands": results_by_hand,
            "use_marginals": self.use_marginals,
            "structured_weights": self.structured_weights,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "cache_hits": cache_hits,
            "device": f"torch:{self.device}",
            "backend": "torch",
            "version": self.manifest.get("version", "v2.9"),
        }


def create_service_state(model_dir: Path, oneshot: bool = False) -> OnnxEnsembleServiceState | EnsembleServiceState:
    backend = resolve_backend(model_dir)
    if backend == "onnx":
        return OnnxEnsembleServiceState(model_dir, oneshot=oneshot)
    return EnsembleServiceState(model_dir, select_device())


def run_oneshot_predict(payload: dict[str, Any], model_dir: Path | str | None = None) -> dict[str, Any]:
    """Run one-shot ensemble inference for a single request payload and return JSON-ready output."""
    if not isinstance(payload, dict) or not isinstance(payload.get("hands"), list):
        raise ValueError("Request payload must be a JSON object with a 'hands' list")
    resolved_dir = resolve_model_dir(model_dir)
    backend = resolve_backend(resolved_dir)
    if backend == "onnx":
        state = OnnxEnsembleServiceState(resolved_dir, oneshot=True)
        result, load_ms = state.predict_hands_streaming(payload["hands"])
        result["load_ms"] = load_ms
        result["mode"] = "on-demand"
        return result

    t_load0 = time.perf_counter()
    state_pt = EnsembleServiceState(resolved_dir, select_device())
    state_pt.load()
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
    result = state_pt.predict_hands(payload["hands"])
    result["load_ms"] = load_ms
    result["mode"] = "on-demand"
    return result


def create_app(model_dir: Path | None = None) -> Any:
    from fastapi import Body, FastAPI, HTTPException
    from pydantic import BaseModel, Field

    class HandPredictRequest(BaseModel):
        hand: str = Field(..., pattern="^(RH|LH)$")
        sec: float = Field(..., gt=0)
        notes: list[list[float]]
        anchors: list[int] | None = None
        other_hand_notes: list[list[float]] | None = None
        anatomy: dict[str, float] | list[float] | None = None
        sem_features: list[list[float]] | None = None
        voice_ids: list[int] | None = None

    class PredictRequest(BaseModel):
        hands: list[HandPredictRequest]

    resolved_dir = resolve_model_dir(model_dir)
    state = create_service_state(resolved_dir, oneshot=False)

    def _has_weights() -> bool:
        return resolve_onnx_bundle(state.model_dir) is not None or (state.model_dir / "manifest.json").exists()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if _has_weights():
            state.load()
        yield

    app = FastAPI(title="Auto-Fingering V2.9 Inference Service", lifespan=lifespan)
    app.state.ensemble = state

    @app.get("/health")
    def health() -> dict[str, Any]:
        loaded = len(state.base_models) > 0
        return {
            "ok": loaded,
            "version": state.manifest.get("version", "v2.9"),
            "backend": state.backend,
            "device": str(state.device),
            "base_models": len(state.base_models),
            "refiners": len(state.refiners),
            "ar_models": len(state.ar_models),
            "models": len(state.base_models) + len(state.refiners) + len(state.ar_models),
            "use_marginals": state.use_marginals,
            "use_tta": state.use_tta,
            "motif_pool": state.motif_pool,
            "structured_weights": state.structured_weights,
        }

    @app.post("/predict")
    def predict(raw_req: dict[str, Any] = Body(...)) -> dict[str, Any]:
        req = PredictRequest.model_validate(raw_req)
        if not state.base_models:
            if _has_weights():
                state.load()
            else:
                raise HTTPException(
                    status_code=503,
                    detail=f"No ensemble weights loaded in {state.model_dir}. Run scripts/fingering/download_weights.py first.",
                )
        return state.predict_hands(req.hands)

    return app


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lightweight ONNX/PyTorch piano fingering inference CLI.")
    parser.add_argument("--oneshot", action="store_true", help="Run a single prediction and exit immediately.")
    parser.add_argument("--health", action="store_true", help="Print model manifest & backend info and exit.")
    parser.add_argument("--model-dir", type=str, default=None, help="Directory containing manifest.json or onnx/.")
    parser.add_argument("--input", type=str, default="-", help="Input JSON path (default: stdin '-').")
    parser.add_argument("--output", type=str, default="-", help="Output JSON path (default: stdout '-').")
    args = parser.parse_args(argv)

    resolved_dir = resolve_model_dir(args.model_dir)
    if args.health:
        try:
            backend = resolve_backend(resolved_dir)
        except Exception as err:
            print(json.dumps({"ok": False, "error": str(err)}))
            return 1

        if backend == "onnx":
            bundle = resolve_onnx_bundle(resolved_dir)
            if bundle is None:
                print(json.dumps({"ok": False, "backend": "onnx", "error": f"Missing ONNX bundle in {resolved_dir}"}))
                return 1
            onnx_dir, manifest = bundle
            _, device_tag = _resolve_ort_providers(onnx_dir)
            models = manifest.get("models", [])
            out = {
                "ok": len(models) > 0,
                "mode": "on-demand",
                "backend": "onnx",
                "precision": manifest.get("precision", "fp32"),
                "version": manifest.get("version", "v2.9"),
                "device": device_tag,
                "models": len(models),
                "use_marginals": bool(manifest.get("use_marginals", True)),
                "use_tta": bool(manifest.get("use_tta", True)),
            }
            print(json.dumps(out, ensure_ascii=True))
            return 0 if out["ok"] else 1

        manifest_path = resolved_dir / "manifest.json"
        if not manifest_path.exists():
            print(json.dumps({"ok": False, "backend": "torch", "error": f"Missing model manifest: {manifest_path}"}))
            return 1
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        models = manifest.get("models", [])
        out = {
            "ok": len(models) > 0,
            "mode": "on-demand",
            "backend": "torch",
            "version": manifest.get("version", "v2.9"),
            "device": f"torch:{select_device()}",
            "models": len(models),
            "use_marginals": bool(manifest.get("use_marginals", True)),
            "use_tta": bool(manifest.get("use_tta", True)),
        }
        print(json.dumps(out, ensure_ascii=True))
        return 0 if out["ok"] else 1

    raw_text = (
        sys.stdin.read()
        if args.input == "-"
        else Path(args.input).read_text(encoding="utf-8")
    )
    payload = json.loads(raw_text)
    result = run_oneshot_predict(payload, model_dir=resolved_dir)
    encoded = json.dumps(result, separators=(",", ":"), ensure_ascii=True)
    if args.output == "-":
        sys.stdout.write(encoded)
        sys.stdout.flush()
    else:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(encoded, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())

try:
    app = create_app()
except ImportError:
    app = None
