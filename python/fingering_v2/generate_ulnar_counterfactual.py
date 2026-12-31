"""Offline Risk-Window Temperature-Softened Counterfactual Teacher Generator (Phase 2B).

Generates counterfactual optimal trajectories (`y_cf`, exact 2nd-order 125-state Viterbi)
and exact Forward-Backward CRF soft marginals (`q_cf`, shape `(T, 5)` float16) across
sampled `(flex34, flex45)` anatomy profiles without needing any beginner human labels.

Algorithm (`docs/ulnar-coupling-beginner-fingering-plan.md` §5.3):
  1. Compute O(T) 8-step lookback static ulnar risk envelope `r_k in [0, 1]`.
  2. Locally soften frozen professional V4 125-dim unary & 1st-order transition potentials
     inside risk windows (`u_soft = u / (1 + 1.2 * s_max * r_k)`,
     `T_soft = T / (1 + 0.35 * s_max * r_k)`) while strictly anchoring non-risk phrasing at `tau=1.0`.
  3. Inject full-weight Phase-1 ulnar guardrail energy (`guard_25` + `osc_125`) plus
     3x3 MuJoCo bilinear physical delta energy from `mujoco_physics_atlas_ulnar.npz`.
  4. Solve exact 125-state Viterbi path & Forward-Backward marginal probabilities.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

V2_PY_DIR = Path(__file__).resolve().parent
if str(V2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(V2_PY_DIR))

from crf_np import crf_125_marginals_np, crf_125_viterbi_np, lift_25_to_125_np  # noqa: E402
from physics_prior import BiomechanicalPhysicsEngine  # noqa: E402

DEFAULT_PROFILES: list[tuple[float, float, float]] = [
    (1.0, 0.05, 0.15),  # severe beginner
    (1.0, 0.20, 0.30),  # beginner preset (Gate-2 target)
    (1.0, 0.40, 0.50),  # early developing
    (1.0, 0.60, 0.70),  # developing preset
    (1.0, 0.20, 0.75),  # asymmetric tight 3-4, loose 4-5
    (1.0, 0.75, 0.20),  # asymmetric loose 3-4, tight 4-5
]


def compute_static_ulnar_risk_envelope(
    pos: np.ndarray,
    midis: np.ndarray,
    black: np.ndarray,
    t_sec: np.ndarray,
    slice_ids: np.ndarray,
    lookback: int = 8,
    decay: float = 0.85,
) -> np.ndarray:
    """Compute O(T) 8-step lookback static ulnar risk envelope `r_k in [0, 1]`."""
    n = len(pos)
    risk = np.zeros(n, dtype=np.float32)
    if n <= 1:
        return risk

    # (A) Multi-note chord outer/upper ulnar intervals (tight 2-4st or awkward B/W offset near top of chord)
    _, sl_starts = np.unique(slice_ids, return_index=True)
    sl_ends = np.append(sl_starts[1:], n)
    for st, en in zip(sl_starts, sl_ends):
        k = en - st
        if k >= 2:
            # Check outer ulnar adjacency (upper notes in RH-canonical pos order)
            for idx in range(max(st, en - 3), en - 1):
                d_wk = abs(float(pos[idx + 1] - pos[idx])) * 0.5
                dm = abs(int(midis[idx + 1] - midis[idx]))
                awk_bw = (black[idx] < 0.5) and (black[idx + 1] > 0.5)
                if (1.35 <= d_wk <= 3.2) or (awk_bw and dm <= 5) or (k >= 3 and idx >= en - 2):
                    val = 0.85 if (d_wk >= 1.7 or awk_bw) else 0.55
                    risk[st:en] = np.maximum(risk[st:en], val)

    # (B) Fast sequential trills / turns / rapid passages (dt_win < 0.70s or fast B/W shear steps)
    for i in range(1, n):
        if slice_ids[i] == slice_ids[i - 1]:
            continue
        dt = float(t_sec[i] - t_sec[i - 1])
        d_wk = float(pos[i] - pos[i - 1]) * 0.5
        if 0.0 < dt < 0.35 and abs(d_wk) <= 2.8:
            risk[i] = max(risk[i], min(1.0, 0.55 * (0.35 - dt) / 0.35 + 0.25))
            if (d_wk > 0.2 and black[i - 1] < 0.5 and black[i] > 0.5) or (
                d_wk < -0.2 and black[i] < 0.5 and black[i - 1] > 0.5
            ):
                risk[i] = max(risk[i], 0.85)
        if i >= 2 and slice_ids[i - 1] > slice_ids[i - 2]:
            dt_win = float(t_sec[i] - t_sec[i - 2])
            if 0.0 < dt_win < 0.70:
                dm1 = abs(int(midis[i] - midis[i - 1]))
                dm2 = abs(int(midis[i - 1] - midis[i - 2]))
                is_osc_contour = (midis[i] == midis[i - 2]) and (midis[i] != midis[i - 1]) and (1 <= dm1 <= 4)
                is_fast_run = (1 <= dm1 <= 3) and (1 <= dm2 <= 3) and dt_win < 0.42
                if is_osc_contour:
                    r_val = min(1.0, 0.95 * (0.70 - dt_win) / 0.50 + 0.25)
                    risk[i - 2 : i + 1] = np.maximum(risk[i - 2 : i + 1], r_val)
                elif is_fast_run:
                    risk[i - 2 : i + 1] = np.maximum(risk[i - 2 : i + 1], 0.55)

    # Backward propagation over `lookback` notes (allows 4-8 note ahead hand-position planning)
    if lookback > 0:
        for i in range(n - 1, -1, -1):
            ri = float(risk[i])
            if ri <= 1e-4:
                continue
            cur = ri
            lo = max(0, i - lookback)
            for j in range(i - 1, lo - 1, -1):
                cur *= decay
                if cur > risk[j]:
                    risk[j] = cur
    return np.clip(risk, 0.0, 1.0)


def soften_and_decode_counterfactual(
    eng: BiomechanicalPhysicsEngine,
    enc: dict[str, np.ndarray],
    raw_logits_125: np.ndarray,
    anatomy: tuple[float, float, float],
    *,
    alpha_cf: float = 1.2,
    beta_guard: float = 0.65,
    beta_osc: float = 0.65,
    beta_mj: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Run risk-window temperature softening + physical guardrail + exact 125-state Viterbi/FB."""
    n = len(enc["x"])
    pos_np = np.asarray(enc["pos"], dtype=np.float32)
    midis_np = np.asarray(enc["midis"], dtype=np.int64)
    black_np = np.asarray(enc["x"][:, 1], dtype=np.float32)
    t_np = np.asarray(enc["t_sec"], dtype=np.float32)
    dur_np = np.asarray(enc["dur_sec"], dtype=np.float32)
    sl_np = np.asarray(enc["slice_ids"], dtype=np.int64)

    span_scale, flex34, flex45 = anatomy
    s_max = max(1.0 - flex34, 1.0 - flex45)
    risk = compute_static_ulnar_risk_envelope(pos_np, midis_np, black_np, t_np, sl_np)

    # 1. Decompose frozen V4 125-dim potential into unary + 1st-order + 2nd-order residual
    lg_5 = np.asarray(raw_logits_125, dtype=np.float32).reshape(n, 5, 5, 5)
    u = lg_5.mean(axis=(1, 2), keepdims=True)
    t1 = lg_5.mean(axis=1, keepdims=True) - u
    r2 = lg_5 - u - t1

    u_soft = u / (1.0 + alpha_cf * s_max * risk[:, None, None, None])
    t1_soft = t1 / (1.0 + 0.35 * s_max * risk[:, None, None, None])
    lg_cf = (u_soft + t1_soft + r2).reshape(n, 125).astype(np.float64)

    # 2. Exact Phase-1 ulnar guardrail energy + 3x3 MuJoCo bilinear delta energy
    with torch.no_grad():
        pos_t = torch.from_numpy(pos_np).unsqueeze(0)
        mid_t = torch.from_numpy(midis_np).unsqueeze(0)
        blk_t = torch.from_numpy(black_np).unsqueeze(0)
        t_t = torch.from_numpy(t_np).unsqueeze(0)
        dur_t = torch.from_numpy(dur_np).unsqueeze(0)
        sl_t = torch.from_numpy(sl_np).unsqueeze(0)
        val_t = torch.ones((1, n), dtype=torch.bool)
        anat_t = torch.tensor([[span_scale, flex34, flex45]], dtype=torch.float32)

        guard_25_t, osc_125_t = eng.compute_ulnar_guardrail_energies(
            pos_t, mid_t, blk_t, t_t, dur_t, sl_t, val_t, anat_t
        )
        guard_25 = guard_25_t[0].numpy()  # (n, 25)
        osc_125 = osc_125_t[0].numpy()    # (n, 125)

        # 3x3 MuJoCo bilinear delta penalty relative to standard (1.0, 1.0)
        mj_delta_25 = np.zeros((n, 25), dtype=np.float32)
        if n > 1 and eng.has_ulnar_atlas:
            st_std = eng.compute_step_transition_physics(pos_t, mid_t, blk_t, t_t, dur_t, sl_t, val_t, anatomy_vec=None)[0].numpy()
            st_beg = eng.compute_step_transition_physics(pos_t, mid_t, blk_t, t_t, dur_t, sl_t, val_t, anatomy_vec=anat_t)[0].numpy()
            # Channels 0 (tip_err / dq_work), 1 (joint_effort), 2 (wrist_rot) positive increase under beginner stiffness
            d0 = np.maximum(0.0, st_beg[..., 0] - st_std[..., 0])
            d1 = np.maximum(0.0, st_beg[..., 1] - st_std[..., 1])
            d2 = np.maximum(0.0, st_beg[..., 2] - st_std[..., 2])
            mj_delta_25 = (1.4 * d0 + 1.2 * d1 + 0.8 * d2).astype(np.float32)

    pen_25 = beta_guard * guard_25 + beta_mj * mj_delta_25
    lg_cf -= lift_25_to_125_np(pen_25).astype(np.float64)
    lg_cf -= (beta_osc * osc_125).astype(np.float64)

    # Multi-slice held-overlap ulnar lock bias (for non-adjacent held edges u -> v)
    hu = enc.get("held_u")
    hv = enc.get("held_v")
    if hu is not None and len(hu) > 0 and s_max > 1e-4:
        # Estimate held finger at u from frozen expert Viterbi (fast proxy for multi-slice sustained voice)
        y_exp = crf_125_viterbi_np(np.asarray(raw_logits_125, dtype=np.float64))
        s34 = 1.0 - flex34
        s45 = 1.0 - flex45
        lg_5_cf = lg_cf.reshape(n, 5, 5, 5)
        for u_i, v_i in zip(hu, hv):
            if v_i <= u_i + 1:
                continue  # already handled exactly by adjacent step guard_25
            fu = int(y_exp[u_i])  # 1..5
            if fu == 3 and s34 > 0:
                lg_5_cf[v_i, :, :, 3] -= beta_guard * 3.5 * s34
            elif fu == 4:
                if s34 > 0:
                    lg_5_cf[v_i, :, :, 2] -= beta_guard * 3.5 * s34
                if s45 > 0:
                    lg_5_cf[v_i, :, :, 4] -= beta_guard * 2.8 * s45
            elif fu == 5 and s45 > 0:
                lg_5_cf[v_i, :, :, 3] -= beta_guard * 2.8 * s45

    # 3. Exact 2nd-order Viterbi path & Forward-Backward marginal probabilities
    y_cf = crf_125_viterbi_np(lg_cf).astype(np.int8)
    log_q_cf = crf_125_marginals_np(lg_cf)[0]
    q_cf = np.exp(np.clip(log_q_cf, -30.0, 0.0)).astype(np.float16)

    # Diagnostic metrics against frozen expert Viterbi
    y_raw = crf_125_viterbi_np(np.asarray(raw_logits_125, dtype=np.float64))
    changed = int((y_cf != y_raw).sum())
    # Guardrail energy along raw vs counterfactual paths
    raw_g = 0.0
    cf_g = 0.0
    raw_o = 0.0
    cf_o = 0.0
    if n > 1:
        idx_raw = (y_raw[:-1] - 1) * 5 + (y_raw[1:] - 1)
        idx_cf = (y_cf[:-1].astype(np.int64) - 1) * 5 + (y_cf[1:].astype(np.int64) - 1)
        raw_g = float(guard_25[1:, :][np.arange(n - 1), idx_raw].sum())
        cf_g = float(guard_25[1:, :][np.arange(n - 1), idx_cf].sum())
    if n > 2:
        t_raw = (y_raw[:-2] - 1) * 25 + (y_raw[1:-1] - 1) * 5 + (y_raw[2:] - 1)
        t_cf = (y_cf[:-2].astype(np.int64) - 1) * 25 + (y_cf[1:-1].astype(np.int64) - 1) * 5 + (y_cf[2:].astype(np.int64) - 1)
        raw_o = float(osc_125[2:, :][np.arange(n - 2), t_raw].sum())
        cf_o = float(osc_125[2:, :][np.arange(n - 2), t_cf].sum())

    # Gentle 4-finger retention on zero-risk steps where expert used finger 4
    easy_f4_mask = (risk < 0.05) & (y_raw == 4)
    easy_f4_tot = int(easy_f4_mask.sum())
    easy_f4_kept = int((easy_f4_mask & (y_cf == 4)).sum())

    stats = {
        "notes": float(n),
        "changed": float(changed),
        "raw_guard": raw_g,
        "cf_guard": cf_g,
        "raw_osc": raw_o,
        "cf_osc": cf_o,
        "easy_f4_tot": float(easy_f4_tot),
        "easy_f4_kept": float(easy_f4_kept),
    }
    return y_cf, q_cf, stats


_WORKER_ENG: BiomechanicalPhysicsEngine | None = None


def _init_worker(atlas_version: str = "v1") -> None:
    global _WORKER_ENG
    torch.set_num_threads(1)
    _WORKER_ENG = BiomechanicalPhysicsEngine(atlas_version=atlas_version)


def _process_chunk(
    args: tuple[list[tuple[str, dict[str, np.ndarray], np.ndarray]], list[tuple[float, float, float]], float, float, float, float]
) -> tuple[list[tuple[str, list[tuple[np.ndarray, np.ndarray]]]], list[dict[str, float]]]:
    chunk, profiles, alpha_cf, beta_guard, beta_osc, beta_mj = args
    assert _WORKER_ENG is not None
    out_rows = []
    agg_stats = [
        {"notes": 0.0, "changed": 0.0, "raw_guard": 0.0, "cf_guard": 0.0, "raw_osc": 0.0, "cf_osc": 0.0, "easy_f4_tot": 0.0, "easy_f4_kept": 0.0}
        for _ in profiles
    ]
    for name, enc, lg_raw in chunk:
        per_prof = []
        for pi, anat in enumerate(profiles):
            y_cf, q_cf, st = soften_and_decode_counterfactual(
                _WORKER_ENG,
                enc,
                lg_raw,
                anat,
                alpha_cf=alpha_cf,
                beta_guard=beta_guard,
                beta_osc=beta_osc,
                beta_mj=beta_mj,
            )
            per_prof.append((y_cf, q_cf))
            for k, v in st.items():
                agg_stats[pi][k] += v
        out_rows.append((name, per_prof))
    return out_rows, agg_stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Input encoded_v4_real.pt")
    parser.add_argument("--teacher-logits", type=Path, required=True, help="Frozen V4 teacher_logits_v4_real.pt")
    parser.add_argument("--output", type=Path, required=True, help="Output counterfactual teachers .pt")
    parser.add_argument("--alpha-cf", type=float, default=1.2)
    parser.add_argument("--beta-guard", type=float, default=0.65)
    parser.add_argument("--beta-osc", type=float, default=0.65)
    parser.add_argument("--beta-mj", type=float, default=0.55)
    parser.add_argument("--atlas-version", type=str, default="v1", choices=["v1", "v2"])
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="Optional max hands for fast debug")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Loading cache {args.cache} and teacher logits {args.teacher_logits}...", flush=True)
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    teachers = torch.load(args.teacher_logits, map_location="cpu", weights_only=False)

    items = cache["train"]
    if args.limit > 0:
        items = items[: args.limit]

    work: list[tuple[str, dict[str, np.ndarray], np.ndarray]] = []
    for it in items:
        nm = it["meta"]["name"]
        lg = teachers.get(nm)
        if lg is None:
            continue
        enc = it["orig"]
        if len(lg) != len(enc["x"]):
            continue
        # Only pass minimal tensors needed by worker to keep pickle overhead low
        mini_enc = {
            "x": enc["x"][:, :2],  # only column 1 (black) is needed
            "pos": enc["pos"],
            "midis": enc["midis"],
            "t_sec": enc["t_sec"],
            "dur_sec": enc["dur_sec"],
            "slice_ids": enc["slice_ids"],
            "held_u": enc.get("held_u", np.zeros(0, dtype=np.int64)),
            "held_v": enc.get("held_v", np.zeros(0, dtype=np.int64)),
        }
        work.append((nm, mini_enc, lg))

    profiles = DEFAULT_PROFILES
    n_workers = max(1, min(args.workers, os.cpu_count() or 4))
    print(
        f"Generating counterfactual teachers for {len(work):,} hands x {len(profiles)} profiles "
        f"across {n_workers} workers...",
        flush=True,
    )
    chunk_sz = max(1, (len(work) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [
        (work[i : i + chunk_sz], profiles, args.alpha_cf, args.beta_guard, args.beta_osc, args.beta_mj)
        for i in range(0, len(work), chunk_sz)
    ]

    cf_by_name: dict[str, dict[str, Any]] = {}
    tot_stats = [
        {"notes": 0.0, "changed": 0.0, "raw_guard": 0.0, "cf_guard": 0.0, "raw_osc": 0.0, "cf_osc": 0.0, "easy_f4_tot": 0.0, "easy_f4_kept": 0.0}
        for _ in profiles
    ]

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(args.atlas_version,)) as pool:
        for out_rows, st_chunk in pool.map(_process_chunk, chunks):
            for nm, per_prof in out_rows:
                cf_by_name[nm] = {
                    "y": np.stack([y for y, _ in per_prof], axis=0),  # (P, T) int8
                    "q": np.stack([q for _, q in per_prof], axis=0),  # (P, T, 5) float16
                }
            for pi in range(len(profiles)):
                for k, v in st_chunk[pi].items():
                    tot_stats[pi][k] += v

    print(f"\nCounterfactual generation finished in {time.perf_counter() - t0:.1f}s ({len(cf_by_name):,} hands):", flush=True)
    for pi, anat in enumerate(profiles):
        s = tot_stats[pi]
        chg_pct = 100.0 * s["changed"] / max(1.0, s["notes"])
        g_drop = 100.0 * (1.0 - s["cf_guard"] / max(1e-6, s["raw_guard"]))
        o_drop = 100.0 * (1.0 - s["cf_osc"] / max(1e-6, s["raw_osc"]))
        f4_keep = 100.0 * s["easy_f4_kept"] / max(1.0, s["easy_f4_tot"])
        print(
            f"  profile={anat}: changed={chg_pct:5.2f}% | guard_drop={g_drop:5.1f}% "
            f"| osc_drop={o_drop:5.1f}% | easy_f4_retain={f4_keep:5.1f}%",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "ulnar-cf-v1",
            "atlas_version": args.atlas_version,
            "profiles": profiles,
            "hyperparams": {
                "alpha_cf": args.alpha_cf,
                "beta_guard": args.beta_guard,
                "beta_osc": args.beta_osc,
                "beta_mj": args.beta_mj,
            },
            "stats": tot_stats,
            "data": cf_by_name,
        },
        args.output,
    )
    sz_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Saved counterfactual teachers -> {args.output} ({sz_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
