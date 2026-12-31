"""Wave 3 W3.2: L1-L4 Continuous 3D MuJoCo Simulator-in-the-Loop DPO Preference Pair Builder.

Two subcommands (cleanly separating PyTorch GPU sampling from `.venv-physics` MuJoCo scoring):
  1. `sample` (run with `/root/venv-314/bin/python3`):
     Samples ~1,800 hard polyphonic / arpeggio / mixed-black-key / held segments from training
     hands, generates Viterbi + GT-clamped Viterbi + temperature-sampled 2nd-order CRF candidate
     trajectories (exact FFBS), and saves `dpo3d_candidates.pt`.
  2. `score` (run with `.venv-physics/bin/python`, read-only consumer of `services/hand_physics/`):
     Evaluates candidate trajectories across 24 CPU workers in continuous L1-L4 3D MuJoCo physics
     (`HandIKSolver`, `DualHandMotionPlanner`, `evaluate_step_validation`), mines high-margin
     preference pairs `(y_pos, y_neg)` where `acc(y_pos, y_gt) >= acc(y_neg, y_gt)` and
     `E_sim(y_pos) + margin <= E_sim(y_neg)`, and saves `dpo3d_pairs.pt`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V2_PY_DIR = Path(__file__).resolve().parent
if str(V2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(V2_PY_DIR))


def _ffbs_sample_125(logits_125: np.ndarray, rng: np.random.Generator, temp: float = 1.25) -> np.ndarray:
    """Exact Forward-Filtering Backward-Sampling (FFBS) on a 2nd-order 125-state CRF."""
    n = len(logits_125)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if n == 1:
        u = logits_125[0].astype(np.float64).reshape(5, 5, 5).mean(axis=(0, 1)) / temp
        u -= u.max()
        p = np.exp(u)
        p /= p.sum()
        return np.array([int(rng.choice(5, p=p)) + 1], dtype=np.int64)

    s = (logits_125.astype(np.float64) / temp).reshape(n, 5, 5, 5)
    alpha = np.zeros((n, 5, 5), dtype=np.float64)
    m0 = s[0].max(axis=0)
    a0 = m0 + np.log(np.exp(s[0] - m0[None, :, :]).sum(axis=0))
    a0 -= a0.max()
    alpha[0] = a0

    for t in range(1, n):
        cand = alpha[t - 1][:, :, None] + s[t]  # (5, 5, 5)
        mx = cand.max(axis=0)
        at = mx + np.log(np.exp(cand - mx[None, :, :]).sum(axis=0))
        at -= at.max()
        alpha[t] = at

    # Sample final pair (f_{n-2}, f_{n-1})
    flat = alpha[n - 1].reshape(25)
    flat -= flat.max()
    pf = np.exp(flat)
    pf /= pf.sum()
    idx_last = int(rng.choice(25, p=pf))
    path = np.zeros(n, dtype=np.int64)
    path[n - 2] = idx_last // 5
    path[n - 1] = idx_last % 5

    for t in range(n - 1, 1, -1):
        # P(f_{t-2} | f_{t-1}, f_t) prop to exp(alpha[t-1, f_{t-2}, f_{t-1}] + s[t, f_{t-2}, f_{t-1}, f_t])
        lp = alpha[t - 1, :, path[t - 1]] + s[t, :, path[t - 1], path[t]]
        lp -= lp.max()
        p = np.exp(lp)
        p /= p.sum()
        path[t - 2] = int(rng.choice(5, p=p))

    return path + 1


def _is_hard_segment(enc: dict, st: int, en: int) -> float:
    """Return difficulty score (>0 if polyphonic / mixed-black / held / rapid arpeggio)."""
    sl = enc["slice_ids"][st:en]
    _, starts = np.unique(sl, return_index=True)
    ends = np.append(starts[1:], en - st)
    ks = ends - starts
    n_chords = int((ks >= 2).sum())
    black = enc["x"][st:en, 1] > 0.5
    n_blk = int(black.sum())
    n_wht = (en - st) - n_blk
    dt_span = float(enc["t_sec"][en - 1] - enc["t_sec"][st])
    if dt_span <= 0.15 or dt_span > 6.5:
        return 0.0
    # Held overlaps inside segment
    hu, hv = enc.get("held_u"), enc.get("held_v")
    n_held = 0
    if hu is not None and len(hu) > 0:
        n_held = int(((hu >= st) & (hu < en) & (hv >= st) & (hv < en)).sum())
    # Black-white switches
    bw_sw = int((black[1:] != black[:-1]).sum())
    # Wide spans
    dp = np.abs(np.diff(enc["pos"][st:en])) * 0.5
    n_wide = int((dp >= 2.5).sum())
    if n_chords < 2 and n_held < 2 and (bw_sw < 4 or n_wide < 2):
        return 0.0
    return 2.0 * n_chords + 2.5 * n_held + 0.5 * bw_sw + 1.0 * n_wide + (1.0 if (n_blk >= 3 and n_wht >= 3) else 0.0)


def cmd_sample(args: argparse.Namespace) -> None:
    import torch
    from crf_np import crf_125_viterbi_np, lift_25_to_125_np
    from features import F_DIM
    from predict_eval_v4 import load_v4_or_legacy
    from train_v4 import HEALTHY_GPUS, _attach_score_semantics, _sem_cols_for_mode, predict_v4_sequence

    if args.gpu >= 0:
        assert args.gpu in HEALTHY_GPUS, f"GPU {args.gpu} is faulty and strictly forbidden"
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    rng_py = random.Random(args.seed)
    rng_np = np.random.default_rng(args.seed)

    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    train_items = cache["train"]
    if args.score_semantics_pt and args.score_semantics_pt.exists() and args.sem_mode != "none":
        sem_dict = torch.load(args.score_semantics_pt, map_location="cpu", weights_only=False)
        _attach_score_semantics(train_items, sem_dict, args.sem_mode)

    m, ckpt, is_v4 = load_v4_or_legacy(args.checkpoint, device)
    assert is_v4
    cfg = ckpt["config"]
    temp = float(ckpt.get("temperature", 1.25))
    sid = int(cfg.get("eval_style_id", 0))
    dis_role = bool(cfg.get("disentangle_hand_role", True))
    m_in = int(cfg.get("in_dim", F_DIM))

    # Rank hard candidate segments across high-quality human hands
    cand_segs: list[tuple[float, dict, int, int]] = []
    seg_len = int(args.seg_len)
    for it in train_items:
        src = it["meta"].get("source", "")
        if src in ("pianovam_auto",):
            continue
        enc = it["orig"]
        n = len(enc["x"])
        if n < seg_len:
            continue
        # Snap segment boundaries to slice starts so chords are never cut in half!
        _, sl_starts = np.unique(enc["slice_ids"], return_index=True)
        for idx_s in range(0, len(sl_starts), 10):
            st = int(sl_starts[idx_s])
            en_cand = st + seg_len
            if en_cand > n:
                break
            # Extend to end of last slice
            j_en = int(np.searchsorted(sl_starts, en_cand, side="left"))
            en = int(sl_starts[j_en]) if j_en < len(sl_starts) else n
            if en - st < seg_len - 2 or en - st > seg_len + 6:
                continue
            sc = _is_hard_segment(enc, st, en)
            if sc > 0:
                cand_segs.append((sc, it, st, en))

    cand_segs.sort(key=lambda x: -x[0])
    # Take top 3x pool and sample target_segments uniformly for broad repertoire diversity
    pool = cand_segs[: max(args.target_segments * 3, args.target_segments)]
    rng_py.shuffle(pool)
    selected = pool[: args.target_segments]
    print(f"Selected {len(selected)} hard polyphonic/held segments from {len(cand_segs):,} candidates", flush=True)

    # Group by hand name so we run Stage-1 inference once per hand
    by_hand: dict[str, list[tuple[dict, int, int]]] = {}
    for _, it, st, en in selected:
        by_hand.setdefault(it["meta"]["name"], []).append((it, st, en))

    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for h_idx, (nm, segs) in enumerate(by_hand.items()):
        it = segs[0][0]
        enc = it["orig"]
        enc_m = enc if enc["x"].shape[-1] == m_in else {**enc, "x": enc["x"][:, :m_in]}
        out = predict_v4_sequence(m, enc_m, device, style_id=sid, disentangle_hand_role=dis_role)
        lg_full = out["crf_logits"].astype(np.float32) / temp
        if lg_full.shape[-1] == 25:
            lg_full = lift_25_to_125_np(lg_full)
        hand_str = "LH" if int(enc["hand_sign"]) < 0 else "RH"

        for _, st, en in segs:
            lg = lg_full[st:en]
            y_gt = enc["y"][st:en].astype(np.int64)
            cands: list[np.ndarray] = []
            seen: set[bytes] = set()

            def _add(y_c: np.ndarray) -> None:
                # Enforce chord uniqueness on k<=5 chords? Keep raw model samples so simulator detects violations too!
                b = y_c.astype(np.int8).tobytes()
                if b not in seen:
                    seen.add(b)
                    cands.append(y_c.astype(np.int8))

            _add(crf_125_viterbi_np(lg))
            if (y_gt > 0).any():
                _add(crf_125_viterbi_np(lg, anchors=y_gt))
            for tau in (1.05, 1.25, 1.45, 1.70, 1.95):
                _add(_ffbs_sample_125(lg, rng_np, temp=tau))

            if len(cands) < 2:
                continue
            records.append(
                {
                    "name": nm,
                    "hand": hand_str,
                    "st": int(st),
                    "en": int(en),
                    "midis": enc["midis"][st:en].astype(np.int16),
                    "t_sec": enc["t_sec"][st:en].astype(np.float32),
                    "dur_sec": enc["dur_sec"][st:en].astype(np.float32),
                    "slice_ids": (enc["slice_ids"][st:en] - enc["slice_ids"][st]).astype(np.int16),
                    "y_gt": y_gt.astype(np.int8),
                    "cands": np.stack(cands, axis=0),  # (C, L) int8
                }
            )
        if (h_idx + 1) % 200 == 0:
            print(f"  sampled {h_idx+1}/{len(by_hand)} hands -> {len(records)} segments ({time.perf_counter()-t0:.1f}s)", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Save with numpy npz / pickle-compatible dict via torch.save or pickle (use pickle so .venv-physics needs NO torch!)
    import pickle
    with args.output.open("wb") as f:
        pickle.dump({"version": "dpo3d_cands_v1", "records": records}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {len(records)} DPO-3D candidate segments -> {args.output} ({time.perf_counter()-t0:.1f}s)", flush=True)


# ---- Subcommand 2: Continuous L1-L4 3D MuJoCo Scoring (runs under .venv-physics/bin/python) ----

_SIM_MODEL = None
_SIM_DATA = None
_SIM_RIG = None
_SIM_IK = None


def _init_sim_worker() -> None:
    global _SIM_MODEL, _SIM_DATA, _SIM_RIG, _SIM_IK
    pkg_root = ROOT / "services" / "hand_physics"
    if str(pkg_root) not in sys.path:
        sys.path.insert(0, str(pkg_root))
    import mujoco
    from app.controller import HandIKSolver, PianoRigIndex
    from app.simulator import DEFAULT_MJCF_PATH

    _SIM_MODEL = mujoco.MjModel.from_xml_path(str(DEFAULT_MJCF_PATH))
    _SIM_DATA = mujoco.MjData(_SIM_MODEL)
    _SIM_RIG = PianoRigIndex.from_model(_SIM_MODEL)
    _SIM_IK = HandIKSolver(_SIM_MODEL, _SIM_RIG)


def _score_one_trajectory(
    hand: str,
    midis: np.ndarray,
    t_sec: np.ndarray,
    dur_sec: np.ndarray,
    fingers: np.ndarray,
) -> dict[str, float]:
    import mujoco
    from app.planner import DualHandMotionPlanner
    from app.protocol import HAND_SIM_MAX_OVERLAP_MM, KeyContactInput
    from app.validator import MIN_CONTACT_FORCE_N, RELEASE_TRANSIENT_SEC, evaluate_step_validation, inspect_contacts

    t0 = float(t_sec[0])
    contacts: list[KeyContactInput] = []
    for i in range(len(midis)):
        s_t = max(0.0, float(t_sec[i]) - t0)
        e_t = s_t + max(0.06, min(1.5, float(dur_sec[i])))
        m = int(midis[i])
        f = int(fingers[i])
        if 21 <= m <= 108 and 1 <= f <= 5:
            contacts.append(KeyContactInput(hand=hand, finger=f, midi=m, startSec=s_t, endSec=e_t))
    if not contacts:
        return {"energy": 1e6, "overlap": 0, "extra": 0, "missing": 0, "timing": 0, "hidden": 0, "steps": 0}

    end_sec = min(6.5, max(c.startSec for c in contacts) + 0.08)
    planner = DualHandMotionPlanner(_SIM_RIG, _SIM_IK, contacts, cold_start_sec=-0.200)
    dt = float(_SIM_MODEL.opt.timestep)
    t_sim = -0.200
    mujoco.mj_resetData(_SIM_MODEL, _SIM_DATA)
    for h in ("LH", "RH"):
        _SIM_DATA.qpos[_SIM_RIG.hands[h].qpos_idx] = planner.initial_qpos(h, t_sim)
    mujoco.mj_forward(_SIM_MODEL, _SIM_DATA)

    pad_contact_sec: dict[tuple[str, int, int], float] = {}
    for _ in range(round(0.200 / dt)):
        diag = inspect_contacts(_SIM_MODEL, _SIM_DATA, _SIM_RIG)
        for key, fn in diag.pad_key_forces.items():
            if fn > MIN_CONTACT_FORCE_N:
                pad_contact_sec[key] = t_sim
        planner.apply_controls(_SIM_DATA, t_sim)
        mujoco.mj_step(_SIM_MODEL, _SIM_DATA)
        t_sim += dt

    contacts_sorted = sorted(contacts, key=lambda c: c.startSec)
    cur = 0
    win_c: list[KeyContactInput] = []
    overlap = extra = missing = timing = hidden = steps = 0
    step_idx = 0
    while True:
        sec = step_idx * dt
        if sec > end_sec + 1e-9:
            break
        while cur < len(contacts_sorted) and contacts_sorted[cur].startSec <= sec + 1e-9:
            win_c.append(contacts_sorted[cur])
            cur += 1
        win_c = [c for c in win_c if c.endSec + RELEASE_TRANSIENT_SEC + 0.05 >= sec]

        # Validate every 2nd physics step (4ms cadence) for 2x speedup while stepping physics at native 2ms dt
        if step_idx % 2 == 0:
            step = evaluate_step_validation(_SIM_MODEL, _SIM_DATA, _SIM_RIG, win_c, sec, last_pad_contact_sec=pad_contact_sec)
            for key, fn in step.diag.pad_key_forces.items():
                if fn > MIN_CONTACT_FORCE_N:
                    pad_contact_sec[key] = sec
            hs = step.hands[hand]
            reasons = set(hs.reasons)
            if hs.max_overlap_mm > HAND_SIM_MAX_OVERLAP_MM:
                overlap += 1
            if step.extra_midis:
                extra += 1
            if "missing-contact" in reasons or "light-touch-only" in reasons:
                missing += 1
            if hs.timing_deviation:
                timing += 1
            if hs.hidden:
                hidden += 1
            steps += 1

        planner.apply_controls(_SIM_DATA, sec)
        mujoco.mj_step(_SIM_MODEL, _SIM_DATA)
        step_idx += 1

    denom = max(1, steps)
    # Normalized per-100-steps continuous 3D MuJoCo defect energy
    energy = (100.0 / denom) * (12.0 * overlap + 2.5 * extra + 1.5 * missing + 1.0 * timing + 0.5 * hidden)
    return {
        "energy": float(energy),
        "overlap": int(overlap),
        "extra": int(extra),
        "missing": int(missing),
        "timing": int(timing),
        "hidden": int(hidden),
        "steps": int(steps),
    }


def _score_segment_batch(args: tuple[list[dict[str, Any]], float]) -> list[dict[str, Any]]:
    recs, min_margin = args
    pairs: list[dict[str, Any]] = []
    for rec in recs:
        hand = rec["hand"]
        midis = rec["midis"]
        t_sec = rec["t_sec"]
        dur_sec = rec["dur_sec"]
        y_gt = rec["y_gt"]
        known = y_gt > 0
        cands = rec["cands"]  # (C, L)
        scored = []
        for ci in range(len(cands)):
            y_c = cands[ci]
            try:
                st = _score_one_trajectory(hand, midis, t_sec, dur_sec, y_c)
            except Exception:
                continue
            acc = float((y_c[known] == y_gt[known]).mean()) if known.any() else 1.0
            scored.append((ci, y_c, st["energy"], acc, st))
        if len(scored) < 2:
            continue
        # Pair every (pos, neg) with acc(pos) >= acc(neg) and energy(neg) - energy(pos) >= min_margin
        # Keep up to top-3 highest-margin non-redundant pairs per segment
        seg_pairs = []
        for i in range(len(scored)):
            for j in range(len(scored)):
                if i == j:
                    continue
                _, yp, ep, ap, stp = scored[i]
                _, yn, en, an, stn = scored[j]
                if ap + 1e-6 >= an and (en - ep) >= min_margin:
                    seg_pairs.append((en - ep, yp, yn, ep, en, ap, an, stp, stn))
        seg_pairs.sort(key=lambda x: -x[0])
        for margin, yp, yn, ep, en, ap, an, stp, stn in seg_pairs[:3]:
            pairs.append(
                {
                    "name": rec["name"],
                    "st": rec["st"],
                    "en": rec["en"],
                    "y_pos": yp.astype(np.int8),
                    "y_neg": yn.astype(np.int8),
                    "e_pos": float(ep),
                    "e_neg": float(en),
                    "margin": float(margin),
                    "acc_pos": float(ap),
                    "acc_neg": float(an),
                    "ov_pos": int(stp["overlap"]),
                    "ov_neg": int(stn["overlap"]),
                }
            )
    return pairs


def cmd_score(args: argparse.Namespace) -> None:
    import pickle

    t0 = time.perf_counter()
    with args.candidates.open("rb") as f:
        pack = pickle.load(f)
    recs = pack["records"]
    if args.limit > 0:
        recs = recs[: args.limit]
    n_workers = max(1, min(args.workers, os.cpu_count() or 4))
    chunk_sz = max(1, (len(recs) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [(recs[i : i + chunk_sz], float(args.min_margin)) for i in range(0, len(recs), chunk_sz)]
    print(f"Scoring {len(recs)} segments across {n_workers} continuous L1-L4 MuJoCo workers...", flush=True)

    all_pairs: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_sim_worker) as pool:
        for ch_idx, ch_pairs in enumerate(pool.map(_score_segment_batch, chunks)):
            all_pairs.extend(ch_pairs)
            if (ch_idx + 1) % max(1, len(chunks) // 10) == 0:
                print(
                    f"  [dpo3d-score] chunk {ch_idx+1}/{len(chunks)} -> {len(all_pairs):,} pairs ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as f:
        pickle.dump({"version": "dpo3d_pairs_v1", "pairs": all_pairs}, f, protocol=pickle.HIGHEST_PROTOCOL)
    avg_m = float(np.mean([p["margin"] for p in all_pairs])) if all_pairs else 0.0
    ov_fix = sum(1 for p in all_pairs if p["ov_neg"] > p["ov_pos"])
    print(
        f"Saved {len(all_pairs):,} L1-L4 3D MuJoCo preference pairs -> {args.output} "
        f"(avg_margin={avg_m:.2f}, overlap_fixing={ov_fix}, wall={time.perf_counter()-t0:.1f}s)",
        flush=True,
    )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="cmd", required=True)

    p_s = sub.add_parser("sample")
    p_s.add_argument("--cache", type=Path, required=True)
    p_s.add_argument("--checkpoint", type=Path, required=True)
    p_s.add_argument("--score-semantics-pt", type=Path, default=None)
    p_s.add_argument("--sem-mode", type=str, default="none")
    p_s.add_argument("--target-segments", type=int, default=1600)
    p_s.add_argument("--seg-len", type=int, default=24)
    p_s.add_argument("--seed", type=int, default=5301)
    p_s.add_argument("--gpu", type=int, default=0)
    p_s.add_argument("--output", type=Path, required=True)

    p_sc = sub.add_parser("score")
    p_sc.add_argument("--candidates", type=Path, required=True)
    p_sc.add_argument("--min-margin", type=float, default=3.0)
    p_sc.add_argument("--workers", type=int, default=24)
    p_sc.add_argument("--limit", type=int, default=0)
    p_sc.add_argument("--output", type=Path, required=True)

    args = cli.parse_args()
    if args.cmd == "sample":
        cmd_sample(args)
    else:
        cmd_score(args)


if __name__ == "__main__":
    main()
