"""Build Anchor-Clamped Soft-EM Posteriors (`clamped_posteriors_v5_real.pt`) for Wave 1 W1.2a / W1.2b.

For every real training hand in `encoded_v4_real.pt`, runs exact 2nd-order CRF forward-backward
on calibrated `teacher_logits_v4_real.pt` clamped to ground-truth human anchors (`y_obs > 0`,
`obs_noise=0.003`), producing strictly phase-locked unary marginals `q (N, 5)` and exact adjacent
pairwise posteriors `qp (N-1, 5, 5)` in float16.
"""

from __future__ import annotations

import collections
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
V2_PY_DIR = Path(__file__).resolve().parent
if str(V2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(V2_PY_DIR))

from crf_np import crf_125_marginals_np  # noqa: E402

OBS_NOISE = 0.003
ENGRAVED_SOURCES = {
    "v1_pdmx", "v1_ranote", "v1_mutopia", "ranote_v2", "mutopia_v2",
    "pdmx_v2", "nifc_humdrum_v2", "open_scores", "pagemarks_public", "pdmx_text",
}


def _clamp_chunk(
    chunk: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> list[tuple[str, dict, dict]]:
    out = []
    for name, src, lg16, y_obs, hu, hv, iu, iv, vu, vv, sl_ids in chunk:
        n = len(y_obs)
        lg = lg16.astype(np.float64, copy=False)
        u_lp, p_lp = crf_125_marginals_np(lg, anchors=y_obs, obs_noise=OBS_NOISE)
        q = np.exp(u_lp.astype(np.float64))
        q /= np.maximum(1e-12, q.sum(axis=-1, keepdims=True))
        qp = np.exp(p_lp.astype(np.float64))
        if len(qp) > 0:
            qp /= np.maximum(1e-12, qp.sum(axis=(-2, -1), keepdims=True))

        dens = float((y_obs > 0).sum()) / max(1, n)
        conf = q.max(axis=-1)

        # Coverage audit stats
        def _edge_cov(eu: np.ndarray, ev: np.ndarray) -> tuple[int, int, int]:
            if len(eu) == 0:
                return 0, 0, 0
            hard = int(((y_obs[eu] > 0) & (y_obs[ev] > 0)).sum())
            soft = int(((conf[eu] * conf[ev] >= 0.75) | ((y_obs[eu] > 0) & (y_obs[ev] > 0))).sum())
            return len(eu), hard, soft

        h_tot, h_hard, h_soft = _edge_cov(hu, hv)
        i_tot, i_hard, i_soft = _edge_cov(iu, iv)
        v_tot, v_hard, v_soft = _edge_cov(vu, vv)

        # Adjacent-slice wrist velocity coverage
        _, sl_starts = np.unique(sl_ids, return_index=True)
        sl_ends = np.append(sl_starts[1:], n)
        M = len(sl_starts)
        sl_hard = np.array([(y_obs[st:en] > 0).any() for st, en in zip(sl_starts, sl_ends)], dtype=bool)
        sl_soft = np.array([sl_hard[k] or float(conf[st:en].mean()) >= 0.80 for k, (st, en) in enumerate(zip(sl_starts, sl_ends))], dtype=bool)
        vel_tot = max(0, M - 1)
        vel_hard = int((sl_hard[1:] & sl_hard[:-1]).sum()) if M > 1 else 0
        vel_soft = int((sl_soft[1:] & sl_soft[:-1]).sum()) if M > 1 else 0

        unlbl_mask = y_obs == 0
        unlbl_tot = int(unlbl_mask.sum())
        unlbl_hi = int((unlbl_mask & (conf >= 0.80)).sum())

        rec = {
            "q": q.astype(np.float16),
            "qp": qp.astype(np.float16),
            "dens": np.float32(dens),
        }
        st = {
            "src": src,
            "h_tot": h_tot, "h_hard": h_hard, "h_soft": h_soft,
            "i_tot": i_tot, "i_hard": i_hard, "i_soft": i_soft,
            "v_tot": v_tot, "v_hard": v_hard, "v_soft": v_soft,
            "vel_tot": vel_tot, "vel_hard": vel_hard, "vel_soft": vel_soft,
            "unlbl_tot": unlbl_tot, "unlbl_hi": unlbl_hi,
        }
        out.append((name, rec, st))
    return out


def main() -> None:
    t0 = time.perf_counter()
    v2 = ROOT / ".scratch" / "fingering" / "v2"
    real_cache = torch.load(v2 / "cache" / "encoded_v4_real.pt", map_location="cpu", weights_only=False)
    teacher = torch.load(v2 / "teacher_logits_v4_real.pt", map_location="cpu", weights_only=False)

    tasks = []
    for it in real_cache["train"]:
        nm = it["meta"]["name"]
        src = it["meta"]["source"]
        orig = it["orig"]
        lg = teacher.get(nm)
        if lg is None or len(lg) != len(orig["y"]):
            continue
        tasks.append((
            nm, src, lg, orig["y"],
            orig["held_u"], orig["held_v"],
            orig["intra_u"], orig["intra_v"],
            orig["voice_u"], orig["voice_v"],
            orig["slice_ids"],
        ))

    n_workers = min(16, max(1, (os.cpu_count() or 4) // 2))
    chunk_sz = max(1, (len(tasks) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [tasks[i : i + chunk_sz] for i in range(0, len(tasks), chunk_sz)]
    print(f"Computing anchor-clamped posteriors for {len(tasks):,} hands across {n_workers} workers...", flush=True)

    clamped: dict[str, dict] = {}
    eng_agg = collections.Counter()
    all_agg = collections.Counter()

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res_list in pool.map(_clamp_chunk, chunks):
            for nm, rec, st in res_list:
                clamped[nm] = rec
                is_eng = st["src"] in ENGRAVED_SOURCES
                for k, v in st.items():
                    if k == "src":
                        continue
                    all_agg[k] += v
                    if is_eng:
                        eng_agg[k] += v

    out_path = v2 / "cache" / "clamped_posteriors_v5_real.pt"
    torch.save(clamped, out_path)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved {len(clamped):,} clamped posteriors -> {out_path} ({sz_mb:.1f} MB) in {time.perf_counter() - t0:.1f}s", flush=True)
    for label, agg in (("Engraved scores", eng_agg), ("All train hands", all_agg)):
        print(
            f"  [{label}] "
            f"held: {agg['h_hard']}/{agg['h_tot']} ({agg['h_hard']/max(1,agg['h_tot']):.1%}) -> {agg['h_soft']/max(1,agg['h_tot']):.1%} | "
            f"intra: {agg['i_hard']/max(1,agg['i_tot']):.1%} -> {agg['i_soft']/max(1,agg['i_tot']):.1%} | "
            f"voice: {agg['v_hard']/max(1,agg['v_tot']):.1%} -> {agg['v_soft']/max(1,agg['v_tot']):.1%} | "
            f"L_vel: {agg['vel_hard']/max(1,agg['vel_tot']):.1%} -> {agg['vel_soft']/max(1,agg['vel_tot']):.1%} | "
            f"unlbl>=0.80: {agg['unlbl_hi']}/{agg['unlbl_tot']} ({agg['unlbl_hi']/max(1,agg['unlbl_tot']):.1%})",
            flush=True,
        )


if __name__ == "__main__":
    main()
