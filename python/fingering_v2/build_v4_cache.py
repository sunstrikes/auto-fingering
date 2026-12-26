"""Build compact V4 multi-domain polyphonic graph cache with held-overlap edges, style IDs, and physics hygiene.

Reads `train_v2_clean.json` (491.9K labels across 15 sources) + `train_gated_v31_train.json` (119.7K labels across 4 sources)
plus `dev_v2.json` and `dev_gated_v31_holdout.json`, and saves `.scratch/fingering/v2/cache/encoded_v4_real.pt` (~1.1 GB,
loads in ~2s) so 8-GPU experiments start immediately without loading the 18 GB pseudo-label cache.
"""

from __future__ import annotations

import collections
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
V2_PY_DIR = ROOT / "python" / "fingering_v2"
if str(V2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(V2_PY_DIR))

from augment import reverse_onset_groups  # noqa: E402
from features import encode_sequence  # noqa: E402

# Source -> semantic Style ID (0 = generic/unconditioned for classifier-free style dropout)
SOURCE_TO_STYLE: dict[str, int] = {
    "generic": 0,
    "v1_ranote": 1,
    "ranote_v2": 1,
    "ranote": 1,
    "lumikey_scale_v2": 1,
    "v1_pdmx": 2,
    "pdmx_v2": 2,
    "pdmx": 2,
    "v1_mutopia": 2,
    "mutopia_v2": 2,
    "mutopia": 2,
    "open_scores": 2,
    "pagemarks_public": 2,
    "pdmx_text": 2,
    "nifc_humdrum_v2": 3,
    "thumbset_v1": 4,
    "skypiano_human": 5,
    "skypiano_repertoire": 5,
    "skypiano_technique": 6,
    "pig_v2": 7,
    "pig": 7,
    "pianovam_auto": 8,
    "pianovam_gt": 8,
    "lumikey_base_v2": 9,
    "pdmx_pseudo": 10,
}
NUM_STYLES = 11

# Noisy / automated sources eligible for strict physical-violation label masking
NOISY_PHYSICS_SOURCES = {
    "pianovam_auto",
    "lumikey_base_v2",
    "thumbset_v1",
    "skypiano_technique",
    "skypiano_repertoire",
    "pdmx_text",
}

# Max physically reachable white-key span (generous L-hand ceiling + margin so valid wide stretches survive)
_L_SPAN_CEIL = np.array(
    [
        [0.0, 6.8, 7.2, 7.5, 8.2],
        [6.8, 0.0, 3.8, 5.8, 6.8],
        [7.2, 3.8, 0.0, 3.3, 5.5],
        [7.5, 5.8, 3.3, 0.0, 3.5],
        [8.2, 6.8, 5.5, 3.5, 0.0],
    ],
    dtype=np.float32,
)


def extract_held_edges(
    t_sec: np.ndarray,
    dur_sec: np.ndarray,
    slice_ids: np.ndarray,
    max_held_per_note: int = 4,
    min_overlap_sec: float = 0.015,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract directed active held-overlap polyphony edges `(held_u -> new_v)`."""
    n = len(t_sec)
    if n <= 1:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    end_sec = t_sec + dur_sec
    _, starts = np.unique(slice_ids, return_index=True)
    ends = np.append(starts[1:], n)

    hu: list[int] = []
    hv: list[int] = []
    active: list[tuple[float, int]] = []  # (end_sec, note_idx)
    for st, en in zip(starts, ends):
        tk = float(t_sec[st])
        active = [(et, idx) for et, idx in active if et > tk + min_overlap_sec]
        if active:
            # Keep the most recent / longest active held notes (at most 4 fingers can be held while striking!)
            cur = active[-max_held_per_note:]
            for v in range(int(st), int(en)):
                for _, u in cur:
                    hu.append(u)
                    hv.append(v)
        for idx in range(int(st), int(en)):
            active.append((float(end_sec[idx]), idx))
    return np.asarray(hu, dtype=np.int64), np.asarray(hv, dtype=np.int64)


def physics_clean_labels(
    enc: dict[str, np.ndarray],
    source: str,
) -> tuple[np.ndarray, dict[str, int]]:
    """Mask physically impossible labels (`y -> 0`, preserving note context) in noisy corpora."""
    y = enc["y"].copy()
    stats = {"chord_mono": 0, "held_steal": 0, "impossible_span": 0, "fast_rep": 0}
    if source not in NOISY_PHYSICS_SOURCES:
        return y, stats

    n = len(y)
    if n == 0:
        return y, stats

    pos_wk = enc["pos"] * 0.5
    midis = enc["midis"]
    t_sec = enc["t_sec"]
    slice_ids = enc["slice_ids"]
    starts = enc["slice_starts"]
    ends = enc["slice_ends"]

    # 1. Same-slice chord monotonicity & impossible simultaneous span
    for st, en in zip(starts, ends):
        if en - st < 2:
            continue
        sl_y = y[st:en]
        labeled = [i for i in range(int(st), int(en)) if sl_y[i - st] > 0]
        bad = set()
        for a_i in range(len(labeled)):
            for b_i in range(a_i + 1, len(labeled)):
                u, v = labeled[a_i], labeled[b_i]
                fu, fv = int(y[u]), int(y[v])
                if fu >= fv:
                    bad.add(u)
                    bad.add(v)
                    stats["chord_mono"] += 1
                else:
                    dist_wk = abs(float(pos_wk[v] - pos_wk[u]))
                    if dist_wk > float(_L_SPAN_CEIL[fu - 1, fv - 1]) + 0.5:
                        bad.add(u)
                        bad.add(v)
                        stats["impossible_span"] += 1
        for idx in bad:
            y[idx] = 0

    # 2. Held-overlap finger steals (reusing an actively held finger on a different pitch!)
    held_u = enc["held_u"]
    held_v = enc["held_v"]
    for u, v in zip(held_u, held_v):
        fu, fv = int(y[u]), int(y[v])
        if fu > 0 and fv > 0:
            if fu == fv and midis[u] != midis[v]:
                y[v] = 0
                stats["held_steal"] += 1
            elif fu != fv:
                dist_wk = abs(float(pos_wk[v] - pos_wk[u]))
                if dist_wk > float(_L_SPAN_CEIL[fu - 1, fv - 1]) + 0.8:
                    y[v] = 0
                    stats["impossible_span"] += 1

    # 3. Automated tracker same-finger fast repeat bias
    if source in ("pianovam_auto", "lumikey_base_v2", "skypiano_technique"):
        for t in range(1, n):
            if (
                slice_ids[t] != slice_ids[t - 1]
                and midis[t] == midis[t - 1]
                and (t_sec[t] - t_sec[t - 1]) < 0.45
                and y[t] > 0
                and y[t] == y[t - 1]
            ):
                y[t] = 0
                stats["fast_rep"] += 1

    return y, stats


def _encode_one(task: tuple[dict, bool, bool]) -> tuple[dict, dict[str, int]]:
    row, include_rev, apply_clean = task
    src = row.get("source", "unknown")
    enc_orig = encode_sequence(row)
    hu, hv = extract_held_edges(enc_orig["t_sec"], enc_orig["dur_sec"], enc_orig["slice_ids"])
    enc_orig["held_u"] = hu
    enc_orig["held_v"] = hv
    stats = {"chord_mono": 0, "held_steal": 0, "impossible_span": 0, "fast_rep": 0}
    if apply_clean:
        y_clean, stats = physics_clean_labels(enc_orig, src)
        enc_orig["y_raw"] = enc_orig["y"]
        enc_orig["y"] = y_clean
    # Store float16 features to halve RAM/disk footprint (exact casting back to fp32/bf16 on load/collate)
    enc_orig["x"] = enc_orig["x"].astype(np.float16)

    name = row["name"]
    hand = row["hand"]
    other_hand = "LH" if hand == "RH" else "RH"
    partner_name = (name[:-3] + "-" + other_hand) if name.endswith("-" + hand) else ""

    entry: dict = {
        "meta": {
            "name": name,
            "partner_name": partner_name,
            "hand": hand,
            "source": src,
            "style_id": SOURCE_TO_STYLE.get(src, 0),
            "tier": int(row.get("tier", 1)),
            "domain": row.get("domain", "score"),
            "sec": float(row["sec"]),
        },
        "orig": enc_orig,
    }
    if include_rev:
        enc_rev = encode_sequence(reverse_onset_groups(row))
        rhu, rhv = extract_held_edges(enc_rev["t_sec"], enc_rev["dur_sec"], enc_rev["slice_ids"])
        enc_rev["held_u"] = rhu
        enc_rev["held_v"] = rhv
        if apply_clean:
            y_rev_clean, _ = physics_clean_labels(enc_rev, src)
            enc_rev["y"] = y_rev_clean
        enc_rev["x"] = enc_rev["x"].astype(np.float16)
        entry["rev"] = enc_rev
    return entry, stats


def main() -> None:
    t0 = time.perf_counter()
    v2 = ROOT / ".scratch" / "fingering" / "v2"
    train_rows = json.loads((v2 / "train_v2_clean.json").read_bytes())
    gated_train = json.loads((v2 / "train_gated_v31_train.json").read_bytes())
    all_train = train_rows + gated_train
    dev_rows = json.loads((v2 / "dev_v2.json").read_bytes())
    gated_dev = json.loads((v2 / "dev_gated_v31_holdout.json").read_bytes())

    print(
        f"Encoding V4 cache: train={len(all_train)} hands, dev={len(dev_rows)}, gated_dev={len(gated_dev)}...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=16) as pool:
        train_res = list(pool.map(_encode_one, [(r, True, True) for r in all_train], chunksize=32))
        dev_res = list(pool.map(_encode_one, [(r, False, False) for r in dev_rows], chunksize=8))
        gdev_res = list(pool.map(_encode_one, [(r, False, False) for r in gated_dev], chunksize=16))

    train_cached = [e for e, _ in train_res]
    dev_cached = [e for e, _ in dev_res]
    gdev_cached = [e for e, _ in gdev_res]

    # Summarize physics cleaning impact per source
    clean_by_src: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    lbl_before = collections.Counter()
    lbl_after = collections.Counter()
    held_edges_tot = 0
    for e, st in train_res:
        s = e["meta"]["source"]
        lbl_before[s] += int((e["orig"]["y_raw"] > 0).sum())
        lbl_after[s] += int((e["orig"]["y"] > 0).sum())
        held_edges_tot += len(e["orig"]["held_u"])
        for k, v in st.items():
            clean_by_src[s][k] += v

    print(f"Total held-overlap edges extracted in train: {held_edges_tot:,}", flush=True)
    print("Physics hygiene masking summary (noisy sources):", flush=True)
    for s in sorted(NOISY_PHYSICS_SOURCES):
        if lbl_before[s] > 0:
            dropped = lbl_before[s] - lbl_after[s]
            print(
                f"  {s:22s}: {lbl_before[s]:7,d} -> {lbl_after[s]:7,d} (-{dropped:5,d}, {dropped/lbl_before[s]:4.1%}) {dict(clean_by_src[s])}",
                flush=True,
            )

    # Remove y_raw before saving to save space
    for e in train_cached:
        e["orig"].pop("y_raw", None)

    out_path = v2 / "cache" / "encoded_v4_real.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "v4.0",
            "include_reverse": True,
            "train": train_cached,
            "dev": dev_cached,
            "gated_dev": gdev_cached,
        },
        out_path,
    )
    elapsed = time.perf_counter() - t0
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved V4 multi-domain graph cache -> {out_path} ({sz_mb:.1f} MB) in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
