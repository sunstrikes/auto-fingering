"""Multi-GPU batched V4 Strong-Teacher pseudo-labeler & soft-logit generator for Born-Again self-distillation.

Generates:
  1. Physics-cleaned 3D-consistent V4 pseudo-label cache (`encoded_v4_pseudo.pt`, matching `encoded_v4_real.pt` schema)
     strictly filtered for:
       - Zero overlap with all eval splits (by name + pitch-contour fingerprint)
       - High-confidence Viterbi/marginal agreement (`P >= conf_thresh`)
       - Strictly monotonic chords + zero held-overlap finger steals + masked fast-repeat glitches
  2. Calibrated 125-dim V4 soft teacher logits (`teacher_logits_v4_pseudo.pt` and optionally `teacher_logits_v4_real.pt`)
     computed at source-agnostic `style_id = 0` with `motif_pool` enabled so phrase-level motif consistency
     is distilled directly into lightweight students.

Uses length-sorted batched `forward_v4` across healthy GPUs (strictly refusing faulty GPU 5).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
V2_PY_DIR = Path(__file__).resolve().parent
if str(V2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(V2_PY_DIR))

from augment import reverse_onset_groups  # noqa: E402
from build_v4_cache import SOURCE_TO_STYLE, extract_held_edges, physics_clean_labels  # noqa: E402
from crf_np import apply_motif_pooling_np, crf_125_marginals_np, crf_125_viterbi_np, lift_25_to_125_np  # noqa: E402
from features import F_DIM, encode_sequence  # noqa: E402
from predict_eval_v4 import load_v4_or_legacy  # noqa: E402
from train_v4 import _slice_v4  # noqa: E402


def _pitch_sig(row: dict) -> str:
    ns = row["notes"][:40]
    return hashlib.md5((row["hand"] + ":" + ",".join(str(int(n[2])) for n in ns)).encode()).hexdigest()


def _collate_infer_batch(encs: list[dict], device: torch.device, style_id: int, dis_role: bool) -> dict:
    B = len(encs)
    lens = [len(e["x"]) for e in encs]
    T = max(lens)
    all_valid = all(l == T for l in lens)

    x = torch.zeros((B, T, F_DIM), dtype=torch.float32)
    pos = torch.zeros((B, T), dtype=torch.float32)
    midis = torch.zeros((B, T), dtype=torch.long)
    t_sec = torch.zeros((B, T), dtype=torch.float32)
    dur_sec = torch.zeros((B, T), dtype=torch.float32)
    slice_ids = torch.zeros((B, T), dtype=torch.long)
    valid = torch.zeros((B, T), dtype=torch.bool)
    rids = torch.zeros(B, dtype=torch.long)
    vb_l, vu_l, vv_l = [], [], []
    hb_l, hu_l, hv_l = [], [], []

    for b, enc in enumerate(encs):
        n = len(enc["x"])
        x[b, :n] = torch.from_numpy(np.asarray(enc["x"], dtype=np.float32))
        pos[b, :n] = torch.from_numpy(enc["pos"])
        midis[b, :n] = torch.from_numpy(enc["midis"])
        t_sec[b, :n] = torch.from_numpy(enc["t_sec"])
        dur_sec[b, :n] = torch.from_numpy(enc["dur_sec"])
        slice_ids[b, :n] = torch.from_numpy(enc["slice_ids"])
        valid[b, :n] = True
        if dis_role:
            hs = 1 if int(enc.get("hand_sign", 1)) >= 0 else -1
            rids[b] = 1 if hs < 0 else 0
        vu, vv = enc["voice_u"], enc["voice_v"]
        if len(vu) > 0:
            vb_l.append(torch.full((len(vu),), b, dtype=torch.long))
            vu_l.append(torch.from_numpy(vu.astype(np.int64, copy=False)))
            vv_l.append(torch.from_numpy(vv.astype(np.int64, copy=False)))
        hu, hv = enc["held_u"], enc["held_v"]
        if len(hu) > 0:
            hb_l.append(torch.full((len(hu),), b, dtype=torch.long))
            hu_l.append(torch.from_numpy(hu.astype(np.int64, copy=False)))
            hv_l.append(torch.from_numpy(hv.astype(np.int64, copy=False)))

    def _cat(lst: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat(lst, dim=0) if lst else torch.zeros(0, dtype=torch.long)

    return {
        "x": x.to(device, non_blocking=True),
        "pos": pos.to(device, non_blocking=True),
        "midis": midis.to(device, non_blocking=True),
        "t_sec": t_sec.to(device, non_blocking=True),
        "dur_sec": dur_sec.to(device, non_blocking=True),
        "slice_ids": slice_ids.to(device, non_blocking=True),
        "valid": valid.to(device, non_blocking=True),
        "style_ids": torch.full((B,), int(style_id), dtype=torch.long, device=device),
        "hand_role_ids": rids.to(device, non_blocking=True),
        "lengths": torch.tensor(lens, dtype=torch.long),
        "all_valid": all_valid,
        "voice_edges": (_cat(vb_l).to(device), _cat(vu_l).to(device), _cat(vv_l).to(device)),
        "held_edges": (_cat(hb_l).to(device), _cat(hu_l).to(device), _cat(hv_l).to(device)),
        "lens": lens,
    }


@torch.no_grad()
def _predict_batch_ensemble(
    models: list[tuple[torch.nn.Module, dict, float, float]],
    encs: list[dict],
    device: torch.device,
    style_id: int = 0,
    max_chunk: int = 1024,
    overlap: int = 160,
) -> list[np.ndarray]:
    """Run batched ensemble inference over a list of encoded hands (handling >max_chunk smoothly)."""
    w_sum = sum(w for _, _, w, _ in models)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    out: list[np.ndarray | None] = [None] * len(encs)

    # Separate short (<=max_chunk) for fast batching vs long (>max_chunk) chunked
    short_idxs = [i for i, e in enumerate(encs) if len(e["x"]) <= max_chunk]
    long_idxs = [i for i, e in enumerate(encs) if len(e["x"]) > max_chunk]

    if short_idxs:
        sub_encs = [encs[i] for i in short_idxs]
        lg_acc = [np.zeros((len(e["x"]), 125), dtype=np.float32) for e in sub_encs]
        # All models share identical input tensors except optional dis_role
        dis_roles = [bool(ck["config"].get("disentangle_hand_role", True)) for _, ck, _, _ in models]
        batch_t = _collate_infer_batch(sub_encs, device, style_id, dis_role=True)
        zero_rid = torch.zeros_like(batch_t["hand_role_ids"])
        for (m, _, w, temp), dr in zip(models, dis_roles):
            wn = float(w / w_sum)
            rid = batch_t["hand_role_ids"] if dr else zero_rid
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                res = m.forward_v4(
                    batch_t["x"],
                    batch_t["pos"],
                    batch_t["midis"],
                    batch_t["t_sec"],
                    batch_t["dur_sec"],
                    batch_t["slice_ids"],
                    batch_t["valid"],
                    voice_edges=batch_t["voice_edges"],
                    held_edges=batch_t["held_edges"],
                    style_ids=batch_t["style_ids"],
                    hand_role_ids=rid,
                    lengths=batch_t["lengths"],
                    all_valid=batch_t["all_valid"],
                )
            lg_b = res["crf_logits"].float().cpu().numpy()
            for bi, ln in enumerate(batch_t["lens"]):
                s = lg_b[bi, :ln] / temp
                if s.shape[-1] == 25:
                    s = lift_25_to_125_np(s)
                lg_acc[bi] += wn * s
        for idx_orig, lg_np in zip(short_idxs, lg_acc):
            lg_np -= lg_np.mean(axis=-1, keepdims=True)
            out[idx_orig] = lg_np

    for idx_orig in long_idxs:
        enc = encs[idx_orig]
        n = len(enc["x"])
        stride = max_chunk - 2 * overlap
        chunks = []
        spans = []
        st = 0
        while st < n:
            en = min(n, st + max_chunk)
            chunks.append(_slice_v4(enc, st, en))
            spans.append((st, en))
            if en == n:
                break
            st += stride
        chunk_lgs = _predict_batch_ensemble(models, chunks, device, style_id=style_id, max_chunk=max_chunk + 1)
        lg_sum = np.zeros((n, 125), dtype=np.float32)
        w_tot = np.zeros((n, 1), dtype=np.float32)
        for (st, en), lgc in zip(spans, chunk_lgs):
            ln = en - st
            w = np.ones((ln, 1), dtype=np.float32)
            if st > 0 and overlap > 0:
                w[: min(overlap, ln)] *= np.linspace(0.05, 1.0, min(overlap, ln), dtype=np.float32)[:, None]
            if en < n and overlap > 0:
                w[-min(overlap, ln) :] *= np.linspace(1.0, 0.05, min(overlap, ln), dtype=np.float32)[:, None]
            lg_sum[st:en] += lgc * w
            w_tot[st:en] += w
        lg_fin = lg_sum / np.maximum(1e-6, w_tot)
        lg_fin -= lg_fin.mean(axis=-1, keepdims=True)
        out[idx_orig] = lg_fin

    return [a for a in out if a is not None]


def _filter_v4_pseudo_labels(
    enc: dict,
    vit_ord: np.ndarray,
    q_ord: np.ndarray,
    conf_thresh: float,
) -> np.ndarray:
    """Create physics-clean V4 pseudo-labels in `enc` (order-aligned) space."""
    n = len(vit_ord)
    y = np.zeros(n, dtype=np.int64)
    p_top = q_ord[np.arange(n), vit_ord - 1]
    keep = p_top >= conf_thresh
    y[keep] = vit_ord[keep]

    # Reuse strict V4 physics hygiene (chord monotonicity, impossible spans, held-finger steals, fast repeats)
    tmp_enc = {**enc, "y": y}
    y_clean, _ = physics_clean_labels(tmp_enc, "pianovam_auto")
    return y_clean


def _worker_shard(
    gpu_id: int,
    shard_rows: list[dict],
    ckpt_paths: list[str],
    weights: list[float],
    temps: list[float],
    batch_size: int,
    conf_thresh: float,
    min_labels: int,
    motif_pool: float,
    include_reverse: bool,
    mode: str,
    shard_out_dir: Path,
) -> None:
    if gpu_id == 5:
        raise RuntimeError("GPU 5 is faulty and must never be used")
    torch.set_num_threads(4)
    device = torch.device(f"cuda:{gpu_id}")
    models = []
    for p, w, t_ovr in zip(ckpt_paths, weights, temps):
        m, ckpt, is_v4 = load_v4_or_legacy(Path(p), device)
        if not is_v4:
            raise RuntimeError(f"Expected V4 checkpoint, got {p}")
        temp = float(t_ovr) if t_ovr > 0 else float(ckpt.get("temperature", 1.35))
        models.append((m, ckpt, float(w), temp))

    # Encode all rows in shard & sort by length for minimal padding waste
    t0 = time.time()
    encoded_pairs: list[tuple[dict, dict]] = []
    for row in shard_rows:
        try:
            enc = encode_sequence(row)
        except Exception:
            continue
        hu, hv = extract_held_edges(enc["t_sec"], enc["dur_sec"], enc["slice_ids"])
        enc["held_u"] = hu
        enc["held_v"] = hv
        encoded_pairs.append((row, enc))

    encoded_pairs.sort(key=lambda pair: len(pair[1]["x"]))
    teacher_logits: dict[str, np.ndarray] = {}
    pseudo_entries: list[dict] = []
    kept_lbl = 0
    tot_notes = 0

    for i in range(0, len(encoded_pairs), batch_size):
        chunk = encoded_pairs[i : i + batch_size]
        rows_c = [r for r, _ in chunk]
        encs_c = [e for _, e in chunk]
        lgs_c = _predict_batch_ensemble(models, encs_c, device, style_id=0)

        for row, enc, lg in zip(rows_c, encs_c, lgs_c):
            if motif_pool > 0.0:
                lg = apply_motif_pooling_np(lg, enc["pos"], enc["slice_ids"], motif_pool)
                lg -= lg.mean(axis=-1, keepdims=True)
            name = row["name"]
            if mode == "real":
                teacher_logits[name] = lg.astype(np.float16)
                continue

            q_ord = np.exp(crf_125_marginals_np(lg)[0])
            vit_ord = crf_125_viterbi_np(lg)
            y_ord = _filter_v4_pseudo_labels(enc, vit_ord, q_ord, conf_thresh)
            cnt = int((y_ord > 0).sum())
            tot_notes += len(y_ord)
            if cnt < min_labels:
                continue
            kept_lbl += cnt
            teacher_logits[name] = lg.astype(np.float16)

            enc_save = dict(enc)
            enc_save["y"] = y_ord
            enc_save["x"] = enc_save["x"].astype(np.float16)
            hand = row["hand"]
            other_hand = "LH" if hand == "RH" else "RH"
            partner_name = (name[:-3] + "-" + other_hand) if name.endswith("-" + hand) else ""
            entry: dict = {
                "meta": {
                    "name": name,
                    "partner_name": partner_name,
                    "hand": hand,
                    "source": "pdmx_pseudo",
                    "style_id": SOURCE_TO_STYLE["pdmx_pseudo"],
                    "tier": 2,
                    "domain": "score",
                    "sec": float(row["sec"]),
                },
                "orig": enc_save,
            }
            if include_reverse:
                # Reconstruct orig-ordered pseudo-labels for reverse_onset_groups
                inv_order = np.argsort(enc["order"])
                y_orig = y_ord[inv_order].tolist()
                row_lbl = {**row, "labels": [y_orig]}
                enc_rev = encode_sequence(reverse_onset_groups(row_lbl))
                rhu, rhv = extract_held_edges(enc_rev["t_sec"], enc_rev["dur_sec"], enc_rev["slice_ids"])
                enc_rev["held_u"] = rhu
                enc_rev["held_v"] = rhv
                enc_rev["x"] = enc_rev["x"].astype(np.float16)
                entry["rev"] = enc_rev
            pseudo_entries.append(entry)

        if (i // batch_size) % 25 == 0 and i > 0:
            print(
                f"  [GPU {gpu_id} {mode}] {i}/{len(encoded_pairs)} ({time.time()-t0:.1f}s) "
                f"saved={len(teacher_logits)}",
                flush=True,
            )

    shard_out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "teacher_logits": teacher_logits,
            "pseudo_entries": pseudo_entries,
            "kept_lbl": kept_lbl,
            "tot_notes": tot_notes,
        },
        shard_out_dir / f"shard_{mode}_gpu{gpu_id}.pt",
    )
    print(
        f"[GPU {gpu_id} {mode}] DONE {len(encoded_pairs)} hands -> saved={len(teacher_logits)} "
        f"kept_lbl={kept_lbl:,}/{tot_notes:,} in {time.time()-t0:.1f}s",
        flush=True,
    )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    cli.add_argument("--weights", type=float, nargs="*", default=None)
    cli.add_argument("--temps", type=float, nargs="*", default=None)
    cli.add_argument("--unlabeled-json", type=Path, default=None)
    cli.add_argument("--real-jsons", type=Path, nargs="*", default=None)
    cli.add_argument("--eval-jsons", type=Path, nargs="*", default=None)
    cli.add_argument("--out-pseudo-cache", type=Path, default=None)
    cli.add_argument("--out-pseudo-logits", type=Path, default=None)
    cli.add_argument("--out-real-logits", type=Path, default=None)
    cli.add_argument("--conf-thresh", type=float, default=0.82)
    cli.add_argument("--min-labels", type=int, default=12)
    cli.add_argument("--motif-pool", type=float, default=0.15)
    cli.add_argument("--batch-size", type=int, default=32)
    cli.add_argument("--no-reverse", action="store_true")
    cli.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3, 4, 6, 7])
    args = cli.parse_args()

    for g in args.gpus:
        if g == 5:
            raise ValueError("Refusing to use faulty GPU 5")

    weights = args.weights or [1.0] * len(args.checkpoints)
    temps = args.temps or [0.0] * len(args.checkpoints)
    ckpt_strs = [str(p) for p in args.checkpoints]
    shard_dir = Path("/root/code/github/music/auto-fingering/.scratch/fingering/v2/tmp_v4_teacher_shards")
    shard_dir.mkdir(parents=True, exist_ok=True)

    # Collect eval fingerprints for strict zero-leakage exclusion
    eval_names: set[str] = set()
    eval_sigs: set[str] = set()
    for ep in args.eval_jsons or []:
        if ep.exists():
            for r in json.loads(ep.read_bytes()):
                eval_names.add(r["name"])
                if len(r["notes"]) >= 24:
                    eval_sigs.add(_pitch_sig(r))

    ctx = mp.get_context("spawn")

    def _run_mode(rows: list[dict], mode: str) -> tuple[dict[str, np.ndarray], list[dict], int, int]:
        shards = [rows[i :: len(args.gpus)] for i in range(len(args.gpus))]
        procs = []
        for gid, sh in zip(args.gpus, shards):
            if not sh:
                continue
            p = ctx.Process(
                target=_worker_shard,
                args=(
                    gid, sh, ckpt_strs, weights, temps, args.batch_size,
                    args.conf_thresh, args.min_labels, args.motif_pool,
                    (not args.no_reverse), mode, shard_dir,
                ),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker exited with code {p.exitcode}")

        all_lg: dict[str, np.ndarray] = {}
        all_entries: list[dict] = []
        kl = tn = 0
        for gid, sh in zip(args.gpus, shards):
            if not sh:
                continue
            sp = shard_dir / f"shard_{mode}_gpu{gid}.pt"
            part = torch.load(sp, map_location="cpu", weights_only=False)
            all_lg.update(part["teacher_logits"])
            all_entries.extend(part["pseudo_entries"])
            kl += int(part["kept_lbl"])
            tn += int(part["tot_notes"])
            sp.unlink(missing_ok=True)
        return all_lg, all_entries, kl, tn

    t0 = time.time()
    if args.unlabeled_json and (args.out_pseudo_cache or args.out_pseudo_logits):
        raw_unl = json.loads(args.unlabeled_json.read_bytes())
        unl_clean = [
            r for r in raw_unl
            if r["name"] not in eval_names and (len(r["notes"]) < 24 or _pitch_sig(r) not in eval_sigs)
        ]
        print(
            f"[V4 Teacher] Running pseudo-label + soft-logit gen on {len(unl_clean):,}/{len(raw_unl):,} "
            f"zero-leakage hands across GPUs {args.gpus}...",
            flush=True,
        )
        p_lg, p_entries, kl, tn = _run_mode(unl_clean, "pseudo")
        if args.out_pseudo_cache:
            args.out_pseudo_cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"version": "v4.1-pseudo", "include_reverse": (not args.no_reverse), "train": p_entries},
                args.out_pseudo_cache,
            )
            print(
                f"Saved V4 pseudo cache ({len(p_entries):,} hands, {kl:,}/{tn:,} = {kl/max(1,tn):.1%} kept) "
                f"-> {args.out_pseudo_cache} in {time.time()-t0:.1f}s",
                flush=True,
            )
        if args.out_pseudo_logits:
            args.out_pseudo_logits.parent.mkdir(parents=True, exist_ok=True)
            torch.save(p_lg, args.out_pseudo_logits)
            print(f"Saved {len(p_lg):,} V4 pseudo teacher logits -> {args.out_pseudo_logits}", flush=True)

    if args.real_jsons and args.out_real_logits:
        t1 = time.time()
        real_rows: list[dict] = []
        seen: set[str] = set()
        for rp in args.real_jsons:
            for r in json.loads(rp.read_bytes()):
                if r["name"] not in seen:
                    seen.add(r["name"])
                    real_rows.append(r)
        print(f"[V4 Teacher] Exporting real-corpus teacher logits for {len(real_rows):,} hands...", flush=True)
        r_lg, _, _, _ = _run_mode(real_rows, "real")
        args.out_real_logits.parent.mkdir(parents=True, exist_ok=True)
        torch.save(r_lg, args.out_real_logits)
        print(f"Saved {len(r_lg):,} V4 real teacher logits -> {args.out_real_logits} in {time.time()-t1:.1f}s", flush=True)


if __name__ == "__main__":
    main()
