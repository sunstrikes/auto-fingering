"""Multi-GPU shardable V5 Super-Teacher 125-dim CRF logit generator for Born-Again Self-Distillation.

Generates temperature-calibrated, centered float16 `(N, 125)` teacher logits from a heterogeneous
V5 ensemble across all training hands (and optionally a zero-leakage unlabeled PDMX slice).
Supports `--shard-idx / --num-shards` so 7 healthy GPUs finish all 10,074 hands in ~90 seconds!
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

V2_PY_DIR = Path(__file__).resolve().parent
if str(V2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(V2_PY_DIR))

from crf_np import lift_25_to_125_np  # noqa: E402
from features import F_DIM  # noqa: E402
from predict_eval_v4 import load_v4_or_legacy  # noqa: E402
from train_v4 import (  # noqa: E402
    HEALTHY_GPUS,
    _attach_score_semantics,
    _sem_cols_for_mode,
    predict_v4_sequence,
)


def cmd_generate(args: argparse.Namespace) -> None:
    if args.gpu >= 0:
        assert args.gpu in HEALTHY_GPUS, f"GPU {args.gpu} is faulty and strictly forbidden"
    torch.set_num_threads(4)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")

    t0 = time.perf_counter()
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    items = cache["train"]
    if args.num_shards > 1:
        items = [it for i, it in enumerate(items) if i % args.num_shards == args.shard_idx]

    sem_dict = (
        torch.load(args.score_semantics_pt, map_location="cpu", weights_only=False)
        if args.score_semantics_pt and args.score_semantics_pt.exists()
        else None
    )
    if sem_dict is not None:
        _attach_score_semantics(items, sem_dict, "all")

    raw_w = args.weights or [1.0] * len(args.checkpoints)
    assert len(raw_w) == len(args.checkpoints)
    w_sum = sum(raw_w)

    models = []
    for idx, (p, w) in enumerate(zip(args.checkpoints, raw_w)):
        m, ckpt, is_v4 = load_v4_or_legacy(p, device)
        assert is_v4
        temp = float(args.temps[idx]) if (args.temps and idx < len(args.temps)) else float(ckpt.get("temperature", 1.35))
        models.append((m, ckpt, float(w) / w_sum, temp))

    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for i, it in enumerate(items):
            nm = it["meta"]["name"]
            enc = it["orig"]
            n = len(enc["x"])
            lg_tot = np.zeros((n, 125), dtype=np.float32)
            for m, ckpt, wn, temp in models:
                cfg = ckpt["config"]
                m_in = int(cfg.get("in_dim", F_DIM))
                sid = int(cfg.get("eval_style_id", 0))
                dis_role = bool(cfg.get("disentangle_hand_role", True))
                sem_cols, _ = _sem_cols_for_mode(str(cfg.get("sem_mode", "none")))
                if m_in == enc["x"].shape[-1]:
                    enc_m = enc
                elif not sem_cols:
                    enc_m = {**enc, "x": enc["x"][:, :F_DIM]}
                else:
                    cols_full = list(range(F_DIM)) + [F_DIM + c for c in sem_cols]
                    enc_m = {**enc, "x": enc["x"][:, cols_full]}
                res = predict_v4_sequence(m, enc_m, device, style_id=sid, disentangle_hand_role=dis_role)
                lg = res["crf_logits"].astype(np.float32) / temp
                if lg.shape[-1] == 25:
                    lg = lift_25_to_125_np(lg)
                lg_tot += wn * lg
            lg_tot -= lg_tot.mean(axis=-1, keepdims=True)
            out[nm] = lg_tot.astype(np.float16)
            if (i + 1) % 300 == 0:
                print(
                    f"[shard {args.shard_idx}/{args.num_shards} gpu={args.gpu}] "
                    f"{i+1}/{len(items)} hands ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.output)
    print(
        f"[shard {args.shard_idx}/{args.num_shards}] Saved {len(out):,} teacher logits -> {args.output} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )


def cmd_merge(args: argparse.Namespace) -> None:
    merged: dict[str, np.ndarray] = {}
    for p in args.inputs:
        part = torch.load(p, map_location="cpu", weights_only=False)
        merged.update(part)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, args.output)
    sz_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Merged {len(merged):,} V5 Super-Teacher logits -> {args.output} ({sz_mb:.1f} MB)", flush=True)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="cmd", required=True)

    pg = sub.add_parser("gen")
    pg.add_argument("--cache", type=Path, required=True)
    pg.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    pg.add_argument("--weights", type=float, nargs="*", default=None)
    pg.add_argument("--temps", type=float, nargs="*", default=None)
    pg.add_argument("--score-semantics-pt", type=Path, default=None)
    pg.add_argument("--shard-idx", type=int, default=0)
    pg.add_argument("--num-shards", type=int, default=1)
    pg.add_argument("--gpu", type=int, default=0)
    pg.add_argument("--output", type=Path, required=True)

    pm = sub.add_parser("merge")
    pm.add_argument("--inputs", type=Path, nargs="+", required=True)
    pm.add_argument("--output", type=Path, required=True)

    args = cli.parse_args()
    if args.cmd == "gen":
        cmd_generate(args)
    else:
        cmd_merge(args)


if __name__ == "__main__":
    main()
