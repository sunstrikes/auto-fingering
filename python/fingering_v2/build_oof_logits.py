"""Assemble strictly Out-Of-Fold (OOF) Stage-1 125-dim logits from K piece-grouped fold models.

Uses the exact same SHA256 piece-ID fold assignment as `train_v4.py --num-folds K --fold-idx f`,
so every training hand `h` receives calibrated Stage-1 logits ONLY from fold model(s) that NEVER
saw either hand (RH or LH) of `h`'s piece during training. Eliminates the Stage-2 train/dev
overfit gap cleanly!
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

V2_PY_DIR = Path(__file__).resolve().parent
if str(V2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(V2_PY_DIR))

from crf_np import crf_125_marginals_np, lift_25_to_125_np  # noqa: E402
from features import F_DIM  # noqa: E402
from predict_eval_v4 import load_v4_or_legacy  # noqa: E402
from train_v4 import HEALTHY_GPUS, _attach_score_semantics, predict_v4_sequence  # noqa: E402


def piece_fold_id(it: dict, num_folds: int) -> int:
    meta = it["meta"]
    pk = str(meta.get("piece_id") or "")
    if not pk:
        nm = str(meta.get("name", ""))
        for suf in ("-RH", "-LH", "_RH", "_LH"):
            if nm.endswith(suf):
                nm = nm[: -len(suf)]
                break
        pk = nm
    return int(hashlib.sha256(pk.encode("utf-8")).hexdigest()[:8], 16) % num_folds


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--fold-checkpoints", type=Path, nargs="+", required=True, help="Ordered fold_0 .. fold_{K-1} checkpoints")
    cli.add_argument("--score-semantics-pt", type=Path, default=None)
    cli.add_argument("--sem-mode", type=str, default="all")
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()

    if args.gpu >= 0:
        assert args.gpu in HEALTHY_GPUS, f"GPU {args.gpu} is faulty and strictly forbidden"
    torch.set_num_threads(4)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")

    t0 = time.perf_counter()
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    items = cache["train"]
    if args.score_semantics_pt and args.score_semantics_pt.exists() and args.sem_mode != "none":
        sem_dict = torch.load(args.score_semantics_pt, map_location="cpu", weights_only=False)
        _attach_score_semantics(items, sem_dict, args.sem_mode)

    K = len(args.fold_checkpoints)
    by_fold: list[list[dict]] = [[] for _ in range(K)]
    for it in items:
        by_fold[piece_fold_id(it, K)].append(it)

    oof_logits: dict[str, np.ndarray] = {}
    tot_nll = tot_hits = tot_cnt = 0

    for f_idx, ck_path in enumerate(args.fold_checkpoints):
        m, ckpt, is_v4 = load_v4_or_legacy(ck_path, device)
        assert is_v4
        cfg = ckpt["config"]
        temp = float(ckpt.get("temperature", 1.35))
        sid = int(cfg.get("eval_style_id", 0))
        dis_role = bool(cfg.get("disentangle_hand_role", True))
        m_in = int(cfg.get("in_dim", F_DIM))

        f_nll = f_hits = f_cnt = 0
        with torch.no_grad():
            for it in by_fold[f_idx]:
                nm = it["meta"]["name"]
                enc = it["orig"]
                enc_m = enc if enc["x"].shape[-1] == m_in else {**enc, "x": enc["x"][:, :m_in]}
                res = predict_v4_sequence(m, enc_m, device, style_id=sid, disentangle_hand_role=dis_role)
                lg = res["crf_logits"].astype(np.float32) / temp
                if lg.shape[-1] == 25:
                    lg = lift_25_to_125_np(lg)
                lg -= lg.mean(axis=-1, keepdims=True)
                oof_logits[nm] = lg.astype(np.float16)

                y = enc["y"]
                known = y > 0
                if known.any():
                    q = crf_125_marginals_np(lg)[0]
                    f_nll -= float(q[known, y[known] - 1].sum())
                    f_hits += int((q.argmax(1)[known] + 1 == y[known]).sum())
                    f_cnt += int(known.sum())
        tot_nll += f_nll
        tot_hits += f_hits
        tot_cnt += f_cnt
        print(
            f"  [OOF fold {f_idx}/{K}] hands={len(by_fold[f_idx]):,} T={temp:.2f} | "
            f"OOF NLL={f_nll/max(1,f_cnt):.4f} marg={f_hits/max(1,f_cnt):.2%} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        del m
        torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(oof_logits, args.output)
    sz_mb = args.output.stat().st_size / (1024 * 1024)
    print(
        f"Saved {len(oof_logits):,} strictly OOF Stage-1 logits -> {args.output} ({sz_mb:.1f} MB) | "
        f"Overall OOF NLL={tot_nll/max(1,tot_cnt):.4f}, marg={tot_hits/max(1,tot_cnt):.2%}",
        flush=True,
    )


if __name__ == "__main__":
    main()
