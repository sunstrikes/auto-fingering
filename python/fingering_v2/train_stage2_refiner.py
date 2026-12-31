"""Train Stage-2 Dual-Hand + 3D-MuJoCo-Trajectory + Motif-Consensus Physics Refiner.

Takes a frozen Stage-1 ensemble of V4/V3.1/V2.9 checkpoints, precomputes Stage-1
logits & paired dual-hand trajectories across train/dev/gated_dev, and trains
`DualHandPhysicsRefiner` with:
  - Randomized Stage-1 temperature softening + synthetic adjacent-finger shift-run
    corruption so Stage-2 actively learns to fix multi-note phase shifts, held-finger
    steals, wrist-trajectory jerks, motif inconsistencies, and dual-hand mismatches
    rather than blindly copying Stage-1.
  - Zero-initialized residual 125-dim CRF + 3D MuJoCo PhysicsPotentialLayer.
  - Strict residual L2 regularization & dual-domain monitoring (`dev_v2` + `gated31`).
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn

V2_PY_DIR = Path(__file__).resolve().parent
if str(V2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(V2_PY_DIR))

from build_v4_cache import extract_held_edges  # noqa: E402
from crf import crf_125_marginals_np, crf_125_viterbi_np, lift_25_to_125_np, partial_crf_125_loss  # noqa: E402
from features import F_DIM  # noqa: E402
from models.dual_hand_physics_refiner import (  # noqa: E402
    STAGE2_PHYS_DIM,
    DualHandPhysicsRefiner,
    compute_stage2_physics_trajectory_features,
)
from predict_eval_v4 import load_v4_or_legacy  # noqa: E402
from train import predict_full_sequence  # noqa: E402
from train_v4 import (  # noqa: E402
    HEALTHY_GPUS,
    _attach_score_semantics,
    _parse_kv_float,
    _sem_cols_for_mode,
    predict_v4_sequence,
)


@torch.no_grad()
def precompute_stage1_ensemble_logits(
    models: list[tuple[nn.Module, dict, bool, float, float]],
    items: list[dict],
    device: torch.device,
    style_id_override: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute calibrated Stage-1 ensemble 125-dim logits for every hand item."""
    w_sum = sum(w for _, _, _, w, _ in models)
    out: dict[str, np.ndarray] = {}
    for item in items:
        enc = item["orig"]
        name = item["meta"]["name"]
        n = len(enc["x"])
        lg_tot = np.zeros((n, 125), dtype=np.float32)
        for m, ckpt, is_v4, w, temp in models:
            wn = w / w_sum
            if is_v4:
                cfg = ckpt["config"]
                sid = style_id_override if style_id_override is not None else int(cfg.get("eval_style_id", 2))
                tw = float(cfg.get("eval_tta_weight", 0.0))
                dis_role = bool(cfg.get("disentangle_hand_role", True))
                m_in = int(cfg.get("in_dim", F_DIM))
                enc_m = enc if enc["x"].shape[-1] == m_in else {**enc, "x": enc["x"][:, :m_in]}
                res = predict_v4_sequence(m, enc_m, device, style_id=sid, disentangle_hand_role=dis_role, tta_weight=tw)
                lg = res["crf_logits"].astype(np.float32) / temp
            else:
                enc_m = enc if enc["x"].shape[-1] == F_DIM else {**enc, "x": enc["x"][:, :F_DIM]}
                _, lg = predict_full_sequence(m, enc_m, device, tta=getattr(m, "use_tta_default", True))
                lg = lg.astype(np.float32) / temp
            if lg.shape[-1] == 25:
                lg = lift_25_to_125_np(lg)
            lg_tot += wn * lg
        # Center logits
        lg_tot -= lg_tot.mean(axis=-1, keepdims=True)
        out[name] = lg_tot.astype(np.float16)
    return out


def build_stage2_features_for_items(
    items: list[dict],
    logits_map: dict[str, np.ndarray],
    temp_scale: float = 1.0,
    corrupt_run_p: float = 0.0,
    corrupt_held_p: float = 0.0,
    drop_partner_p: float = 0.0,
    atlas_version: str = "v1",
    rng: random.Random | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compute `(base_logits_fp32 [N,125], s2_feat [N,66])` with dual-hand pairing and optional run/held corruption."""
    enc_by_name = {it["meta"]["name"]: it["orig"] for it in items}
    probs_by_name: dict[str, np.ndarray] = {}
    base_lg_by_name: dict[str, np.ndarray] = {}

    for it in items:
        name = it["meta"]["name"]
        if name not in logits_map:
            continue
        enc = it["orig"]
        lg = logits_map[name].astype(np.float32) / max(0.5, float(temp_scale))
        if (corrupt_run_p > 0.0 or corrupt_held_p > 0.0) and rng is not None and len(lg) >= 8:
            n = len(lg)
            lg5 = lg.reshape(n, 5, 5, 5).copy()
            if corrupt_run_p > 0.0:
                # Inject realistic adjacent-finger (+1/-1) shift-run bias on random 3..10 note spans
                # so Stage-2 learns to detect & repair phase-shift trajectories and wrist jerks!
                n_runs = max(1, int(round(n * corrupt_run_p / 6.0)))
                for _ in range(n_runs):
                    rlen = rng.randint(3, min(10, n))
                    st = rng.randint(0, n - rlen)
                    shift = rng.choice((-1, 1))
                    strength = rng.uniform(0.6, 1.5)
                    for t in range(st, st + rlen):
                        u = lg5[t].mean(axis=(0, 1))  # (5,)
                        f_top = int(np.argmax(u))
                        f_alt = max(0, min(4, f_top + shift))
                        if f_alt != f_top:
                            lg5[t, :, :, f_alt] += strength
                            lg5[t, :, :, f_top] -= 0.5 * strength
            if corrupt_held_p > 0.0:
                hu, hv = enc.get("held_u"), enc.get("held_v")
                midis = enc["midis"]
                if hu is not None and len(hu) > 0:
                    for u_i, v_i in zip(hu, hv):
                        if midis[u_i] != midis[v_i] and rng.random() < corrupt_held_p:
                            fu = int(np.argmax(lg5[u_i].mean(axis=(0, 1))))
                            lg5[v_i, :, :, fu] += rng.uniform(0.8, 1.6)
            lg = lg5.reshape(n, 125)
            lg -= lg.mean(axis=-1, keepdims=True)

        q_lp = crf_125_marginals_np(lg)[0]
        probs_by_name[name] = np.exp(q_lp).astype(np.float32)
        base_lg_by_name[name] = lg

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for it in items:
        name = it["meta"]["name"]
        if name not in probs_by_name:
            continue
        enc = it["orig"]
        pname = it["meta"].get("partner_name", "")
        use_partner = bool(pname and pname in probs_by_name and (rng is None or rng.random() >= drop_partner_p))
        p_probs = probs_by_name[pname] if use_partner else None
        p_enc = enc_by_name[pname] if use_partner else None
        s2 = compute_stage2_physics_trajectory_features(
            probs_by_name[name], enc, p_probs, p_enc, atlas_version=atlas_version
        )
        out[name] = (base_lg_by_name[name], s2)
    return out


def _collate_s2(windows: list[tuple[dict, np.ndarray, np.ndarray, float, float]]) -> dict:
    B = len(windows)
    lens = [len(w[0]["x"]) for w in windows]
    T = max(lens)
    in_dim = int(windows[0][0]["x"].shape[-1])
    all_valid = all(l == T for l in lens)

    x = torch.zeros((B, T, in_dim), dtype=torch.float32)
    s2 = torch.zeros((B, T, STAGE2_PHYS_DIM), dtype=torch.float32)
    base_lg = torch.zeros((B, T, 125), dtype=torch.float32)
    y = torch.zeros((B, T), dtype=torch.long)
    pos = torch.zeros((B, T), dtype=torch.float32)
    midis = torch.zeros((B, T), dtype=torch.long)
    t_sec = torch.zeros((B, T), dtype=torch.float32)
    dur_sec = torch.zeros((B, T), dtype=torch.float32)
    slice_ids = torch.zeros((B, T), dtype=torch.long)
    valid = torch.zeros((B, T), dtype=torch.bool)
    weights = torch.zeros(B, dtype=torch.float32)
    noises = torch.zeros(B, dtype=torch.float32)

    for b, (enc, blg, s2f, w, ns) in enumerate(windows):
        n = len(enc["x"])
        x[b, :n] = torch.from_numpy(np.asarray(enc["x"], dtype=np.float32))
        s2[b, :n] = torch.from_numpy(s2f)
        base_lg[b, :n] = torch.from_numpy(blg)
        y[b, :n] = torch.from_numpy(enc["y"])
        pos[b, :n] = torch.from_numpy(enc["pos"])
        midis[b, :n] = torch.from_numpy(enc["midis"])
        t_sec[b, :n] = torch.from_numpy(enc["t_sec"])
        dur_sec[b, :n] = torch.from_numpy(enc["dur_sec"])
        slice_ids[b, :n] = torch.from_numpy(enc["slice_ids"])
        valid[b, :n] = True
        weights[b] = w
        noises[b] = ns

    return {
        "x": x, "s2": s2, "base_lg": base_lg, "y": y, "pos": pos, "midis": midis,
        "t_sec": t_sec, "dur_sec": dur_sec, "slice_ids": slice_ids, "valid": valid,
        "weights": weights, "noises": noises, "lengths": torch.tensor(lens, dtype=torch.long),
        "all_valid": all_valid,
    }


@torch.no_grad()
def evaluate_stage2_split(
    model: DualHandPhysicsRefiner,
    items: list[dict],
    s2_cache: dict[str, tuple[np.ndarray, np.ndarray]],
    device: torch.device,
    alpha: float = 1.0,
) -> dict[str, float]:
    model.eval()
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    nll = mh = vh = cnt = 0
    base_nll = base_mh = 0
    held_steals = held_tot = 0
    for it in items:
        name = it["meta"]["name"]
        if name not in s2_cache:
            continue
        enc = it["orig"]
        y = enc["y"]
        known = y > 0
        if not known.any():
            continue
        blg, s2f = s2_cache[name]
        n = len(enc["x"])
        bx = torch.from_numpy(np.asarray(enc["x"], dtype=np.float32)).unsqueeze(0).to(device)
        bs2 = torch.from_numpy(s2f).unsqueeze(0).to(device)
        bpos = torch.from_numpy(enc["pos"]).unsqueeze(0).to(device)
        bmid = torch.from_numpy(enc["midis"]).unsqueeze(0).to(device)
        bt = torch.from_numpy(enc["t_sec"]).unsqueeze(0).to(device)
        bdur = torch.from_numpy(enc["dur_sec"]).unsqueeze(0).to(device)
        bsl = torch.from_numpy(enc["slice_ids"]).unsqueeze(0).to(device)
        bval = torch.ones((1, n), dtype=torch.bool, device=device)

        # Chunk if very long (>1024)
        if n <= 1024:
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, res_lg = model(bx, bs2, bpos, bmid, bt, bdur, bsl, bval, all_valid=True)
            res_np = res_lg[0].float().cpu().numpy()
        else:
            res_np = np.zeros((n, 125), dtype=np.float32)
            w_sum = np.zeros((n, 1), dtype=np.float32)
            st = 0
            while st < n:
                en = min(n, st + 1024)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    _, rl = model(
                        bx[:, st:en], bs2[:, st:en], bpos[:, st:en], bmid[:, st:en],
                        bt[:, st:en], bdur[:, st:en], bsl[:, st:en] - bsl[:, st:st + 1], bval[:, st:en], all_valid=True,
                    )
                ln = en - st
                w = np.ones((ln, 1), dtype=np.float32)
                if st > 0:
                    w[: min(160, ln)] *= np.linspace(0.05, 1.0, min(160, ln), dtype=np.float32)[:, None]
                if en < n:
                    w[-min(160, ln) :] *= np.linspace(1.0, 0.05, min(160, ln), dtype=np.float32)[:, None]
                res_np[st:en] += rl[0].float().cpu().numpy() * w
                w_sum[st:en] += w
                if en == n:
                    break
                st += 1024 - 320
            res_np /= np.maximum(1e-6, w_sum)

        tot_lg = blg + alpha * res_np
        q = crf_125_marginals_np(tot_lg)[0]
        v = crf_125_viterbi_np(tot_lg)
        qb = crf_125_marginals_np(blg)[0]
        pred_m = q.argmax(1) + 1
        nll -= float(q[known, y[known] - 1].sum())
        mh += int((pred_m[known] == y[known]).sum())
        vh += int((v[known] == y[known]).sum())
        base_nll -= float(qb[known, y[known] - 1].sum())
        base_mh += int((qb.argmax(1)[known] + 1 == y[known]).sum())
        cnt += int(known.sum())

        hu, hv = enc.get("held_u"), enc.get("held_v")
        if hu is not None and len(hu) > 0:
            midis = enc["midis"]
            for u, vv_i in zip(hu, hv):
                if known[vv_i]:
                    held_tot += 1
                    if pred_m[u] == pred_m[vv_i] and midis[u] != midis[vv_i]:
                        held_steals += 1

    denom = max(1, cnt)
    return {
        "nll": nll / denom,
        "marg": mh / denom,
        "vit": vh / denom,
        "base_nll": base_nll / denom,
        "base_marg": base_mh / denom,
        "held_steal": held_steals / max(1, held_tot),
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--stage1-checkpoints", type=Path, nargs="+", required=True)
    cli.add_argument("--stage1-weights", type=float, nargs="*", default=None)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--d-model", type=int, default=256)
    cli.add_argument("--n-layers", type=int, default=2)
    cli.add_argument("--n-heads", type=int, default=4)
    cli.add_argument("--dropout", type=float, default=0.35)
    cli.add_argument("--window", type=int, default=256)
    cli.add_argument("--batch-size", type=int, default=48)
    cli.add_argument("--epochs", type=int, default=12)
    cli.add_argument("--lr", type=float, default=8e-4)
    cli.add_argument("--res-l2", type=float, default=3e-3)
    cli.add_argument("--corrupt-run-p", type=float, default=0.06)
    cli.add_argument("--corrupt-held-p", type=float, default=0.08)
    cli.add_argument("--temp-min", type=float, default=0.90)
    cli.add_argument("--temp-max", type=float, default=1.40)
    cli.add_argument("--oof-logits-pt", type=Path, default=None, help="Strictly out-of-fold Stage-1 train logits .pt")
    cli.add_argument("--atlas-version", type=str, default="v2", choices=["v1", "v2"])
    cli.add_argument("--score-semantics-pt", type=Path, default=None)
    cli.add_argument("--sem-mode", type=str, default="none", choices=["none", "meter_key", "slur_voice", "all"])
    cli.add_argument("--metadata-drop-p", type=float, default=0.0)
    cli.add_argument("--use-anatomy-film", action="store_true")
    cli.add_argument("--style-id", type=int, default=0)
    cli.add_argument("--source-weights", type=str, nargs="*", default=None)
    cli.add_argument("--seed", type=int, default=4201)
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()

    if args.gpu >= 0:
        assert args.gpu in HEALTHY_GPUS, f"GPU {args.gpu} is faulty and strictly forbidden"
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    c = torch.load(args.cache, map_location="cpu", weights_only=False)
    sw = _parse_kv_float(args.source_weights)
    train_items = [it for it in c["train"] if (not sw or sw.get(it["meta"]["source"], 0.0) > 0)]
    dev_items = c["dev"]
    gdev_items = c.get("gated_dev", [])

    sem_cols, _ = _sem_cols_for_mode(args.sem_mode)
    in_dim = F_DIM + len(sem_cols)
    if sem_cols:
        if not args.score_semantics_pt or not args.score_semantics_pt.exists():
            raise FileNotFoundError(f"--sem-mode {args.sem_mode} requires --score-semantics-pt")
        sem_dict = torch.load(args.score_semantics_pt, map_location="cpu", weights_only=False)
        _attach_score_semantics(train_items, sem_dict, args.sem_mode)
        _attach_score_semantics(dev_items, sem_dict, args.sem_mode)
        _attach_score_semantics(gdev_items, sem_dict, args.sem_mode)

    raw_w = args.stage1_weights or [1.0] * len(args.stage1_checkpoints)
    s1_models = []
    for p, w in zip(args.stage1_checkpoints, raw_w):
        m, ckpt, is_v4 = load_v4_or_legacy(p, device)
        temp = float(ckpt.get("temperature", 1.25))
        s1_models.append((m, ckpt, is_v4, float(w), temp))

    t0 = time.time()
    if args.oof_logits_pt is not None and args.oof_logits_pt.exists():
        tr_lg = torch.load(args.oof_logits_pt, map_location="cpu", weights_only=False)
        print(f"Loaded strictly OOF Stage-1 train logits ({len(tr_lg):,} hands) from {args.oof_logits_pt}", flush=True)
    else:
        print(f"Precomputing in-sample Stage-1 ({len(s1_models)} models) logits for {len(train_items)} train...", flush=True)
        tr_lg = precompute_stage1_ensemble_logits(s1_models, train_items, device, style_id_override=args.style_id)
    dev_lg = precompute_stage1_ensemble_logits(s1_models, dev_items, device, style_id_override=args.style_id)
    gdev_lg = precompute_stage1_ensemble_logits(s1_models, gdev_items, device, style_id_override=args.style_id) if gdev_items else {}
    # Free Stage-1 GPU memory
    del s1_models
    torch.cuda.empty_cache()

    dev_s2 = build_stage2_features_for_items(dev_items, dev_lg, temp_scale=1.0, atlas_version=args.atlas_version)
    gdev_s2 = build_stage2_features_for_items(gdev_items, gdev_lg, temp_scale=1.0, atlas_version=args.atlas_version) if gdev_items else {}
    print(f"Stage-1 precomputation done in {time.time()-t0:.1f}s (atlas={args.atlas_version}, in_dim={in_dim})", flush=True)

    model = DualHandPhysicsRefiner(
        in_dim=in_dim, d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        dropout=args.dropout, crf_order=2, use_physics=True,
        atlas_version=args.atlas_version, use_anatomy_film=args.use_anatomy_film,
    ).to(device)
    ema = deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.1)
    ema_pairs = list(zip(ema.parameters(), model.parameters()))

    # Baseline check at step 0 (exact Stage-1 identity!)
    m0 = evaluate_stage2_split(ema, dev_items, dev_s2, device)
    mg0 = evaluate_stage2_split(ema, gdev_items, gdev_s2, device) if gdev_items else None
    g0_s = f" | gated31_base: nll={mg0['base_nll']:.4f} marg={mg0['base_marg']:.2%} hs={mg0['held_steal']:.2%}" if mg0 else ""
    print(f"[Stage-2 init] dev_base: nll={m0['base_nll']:.4f} marg={m0['base_marg']:.2%} vit={m0['vit']:.2%}{g0_s}", flush=True)

    best_score = m0["base_marg"] - 0.06 * m0["base_nll"]
    best_state = deepcopy(ema.state_dict())
    best_metrics = {"epoch": 0, "dev": m0, "gated31": mg0}

    for ep in range(1, args.epochs + 1):
        # Rebuild mildly temperature-jittered Stage-1 OOF trajectory features each epoch!
        temp_j = rng.uniform(float(args.temp_min), float(args.temp_max))
        tr_s2 = build_stage2_features_for_items(
            train_items,
            tr_lg,
            temp_scale=temp_j,
            corrupt_run_p=args.corrupt_run_p,
            corrupt_held_p=args.corrupt_held_p,
            drop_partner_p=0.20,
            atlas_version=args.atlas_version,
            rng=rng,
        )
        windows = []
        for it in train_items:
            name = it["meta"]["name"]
            if name not in tr_s2:
                continue
            enc = it["orig"]
            if not (enc["y"] > 0).any():
                continue
            w = sw.get(it["meta"]["source"], 1.0) if sw else 1.0
            ns = 0.004 if it["meta"]["tier"] <= 1 else 0.025
            blg, s2f = tr_s2[name]
            n = len(enc["x"])
            if n <= args.window:
                windows.append((enc, blg, s2f, w, ns))
            else:
                off = rng.randint(0, args.window - 1)
                starts = list(range(off, n - args.window + 1, args.window))
                if not starts or starts[0] > 0:
                    starts.insert(0, 0)
                if starts[-1] + args.window < n:
                    starts.append(n - args.window)
                for st in starts:
                    en = min(n, st + args.window)
                    sub = {k: (v[st:en] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in enc.items()}
                    sub["slice_ids"] = sub["slice_ids"] - sub["slice_ids"][0]
                    if (sub["y"] > 0).any():
                        windows.append((sub, blg[st:en], s2f[st:en], w, ns))
        rng.shuffle(windows)

        model.train()
        loss_sum = 0.0
        steps = 0
        for i in range(0, len(windows), args.batch_size):
            batch = _collate_s2(windows[i : i + args.batch_size])
            bx = batch["x"].to(device)
            if args.metadata_drop_p > 0.0 and bx.shape[-1] > F_DIM:
                m_drop = torch.rand(bx.shape[0], 1, 1, device=device) < float(args.metadata_drop_p)
                bx = bx.clone()
                bx[:, :, F_DIM:] = bx[:, :, F_DIM:].masked_fill(m_drop, 0.0)
            bs2 = batch["s2"].to(device)
            blg = batch["base_lg"].to(device)
            by = batch["y"].to(device)
            bpos = batch["pos"].to(device)
            bmid = batch["midis"].to(device)
            bt = batch["t_sec"].to(device)
            bdur = batch["dur_sec"].to(device)
            bsl = batch["slice_ids"].to(device)
            bval = batch["valid"].to(device)
            bw = batch["weights"].to(device)
            bns = batch["noises"].to(device)

            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, res_lg = model(
                    bx, bs2, bpos, bmid, bt, bdur, bsl, bval,
                    lengths=batch["lengths"], all_valid=batch["all_valid"],
                )
            tot_lg = blg + res_lg.float()
            loss_crf = partial_crf_125_loss(tot_lg, by, bval, noise=bns, sample_weights=bw, all_valid=batch["all_valid"])
            loss_reg = float(args.res_l2) * res_lg.float()[bval].pow(2).mean()
            loss = loss_crf + loss_reg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            with torch.no_grad():
                for pe, pm in ema_pairs:
                    pe.lerp_(pm, 0.05)
            loss_sum += float(loss.item())
            steps += 1
        sched.step()

        m_dev = evaluate_stage2_split(ema, dev_items, dev_s2, device)
        sc = m_dev["marg"] - 0.06 * m_dev["nll"]
        is_best = sc > best_score
        g_str = ""
        m_gdev = None
        if gdev_items and (is_best or ep == args.epochs):
            m_gdev = evaluate_stage2_split(ema, gdev_items, gdev_s2, device)
            g_str = f" | gated31: nll={m_gdev['nll']:.4f}({m_gdev['base_nll']:.4f}) marg={m_gdev['marg']:.2%}({m_gdev['base_marg']:.2%}) hs={m_gdev['held_steal']:.2%}"
        tag = "*" if is_best else " "
        print(
            f"{tag} ep{ep:02d}/{args.epochs} loss={loss_sum/max(1,steps):.4f} | "
            f"dev: nll={m_dev['nll']:.4f}({m_dev['base_nll']:.4f}) marg={m_dev['marg']:.2%}({m_dev['base_marg']:.2%}) "
            f"vit={m_dev['vit']:.2%} hs={m_dev['held_steal']:.2%}{g_str}",
            flush=True,
        )
        if is_best:
            best_score = sc
            best_state = deepcopy(ema.state_dict())
            best_metrics = {"epoch": ep, "dev": m_dev, "gated31": m_gdev}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "v4.0-stage2",
            "config": {
                "in_dim": in_dim,
                "sem_mode": args.sem_mode,
                "atlas_version": args.atlas_version,
                "use_anatomy_film": bool(args.use_anatomy_film),
                "d_model": args.d_model,
                "n_layers": args.n_layers,
                "n_heads": args.n_heads,
                "dropout": args.dropout,
                "crf_order": 2,
                "use_physics": True,
                "oof_trained": bool(args.oof_logits_pt is not None),
                "stage1_checkpoints": [str(p) for p in args.stage1_checkpoints],
                "stage1_weights": raw_w,
            },
            "state_dict": best_state,
            "metrics": best_metrics,
        },
        args.output,
    )
    print(f"Saved Stage-2 DualHandPhysicsRefiner -> {args.output}: {best_metrics}", flush=True)


if __name__ == "__main__":
    main()
