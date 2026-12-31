"""Wave 3 W3.2: KL-Anchored Trajectory DPO-3D + Dual-Track Ulnar Fine-Tuning.

Fine-tunes a Stage-1 V5 checkpoint (warm-started + frozen reference anchor `ref_model`) with:
  1. Exact 2nd-Order CRF Trajectory DPO Loss on real L1-L4 continuous MuJoCo preference pairs
     `(y^+, y^-)`: since partition function `log Z(x)` cancels identically in
     `log P(y^+|x) - log P(y^-|x) = S(y^+, x) - S(y^-, x)`, exact sequence DPO is both
     mathematically exact and O(L) fast!
  2. Reference KL anchor (`kl_ref_weight`) preventing symbolic accuracy drift (`dev_v2 +-0.10 pp`).
  3. Full supervised `D_v5` CRF + Dual-Track Ulnar Counterfactual (`ulnar_cf_pt`, `loss_mono`,
     `loss_cf_kl`) + `HandAnatomyFiLM` + `use_ulnar_trigram` (Atlas v2).
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import math
from pathlib import Path
import pickle
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

V2_PY_DIR = Path(__file__).resolve().parent
if str(V2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(V2_PY_DIR))

from features import F_DIM  # noqa: E402
from models.v4_architectures import V4FingeringBase, build_v4_model  # noqa: E402
from train_v4 import (  # noqa: E402
    HEALTHY_GPUS,
    _attach_score_semantics,
    _iter_prefetched,
    _parse_kv_float,
    _sem_cols_for_mode,
    _slice_v4,
    collate_v4,
    compute_v4_loss,
    evaluate_v4_split,
    prepare_v4_windows,
)


def _crf_125_path_score(logits_125: torch.Tensor, y: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Exact unnormalized 2nd-order CRF trajectory score `S(y, x)` summed over valid steps `(B,)`.

    Matches `partial_crf_125_loss(noise=0)` log-partition cancellation to machine precision (~1e-6),
    including exact marginalization over unobserved start boundary `(f_{-2}, f_{-1})`.
    """
    B, T, _ = logits_125.shape
    lg = logits_125.float().view(B, T, 5, 5, 5)
    y0 = (y - 1).clamp(0, 4)  # (B, T)
    b_ar = torch.arange(B, device=logits_125.device)
    # Step 0 marginalized over f_{-2}: a0[b, f_{-1}] = logsumexp_{f_{-2}} lg[b, 0, f_{-2}, f_{-1}, y0[b,0]]
    a0 = torch.logsumexp(lg[b_ar, 0, :, :, y0[:, 0]], dim=1)  # (B, 5)
    if T == 1:
        return torch.logsumexp(a0, dim=1) * valid[:, 0].float()
    # Step 1 coupled over shared f_{-1}: s01[b] = logsumexp_{f_{-1}} (a0[b, f_{-1}] + lg[b, 1, f_{-1}, y0[b,0], y0[b,1]])
    lg1_y = lg[b_ar, 1, :, y0[:, 0], y0[:, 1]]  # (B, 5)
    s0_only = torch.logsumexp(a0, dim=1) * valid[:, 0].float()
    s01 = torch.logsumexp(a0 + lg1_y, dim=1)
    base = torch.where(valid[:, 1], s01, s0_only)
    if T == 2:
        return base
    # Steps 2..T-1: exact trigram score lg[:, t, y[t-2], y[t-1], y[t]]
    idx_tri = y0[:, :-2] * 25 + y0[:, 1:-1] * 5 + y0[:, 2:]  # (B, T-2)
    s_rest = logits_125[:, 2:].float().gather(2, idx_tri.unsqueeze(-1)).squeeze(-1) * valid[:, 2:].float()
    return base + s_rest.sum(dim=1)


def compute_dpo3d_batch_loss(
    model: V4FingeringBase,
    ref_model: V4FingeringBase,
    pair_batch: list[tuple[dict, np.ndarray, np.ndarray, float, int]],
    device: torch.device,
    use_amp: bool,
    *,
    beta: float = 0.25,
    kl_anchor_weight: float = 0.50,
    ref_temp: float = 1.35,
    disentangle_hand_role: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact temperature-calibrated KL+MSE-anchored 2nd-order CRF trajectory DPO loss."""
    col = collate_v4([(sub, 1.0, 0.004, 1.0, int(sid)) for sub, _, _, _, sid in pair_batch])
    B, T = col["valid"].shape
    y_pos = torch.zeros((B, T), dtype=torch.long)
    y_neg = torch.zeros((B, T), dtype=torch.long)
    p_w = torch.zeros(B, dtype=torch.float32)
    for b, (sub, yp, yn, mrg, _sid) in enumerate(pair_batch):
        ln = len(yp)
        y_pos[b, :ln] = torch.from_numpy(yp.astype(np.int64))
        y_neg[b, :ln] = torch.from_numpy(yn.astype(np.int64))
        p_w[b] = min(2.0, 0.5 + 0.05 * float(mrg))

    bx = col["x"].to(device)
    bt = col["t_sec"].to(device)
    bdur = col["dur_sec"].to(device)
    bpos = col["pos"].to(device)
    bmid = col["midis"].to(device)
    bsl = col["slice_ids"].to(device)
    bval = col["valid"].to(device)
    bsid = col["style_ids"].to(device)
    bhs = col["hand_signs"].to(device)
    hr = (bhs < 0).long() if disentangle_hand_role else torch.zeros_like(bhs, dtype=torch.long)
    vb, vu, vv = col["vb"].to(device), col["vu"].to(device), col["vv"].to(device)
    hb, hu, hv = col["hb"].to(device), col["hu"].to(device), col["hv"].to(device)
    y_pos = y_pos.to(device)
    y_neg = y_neg.to(device)
    p_w = p_w.to(device)

    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
        out = model.forward_v4(
            bx, bpos, bmid, bt, bdur, bsl, bval,
            voice_edges=(vb, vu, vv), held_edges=(hb, hu, hv),
            style_ids=bsid, hand_role_ids=hr, lengths=col["lengths"], all_valid=col["all_valid"],
        )
    with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
        ref_out = ref_model.forward_v4(
            bx, bpos, bmid, bt, bdur, bsl, bval,
            voice_edges=(vb, vu, vv), held_edges=(hb, hu, hv),
            style_ids=bsid, hand_role_ids=hr, lengths=col["lengths"], all_valid=col["all_valid"],
        )

    inv_t = 1.0 / max(0.5, float(ref_temp))
    lg = out["crf_logits"].float() * inv_t
    lg_ref = ref_out["crf_logits"].float() * inv_t

    # Exact length-normalized calibrated log-ratio (partition function log Z cancels identically!)
    lens_f = bval.sum(dim=1).float().clamp_min(1.0)
    d_theta = (_crf_125_path_score(lg, y_pos, bval) - _crf_125_path_score(lg, y_neg, bval)) / lens_f
    d_ref = (_crf_125_path_score(lg_ref, y_pos, bval) - _crf_125_path_score(lg_ref, y_neg, bval)) / lens_f
    margin_logit = float(beta) * (d_theta - d_ref)
    dpo_vec = -F.logsigmoid(margin_logit)
    loss_dpo = (dpo_vec * p_w).sum() / p_w.sum().clamp_min(1.0)

    # Calibrated KL + mild mean-centered logit-norm anchor prevents T* blowup
    lp_cur = F.log_softmax(lg, dim=-1)
    p_ref = F.softmax(lg_ref, dim=-1)
    lp_ref = F.log_softmax(lg_ref, dim=-1)
    kl_tok = (p_ref * (lp_ref - lp_cur)).sum(dim=-1)
    loss_kl = kl_tok[bval].mean()
    lg_c = lg - lg.mean(dim=-1, keepdim=True)
    lg_rc = lg_ref - lg_ref.mean(dim=-1, keepdim=True)
    loss_mse = (lg_c - lg_rc).pow(2).mean(dim=-1)[bval].mean()

    total = loss_dpo + float(kl_anchor_weight) * (loss_kl + 0.15 * loss_mse)
    win_rate = float((d_theta.detach() > 0).float().mean().item())
    return total, {"dpo": float(loss_dpo.detach().item()), "kl": float(loss_kl.detach().item()), "win": win_rate}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--init-from", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--dpo-pairs-pt", type=Path, default=None)
    cli.add_argument("--dpo-weight", type=float, default=0.35)
    cli.add_argument("--dpo-beta", type=float, default=0.35)
    cli.add_argument("--kl-anchor-weight", type=float, default=0.15)
    cli.add_argument("--ulnar-cf-pt", type=Path, default=None)
    cli.add_argument("--cf-prob", type=float, default=0.50)
    cli.add_argument("--cf-weight", type=float, default=0.85)
    cli.add_argument("--cf-kl-weight", type=float, default=0.35)
    cli.add_argument("--mono-reg-weight", type=float, default=0.25)
    cli.add_argument("--enable-ulnar-conditioning", action="store_true")
    cli.add_argument("--anatomy-lr-mult", type=float, default=2.5)
    cli.add_argument("--clamped-posteriors-pt", type=Path, default=None)
    cli.add_argument("--clamped-edge-weight", type=float, default=0.0)
    cli.add_argument("--bag-multi-ref-pt", type=Path, default=None)
    cli.add_argument("--score-semantics-pt", type=Path, default=None)
    cli.add_argument("--source-weights", type=str, nargs="*", default=None)
    cli.add_argument("--source-noises", type=str, nargs="*", default=None)
    cli.add_argument("--epochs", type=int, default=3)
    cli.add_argument("--lr", type=float, default=1.5e-4)
    cli.add_argument("--batch-size", type=int, default=48)
    cli.add_argument("--dpo-batch-size", type=int, default=24)
    cli.add_argument("--window", type=int, default=256)
    cli.add_argument("--seed", type=int, default=5401)
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()

    if args.gpu >= 0:
        assert args.gpu in HEALTHY_GPUS, f"GPU {args.gpu} is faulty and strictly forbidden"
    torch.set_num_threads(4)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    init_ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
    cfg = dict(init_ck["config"])
    if args.enable_ulnar_conditioning:
        cfg["use_anatomy_film"] = True
        cfg["use_ulnar_trigram"] = True
        cfg["supports_anatomy"] = True

    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    sw = _parse_kv_float(args.source_weights)
    s_noises = _parse_kv_float(args.source_noises)
    train_items = [it for it in cache["train"] if (not sw or sw.get(it["meta"]["source"], 0.0) > 0)]
    dev_items = cache["dev"]
    gdev_items = cache.get("gated_dev", [])

    sem_mode = str(cfg.get("sem_mode", "none"))
    sem_cols, _ = _sem_cols_for_mode(sem_mode)
    if sem_cols and args.score_semantics_pt and args.score_semantics_pt.exists():
        sem_dict = torch.load(args.score_semantics_pt, map_location="cpu", weights_only=False)
        _attach_score_semantics(train_items, sem_dict, sem_mode)
        _attach_score_semantics(dev_items, sem_dict, sem_mode)
        _attach_score_semantics(gdev_items, sem_dict, sem_mode)

    def _build_from_cfg(c_dict: dict) -> V4FingeringBase:
        return build_v4_model(
            arch=c_dict["arch"],
            in_dim=c_dict.get("in_dim", F_DIM),
            d_model=c_dict["d_model"],
            d_slice=c_dict.get("d_slice", 256),
            n_layers=c_dict["n_layers"],
            n_heads=c_dict["n_heads"],
            dropout=c_dict.get("dropout", 0.35),
            drop_path=c_dict.get("drop_path", 0.08),
            local_window=c_dict.get("local_window", 64),
            crf_order=c_dict.get("crf_order", 2),
            use_physics=c_dict.get("use_physics", True),
            use_style_film=c_dict.get("use_style_film", True),
            use_hand_role=c_dict.get("disentangle_hand_role", True),
            use_wrist_aux=c_dict.get("use_wrist_aux", True),
            use_slice_lattice=c_dict.get("use_slice_lattice", True),
            same_slice_barrier=c_dict.get("same_slice_barrier", 0.0),
            use_trigram_physics=c_dict.get("use_trigram_physics", False),
            use_chord_trigram=c_dict.get("use_chord_trigram", False),
            use_wrist_feedback=c_dict.get("use_wrist_feedback", False),
            use_slice_argi=c_dict.get("use_slice_argi", False),
            use_anatomy_film=c_dict.get("use_anatomy_film", False),
            use_ulnar_trigram=c_dict.get("use_ulnar_trigram", False),
            atlas_version=c_dict.get("atlas_version", "v1"),
            use_slice_lattice_2nd=c_dict.get("use_slice_lattice_2nd", False),
            use_hand_frame_gate=c_dict.get("use_hand_frame_gate", False),
            num_modes=c_dict.get("num_modes", 1),
        )

    model = _build_from_cfg(cfg).to(device)
    src_sd = init_ck["state_dict"]
    dst_sd = model.state_dict()
    for k, v in src_sd.items():
        if k not in dst_sd or k.startswith("physics_engine."):
            continue
        tgt = dst_sd[k]
        if v.shape == tgt.shape:
            dst_sd[k] = v.to(tgt.device, dtype=tgt.dtype)
        elif k.startswith("trigram_phys_pot.") and v.ndim == tgt.ndim and all(s <= t for s, t in zip(v.shape, tgt.shape)):
            exp = torch.zeros_like(tgt)
            exp[tuple(slice(0, s) for s in v.shape)] = v.to(tgt.device, dtype=tgt.dtype)
            dst_sd[k] = exp
    model.load_state_dict(dst_sd, strict=True)

    ref_model = deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ema = deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    # Load DPO-3D pairs and map back to encoded training windows (preserving true style_id!)
    dpo_items: list[tuple[dict, np.ndarray, np.ndarray, float, int]] = []
    if args.dpo_pairs_pt and args.dpo_pairs_pt.exists():
        with args.dpo_pairs_pt.open("rb") as f:
            dpo_pack = pickle.load(f)
        by_name = {
            it["meta"]["name"]: (it["orig"], int(it["meta"].get("style_id", 0)))
            for it in train_items
        }
        for rec in dpo_pack["pairs"]:
            pair_info = by_name.get(rec["name"])
            if pair_info is None:
                continue
            enc, sid_i = pair_info
            st, en = int(rec["st"]), int(rec["en"])
            if en <= len(enc["x"]) and (en - st) == len(rec["y_pos"]):
                dpo_items.append((_slice_v4(enc, st, en), rec["y_pos"], rec["y_neg"], float(rec["margin"]), sid_i))
        print(f"Loaded {len(dpo_items):,} matched DPO-3D preference pairs from {args.dpo_pairs_pt}", flush=True)

    ulnar_cf_pack = torch.load(args.ulnar_cf_pt, map_location="cpu", weights_only=False) if (args.ulnar_cf_pt and args.ulnar_cf_pt.exists()) else None
    clamped_dict = torch.load(args.clamped_posteriors_pt, map_location="cpu", weights_only=False) if (args.clamped_posteriors_pt and args.clamped_posteriors_pt.exists()) else None
    bag_dict = torch.load(args.bag_multi_ref_pt, map_location="cpu", weights_only=False) if (args.bag_multi_ref_pt and args.bag_multi_ref_pt.exists()) else None

    anat_prefixes = ("anatomy_film.", "physics_pot.", "trigram_phys_pot.")
    pg_base, pg_anat = [], []
    for nm_p, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (pg_anat if nm_p.startswith(anat_prefixes) else pg_base).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": pg_base, "lr": args.lr, "weight_decay": 1e-2, "lr_mult": 1.0},
            {"params": pg_anat, "lr": args.lr * args.anatomy_lr_mult, "weight_decay": 1e-2, "lr_mult": float(args.anatomy_lr_mult)},
        ]
    )
    ema_pairs = list(zip(ema.parameters(), model.parameters()))
    eval_sid = int(cfg.get("eval_style_id", 0))
    dis_role = bool(cfg.get("disentangle_hand_role", True))

    m0 = evaluate_v4_split(ema, dev_items, device, style_id=eval_sid, disentangle_hand_role=dis_role)
    mg0 = evaluate_v4_split(ema, gdev_items, device, style_id=eval_sid, disentangle_hand_role=dis_role, temps=(m0["temperature"],)) if gdev_items else None
    ref_temp = float(m0["temperature"])
    print(
        f"[W3.2 Init] dev: nll={m0['cal_nll']:.4f}(T={ref_temp:.2f}) marg={m0['cal_marg']:.2%} "
        + (f"| gated31: nll={mg0['cal_nll']:.4f} marg={mg0['cal_marg']:.2%}" if mg0 else ""),
        flush=True,
    )

    best_score = -1e9
    best_state = deepcopy(ema.state_dict())
    best_metrics = {"epoch": 0, "dev": m0, "gated31": mg0}
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        windows = prepare_v4_windows(
            train_items, rng, sw or {it["meta"]["source"]: 1.0 for it in train_items},
            window=args.window, source_noises=s_noises,
            ulnar_cf_pack=ulnar_cf_pack, cf_prob=args.cf_prob, cf_weight=args.cf_weight,
            clamped_dict=clamped_dict, bag_dict=bag_dict,
        )
        rng.shuffle(dpo_items)
        dpo_ptr = 0
        steps_ep = max(1, (len(windows) + args.batch_size - 1) // args.batch_size)
        dpo_sum = kl_sum = win_sum = sup_sum = 0.0
        n_dpo = n_st = 0

        for step_i, batch in enumerate(_iter_prefetched(windows, args.batch_size, pin_memory=(device.type == "cuda"), num_workers=2)):
            prog = ((ep - 1) * steps_ep + step_i) / float(max(1, args.epochs * steps_ep))
            lr_m = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = args.lr * lr_m * pg["lr_mult"]

            loss_sup, info_s = compute_v4_loss(
                model, batch, device, use_amp,
                flip_hand_p=0.0, disentangle_hand_role=dis_role,
                style_drop_p=0.20 if cfg.get("use_style_film", True) else 0.0,
                slice_lattice_weight=0.25 if cfg.get("use_slice_lattice", True) else 0.0,
                wrist_vel_weight=0.5 if cfg.get("use_wrist_feedback", False) else 0.0,
                cf_kl_weight=args.cf_kl_weight if ulnar_cf_pack is not None else 0.0,
                mono_reg_weight=args.mono_reg_weight if ulnar_cf_pack is not None else 0.0,
                clamped_edge_weight=args.clamped_edge_weight if clamped_dict is not None else 0.0,
                metadata_drop_p=0.35 if sem_cols else 0.0,
                shift_gate_weight=0.10 if cfg.get("use_hand_frame_gate", False) else 0.0,
            )

            loss_tot = loss_sup
            if dpo_items and args.dpo_weight > 0.0:
                if dpo_ptr + args.dpo_batch_size > len(dpo_items):
                    rng.shuffle(dpo_items)
                    dpo_ptr = 0
                pb = dpo_items[dpo_ptr : dpo_ptr + args.dpo_batch_size]
                dpo_ptr += args.dpo_batch_size
                l_dpo, d_info = compute_dpo3d_batch_loss(
                    model, ref_model, pb, device, use_amp,
                    beta=args.dpo_beta, kl_anchor_weight=args.kl_anchor_weight,
                    ref_temp=ref_temp, disentangle_hand_role=dis_role,
                )
                loss_tot = loss_tot + float(args.dpo_weight) * l_dpo
                dpo_sum += d_info["dpo"]
                kl_sum += d_info["kl"]
                win_sum += d_info["win"]
                n_dpo += 1

            opt.zero_grad(set_to_none=True)
            loss_tot.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
            opt.step()
            with torch.no_grad():
                for pe, pm in ema_pairs:
                    pe.lerp_(pm, 0.05)
            sup_sum += float(loss_sup.item())
            n_st += 1

        m_dev = evaluate_v4_split(ema, dev_items, device, style_id=eval_sid, disentangle_hand_role=dis_role)
        m_gdev = evaluate_v4_split(ema, gdev_items, device, style_id=eval_sid, disentangle_hand_role=dis_role, temps=(m_dev["temperature"],)) if gdev_items else None
        sc = (
            m_dev["cal_marg"] - 0.15 * m_dev["cal_nll"]
            + (0.35 * m_gdev["cal_marg"] - 0.10 * m_gdev["cal_nll"] if m_gdev else 0.0)
        )
        if sc > best_score:
            best_score = sc
            best_state = deepcopy(ema.state_dict())
            best_metrics = {"epoch": ep, "dev": m_dev, "gated31": m_gdev}
        print(
            f"  ep{ep:02d}/{args.epochs} ({time.time()-t0:.0f}s) sup={sup_sum/max(1,n_st):.4f} "
            f"dpo={dpo_sum/max(1,n_dpo):.4f}(win={win_sum/max(1,n_dpo):.1%},kl={kl_sum/max(1,n_dpo):.4f}) | "
            f"dev: nll={m_dev['cal_nll']:.4f}(T={m_dev['temperature']:.2f},raw={m_dev['raw_nll']:.4f}) marg={m_dev['cal_marg']:.2%} "
            + (f"| g31: nll={m_gdev['cal_nll']:.4f} marg={m_gdev['cal_marg']:.2%}" if m_gdev else ""),
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "v4.0",
            "config": cfg,
            "state_dict": best_state,
            "temperature": best_metrics["dev"]["temperature"],
            "metrics": best_metrics,
            "seed": args.seed,
        },
        args.output,
    )
    print(f"Saved W3.2 DPO-3D + Ulnar checkpoint -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
