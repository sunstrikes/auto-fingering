"""Wave 2 W2.4: Large-Scale Unlabeled Solo-Piano Self-Supervised + 3D-Physics Pretraining.

Pretrains `hier_slice_note`, `hybrid_conformer`, or `polygraph_bilstm` backbones on
`.scratch/fingering/v2/cache/pdmx_pretrain_100k.pt` (33,888+ zero-leakage grand-staff
solo-piano hands, >8.25M notes) using two complementary zero-label objectives:
  1. Masked Slice Pitch/Chord/Voice Reconstruction (`L_mask`): randomly masks 18% of
     onset slices in input features `x` (preserving temporal rhythm) and predicts exact
     pitch class (12-way), octave (7-way), black-key bit, chord size `k` (5-way), and
     relative interval to previous slice from the contextual representation `h`.
  2. Unsupervised 3D Atlas v2 Biomechanical Energy Minimization (`L_phys_unsup`):
     minimizes expected L1-L3 MuJoCo joint effort, fingertip error, 3D capsule collision,
     wrist travel, ulnar 3-4/4-5 stretch, black-key thumb cost, chord-rank infeasibility,
     and chord monotonicity violations under the model's CRF transition marginals,
     paired with an entropy floor (`>= 0.65 nats`) to prevent degenerate mode collapse.

Outputs standard V4 checkpoint (`state_dict` of EMA weights) directly consumable via
`train_v4.py --init-from <ckpt.pt>`.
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
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

V2_PY_DIR = Path(__file__).resolve().parent
if str(V2_PY_DIR) not in sys.path:
    sys.path.insert(0, str(V2_PY_DIR))

from build_v4_cache import extract_held_edges  # noqa: E402
from features import F_DIM, encode_sequence  # noqa: E402
from models.v4_architectures import V4FingeringBase, build_v4_model  # noqa: E402
from train_v4 import (  # noqa: E402
    HEALTHY_GPUS,
    _rebuild_voice_edges_with_ids,
    _sem_cols_for_mode,
    _slice_v4,
    collate_v4,
)

# Feature columns that encode rhythmic/hand structure (kept unmasked during slice masking)
# Col 2=dt_norm, 3=hand_sign, 9=dur_norm, 11=gap, 37=dt_next, 39=gap_next
_KEEP_TIME_COLS = {2, 3, 9, 11, 37, 39}


class MaskedPianoPretrainHead(nn.Module):
    """Lightweight pretraining-only reconstruction head (discarded during fine-tuning)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pc_head = nn.Linear(d_model, 12)
        self.oct_head = nn.Linear(d_model, 7)
        self.blk_head = nn.Linear(d_model, 1)
        self.k_head = nn.Linear(d_model, 5)
        self.dpos_head = nn.Linear(d_model, 1)

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        hn = self.norm(h)
        return {
            "pc": self.pc_head(hn),
            "oct": self.oct_head(hn),
            "blk": self.blk_head(hn).squeeze(-1),
            "k": self.k_head(hn),
            "dpos": self.dpos_head(hn).squeeze(-1),
        }


class UnlabeledPianoWindowDataset(Dataset):
    """On-the-fly window encoder over compact `pdmx_pretrain_100k.pt` hands."""

    def __init__(
        self,
        hands: list[dict],
        window: int = 256,
        sem_mode: str = "all",
        seed: int = 5001,
    ):
        self.hands = hands
        self.window = int(window)
        self.sem_cols, self.use_voice_edges = _sem_cols_for_mode(sem_mode)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)

    def __len__(self) -> int:
        return len(self.hands)

    def __getitem__(self, idx: int) -> tuple[dict, float, float, float, int]:
        h = self.hands[idx]
        rng = random.Random(self.seed * 1_000_003 + self.epoch * 99991 + idx)
        notes_arr = h["notes"]
        n_tot = len(notes_arr)
        # Random slice window before feature extraction (keep +32 note margin for context features)
        win = self.window
        if n_tot > win + 64:
            st0 = rng.randint(0, n_tot - win - 64)
            en0 = min(n_tot, st0 + win + 64)
            sub_notes = notes_arr[st0:en0]
            sub_sem = h["sem"][st0:en0] if "sem" in h else None
            sub_vids = h["voice_ids"][st0:en0] if "voice_ids" in h else None
        else:
            sub_notes = notes_arr
            sub_sem = h.get("sem")
            sub_vids = h.get("voice_ids")

        ex = {
            "name": h["name"],
            "hand": h["hand"],
            "sec": float(h["sec"]),
            "notes": sub_notes.tolist(),
            "labels": [[0] * len(sub_notes)],
        }
        enc = encode_sequence(ex)
        hu, hv = extract_held_edges(enc["t_sec"], enc["dur_sec"], enc["slice_ids"])
        enc["held_u"] = hu
        enc["held_v"] = hv
        order = enc["order"]
        if self.use_voice_edges and sub_vids is not None and len(sub_vids) == len(order):
            vu_c, vv_c = _rebuild_voice_edges_with_ids(enc, sub_vids[order])
            enc["voice_u"] = vu_c
            enc["voice_v"] = vv_c
        if self.sem_cols:
            if sub_sem is not None and len(sub_sem) == len(order):
                sem_sub = sub_sem[order][:, np.asarray(self.sem_cols, dtype=np.int64)].astype(np.float32)
            else:
                sem_sub = np.zeros((len(order), len(self.sem_cols)), dtype=np.float32)
            enc["x"] = np.concatenate([enc["x"][:, :F_DIM], sem_sub], axis=-1)

        n_enc = len(enc["x"])
        if n_enc > win:
            st = rng.randint(0, n_enc - win)
            enc = _slice_v4(enc, st, st + win)
        return (enc, 1.0, 0.005, 1.0, 0)


def compute_pretrain_loss(
    model: V4FingeringBase,
    mask_head: MaskedPianoPretrainHead,
    batch: dict,
    device: torch.device,
    use_amp: bool,
    *,
    mask_prob: float = 0.18,
    metadata_drop_p: float = 0.30,
    phys_weight: float = 0.35,
    entropy_weight: float = 0.15,
    entropy_floor: float = 0.70,
    keep_mask_vec: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    bx = batch["x"].to(device, non_blocking=True)
    bt = batch["t_sec"].to(device, non_blocking=True)
    bdur = batch["dur_sec"].to(device, non_blocking=True)
    bpos = batch["pos"].to(device, non_blocking=True)
    bmid = batch["midis"].to(device, non_blocking=True)
    bsl = batch["slice_ids"].to(device, non_blocking=True)
    bval = batch["valid"].to(device, non_blocking=True)
    bsid = batch["style_ids"].to(device, non_blocking=True)
    bhs = batch["hand_signs"].to(device, non_blocking=True)
    vb = batch["vb"].to(device, non_blocking=True)
    vu = batch["vu"].to(device, non_blocking=True)
    vv = batch["vv"].to(device, non_blocking=True)
    hb = batch["hb"].to(device, non_blocking=True)
    hu = batch["hu"].to(device, non_blocking=True)
    hv = batch["hv"].to(device, non_blocking=True)
    all_valid = bool(batch.get("all_valid", False))
    lengths_cpu = batch.get("lengths")
    B, T, D_in = bx.shape

    black = bx[:, :, 1].clone()
    hand_role_ids = (bhs < 0).long()

    # Randomly drop metadata channels so pretrained weights work on both MIDI and MusicXML
    bx_in = bx.clone()
    if metadata_drop_p > 0.0 and D_in > F_DIM:
        m_drop = torch.rand(B, 1, 1, device=device) < float(metadata_drop_p)
        bx_in[:, :, F_DIM:] = bx_in[:, :, F_DIM:].masked_fill(m_drop, 0.0)

    # Slice-coherent masking (mask entire onset slices together so chord notes cannot leak each other)
    max_sl = int(bsl.max().item()) + 1
    sl_rand = torch.rand((B, max_sl), device=device) < float(mask_prob)
    note_masked = sl_rand.gather(1, bsl.clamp(0, max_sl - 1)) & bval
    # Keep temporal/hand-sign columns intact; zero pitch/context features on masked slices
    zero_cols = (~keep_mask_vec).view(1, 1, D_in)
    bx_masked = bx_in.masked_fill(note_masked.unsqueeze(-1) & zero_cols, 0.0)

    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
        out = model.forward_v4(
            bx_masked,
            bpos,
            bmid,
            bt,
            bdur,
            bsl,
            bval,
            voice_edges=(vb, vu, vv),
            held_edges=(hb, hu, hv),
            style_ids=bsid,
            hand_role_ids=hand_role_ids,
            lengths=lengths_cpu,
            all_valid=all_valid,
        )
        preds = mask_head(out["h"])

    # 1. Masked slice reconstruction loss (pitch class, octave, black key, chord size k, delta-pos)
    loss_mask = out["crf_logits"].sum() * 0.0
    if note_masked.any():
        m = note_masked
        tgt_pc = (bmid % 12).clamp(0, 11)
        tgt_oct = ((bmid - 21) // 12).clamp(0, 6)
        tgt_blk = (black > 0.5).float()
        # Chord size k in 1..5 -> 0..4 from original x cols 4,5 (chord_above/below / 4)
        k_est = ((bx[:, :, 4] * 4.0).round() + (bx[:, :, 5] * 4.0).round()).long().clamp(0, 4)
        dpos = torch.zeros_like(bpos)
        if T > 1:
            dpos[:, 1:] = ((bpos[:, 1:] - bpos[:, :-1]) / 14.0).clamp(-3.0, 3.0)

        l_pc = F.cross_entropy(preds["pc"][m].float(), tgt_pc[m])
        l_oct = F.cross_entropy(preds["oct"][m].float(), tgt_oct[m])
        l_blk = F.binary_cross_entropy_with_logits(preds["blk"][m].float(), tgt_blk[m])
        l_k = F.cross_entropy(preds["k"][m].float(), k_est[m])
        l_dp = F.smooth_l1_loss(preds["dpos"][m].float(), dpos[m].float())
        loss_mask = l_pc + 0.6 * l_oct + 0.5 * l_blk + 0.4 * l_k + 0.8 * l_dp

    # 2. Unsupervised 3D Atlas v2 Biomechanical Energy Minimization on unmasked valid steps
    loss_phys = out["crf_logits"].sum() * 0.0
    loss_ent = out["crf_logits"].sum() * 0.0
    unm = bval & (~note_masked)
    if phys_weight > 0.0 and model.physics_engine is not None and unm.any():
        crf_f = out["crf_logits"].float()
        if crf_f.shape[-1] == 125:
            p25_logits = torch.logsumexp(crf_f.view(B, T, 5, 5, 5), dim=2).reshape(B, T, 25)
        else:
            p25_logits = crf_f
        p25 = F.softmax(p25_logits, dim=-1)                # (B, T, 25)
        p5 = p25.view(B, T, 5, 5).sum(dim=2).clamp_min(1e-6)  # (B, T, 5)

        with torch.no_grad():
            phi_u = model.physics_engine.compute_unary_physics(bx, black).float()  # (B, T, 5, 11)
            phi_t = model.physics_engine.compute_step_transition_physics(
                bpos, bmid, black, bt, bdur, bsl, bval
            ).float()  # (B, T, 25, 14)
            # Composite biomechanical energy (all >= 0, lower = better physical ergonomics)
            # phi_t (18D): [0]=reach/work, [1]=3D effort, [3]=3D collision/cont, [4]=wrist_dx,
            #              [7]=over_max, [12]=awkward_cross, [13]=same_slice_viol, [14]=held_steal, [17]=ulnar_strain
            e_trans = (
                1.0 * phi_t[..., 0]
                + 1.0 * phi_t[..., 1]
                + 1.8 * phi_t[..., 3]
                + 0.4 * phi_t[..., 4]
                + 2.5 * phi_t[..., 7]
                + 1.5 * phi_t[..., 12]
                + 6.0 * phi_t[..., 13]
                + 3.0 * phi_t[..., 14]
                + 1.0 * phi_t[..., 17]
            )
            # phi_u (8D): [0]=3D single effort, [3]=thumb/pinky black-key, [6]=chord_rank_infeasible
            e_unary = 0.5 * phi_u[..., 0] + 1.2 * phi_u[..., 3] + 4.0 * phi_u[..., 6]

        exp_e = (p25 * e_trans).sum(dim=-1) + (p5 * e_unary).sum(dim=-1)  # (B, T)
        loss_phys = exp_e[unm].mean()

        # Soft entropy floor to prevent single-finger collapse while letting clear passages sharpen
        ent = -(p5 * p5.log()).sum(dim=-1)  # (B, T) in [0, log 5 = 1.609]
        loss_ent = F.relu(float(entropy_floor) - ent)[unm].mean()

    total = loss_mask + float(phys_weight) * loss_phys + float(entropy_weight) * loss_ent
    return total, {
        "mask": float(loss_mask.detach().item()),
        "phys": float(loss_phys.detach().item()),
        "ent": float(loss_ent.detach().item()),
    }


def parse_args() -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pretrain-pt", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--arch", type=str, required=True, choices=["hier_slice_note", "hybrid_conformer", "polygraph_bilstm"])
    cli.add_argument("--d-model", type=int, default=320)
    cli.add_argument("--d-slice", type=int, default=256)
    cli.add_argument("--n-layers", type=int, default=2)
    cli.add_argument("--n-heads", type=int, default=4)
    cli.add_argument("--dropout", type=float, default=0.20)
    cli.add_argument("--drop-path", type=float, default=0.06)
    cli.add_argument("--local-window", type=int, default=96)
    cli.add_argument("--sem-mode", type=str, default="all", choices=["none", "meter_key", "slur_voice", "all"])
    cli.add_argument("--atlas-version", type=str, default="v2", choices=["v1", "v2"])
    cli.add_argument("--use-trigram-physics", action="store_true")
    cli.add_argument("--use-chord-trigram", action="store_true")
    cli.add_argument("--use-wrist-feedback", action="store_true")
    cli.add_argument("--use-hand-frame-gate", action="store_true")
    cli.add_argument("--use-slice-lattice-2nd", action="store_true")
    cli.add_argument("--window", type=int, default=256)
    cli.add_argument("--batch-size", type=int, default=64)
    cli.add_argument("--epochs", type=int, default=4)
    cli.add_argument("--lr", type=float, default=1.2e-3)
    cli.add_argument("--weight-decay", type=float, default=1e-2)
    cli.add_argument("--mask-prob", type=float, default=0.18)
    cli.add_argument("--phys-weight", type=float, default=0.35)
    cli.add_argument("--max-hands", type=int, default=0)
    cli.add_argument("--seed", type=int, default=5001)
    cli.add_argument("--gpu", type=int, default=6)
    cli.add_argument("--num-workers", type=int, default=4)
    return cli.parse_args()


def main() -> None:
    args = parse_args()
    if args.gpu >= 0:
        assert args.gpu in HEALTHY_GPUS, f"GPU {args.gpu} is faulty and strictly forbidden"
    torch.set_num_threads(4)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    pack = torch.load(args.pretrain_pt, map_location="cpu", weights_only=False)
    hands = pack["hands"]
    if args.max_hands > 0:
        hands = hands[: args.max_hands]

    sem_cols, _ = _sem_cols_for_mode(args.sem_mode)
    in_dim = F_DIM + len(sem_cols)

    model = build_v4_model(
        arch=args.arch,
        in_dim=in_dim,
        d_model=args.d_model,
        d_slice=args.d_slice,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
        drop_path=args.drop_path,
        local_window=args.local_window,
        crf_order=2,
        use_physics=True,
        use_style_film=True,
        use_hand_role=True,
        use_wrist_aux=True,
        use_slice_lattice=True,
        use_trigram_physics=args.use_trigram_physics,
        use_chord_trigram=args.use_chord_trigram,
        use_wrist_feedback=args.use_wrist_feedback,
        use_hand_frame_gate=args.use_hand_frame_gate,
        use_slice_lattice_2nd=args.use_slice_lattice_2nd,
        atlas_version=args.atlas_version,
    ).to(device)
    mask_head = MaskedPianoPretrainHead(model.repr_dim).to(device)
    ema = deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    ema_pairs = list(zip(ema.parameters(), model.parameters()))

    keep_mask_vec = torch.zeros(in_dim, dtype=torch.bool, device=device)
    for c in _KEEP_TIME_COLS:
        if c < in_dim:
            keep_mask_vec[c] = True

    ds = UnlabeledPianoWindowDataset(hands, window=args.window, sem_mode=args.sem_mode, seed=args.seed)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_v4,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        drop_last=True,
    )

    all_params = [p for p in list(model.parameters()) + list(mask_head.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(dl))
    warmup_steps = max(1, int(0.08 * total_steps))

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[W2.4 Pretrain {args.arch} d={args.d_model} L={args.n_layers} in={in_dim} params={n_params/1e6:.2f}M "
        f"hfg={args.use_hand_frame_gate} sl2={args.use_slice_lattice_2nd} atlas={args.atlas_version} gpu={args.gpu}] "
        f"hands={len(hands):,} steps/ep={len(dl)} epochs={args.epochs}",
        flush=True,
    )

    t0 = time.time()
    gstep = 0
    for ep in range(1, args.epochs + 1):
        ds.set_epoch(ep)
        model.train()
        mask_head.train()
        acc = {"tot": 0.0, "mask": 0.0, "phys": 0.0, "ent": 0.0}
        n_st = 0
        for batch in dl:
            if gstep < warmup_steps:
                lr_m = (gstep + 1) / float(warmup_steps)
            else:
                prog = min(1.0, (gstep - warmup_steps) / float(max(1, total_steps - warmup_steps)))
                lr_m = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = args.lr * lr_m

            loss, info = compute_pretrain_loss(
                model,
                mask_head,
                batch,
                device,
                use_amp,
                mask_prob=args.mask_prob,
                phys_weight=args.phys_weight,
                keep_mask_vec=keep_mask_vec,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.5)
            opt.step()
            gstep += 1
            with torch.no_grad():
                for pe, pm in ema_pairs:
                    pe.lerp_(pm, 0.02)
            acc["tot"] += float(loss.item())
            for k in ("mask", "phys", "ent"):
                acc[k] += info[k]
            n_st += 1
        print(
            f"  ep{ep:02d}/{args.epochs} ({time.time()-t0:.0f}s) "
            f"loss={acc['tot']/max(1,n_st):.4f} [mask={acc['mask']/max(1,n_st):.4f} "
            f"phys={acc['phys']/max(1,n_st):.4f} ent={acc['ent']/max(1,n_st):.4f}]",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "v4.0_pretrain",
            "config": {
                "arch": args.arch,
                "in_dim": in_dim,
                "sem_mode": args.sem_mode,
                "atlas_version": args.atlas_version,
                "d_model": args.d_model,
                "d_slice": args.d_slice,
                "n_layers": args.n_layers,
                "n_heads": args.n_heads,
                "use_trigram_physics": bool(args.use_trigram_physics),
                "use_chord_trigram": bool(args.use_chord_trigram),
                "use_wrist_feedback": bool(args.use_wrist_feedback),
                "use_hand_frame_gate": bool(args.use_hand_frame_gate),
                "use_slice_lattice_2nd": bool(args.use_slice_lattice_2nd),
            },
            "state_dict": ema.state_dict(),
            "seed": args.seed,
            "pretrain_hands": len(hands),
        },
        args.output,
    )
    print(f"Saved W2.4 pretrained backbone -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
