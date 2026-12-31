"""FP32 partial-label 25-dim & decoupled CRFs, marginals, Viterbi, and pair CE loss."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

try:
    from .crf_np import (
        _logsumexp_np,
        crf_25_marginals_np,
        crf_25_marginals_with_pairs_np,
        crf_25_transition_matrices_np,
        crf_25_viterbi_np,
        crf_125_marginals_np,
        crf_125_transition_matrices_np,
        crf_125_viterbi_np,
        crf_bethe_mi_np,
        crf_marginals_np,
        crf_viterbi_np,
        lift_25_to_125_np,
    )
except ImportError:
    from crf_np import (  # type: ignore[no-redef]
        _logsumexp_np,
        crf_25_marginals_np,
        crf_25_marginals_with_pairs_np,
        crf_25_transition_matrices_np,
        crf_25_viterbi_np,
        crf_125_marginals_np,
        crf_125_transition_matrices_np,
        crf_125_viterbi_np,
        crf_bethe_mi_np,
        crf_marginals_np,
        crf_viterbi_np,
        lift_25_to_125_np,
    )


def partial_crf_25_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    valid_mask: torch.Tensor,
    noise: torch.Tensor | float = 0.003,
    sample_weights: torch.Tensor | None = None,
    all_valid: bool = False,
    return_per_example: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Unified V2.3 partial-label linear-chain CRF NLL in FP32 using parallel tree-reduction.
    logits: (B, T, 25) representing 5x5 transfer factors at each step t (matching v1 sequence.py).
    y: (B, T) int64 in 0..5 (0 = unlabeled)
    valid_mask: (B, T) bool (padded steps become identity matrices)
    noise: float or (B,) tensor for label noise/smoothing on observed labels
    sample_weights: optional (B,) tensor weighting each sequence example
    """
    logits = logits.float()
    B, T, _ = logits.shape

    obs = F.one_hot(y.clamp(0, 5), num_classes=6)[:, :, 1:].float()
    if isinstance(noise, torch.Tensor):
        eps = noise.float().view(B, 1, 1)
    else:
        eps = float(noise)
    unlabeled_or_pad = ((y == 0) | (~valid_mask)).unsqueeze(-1)
    obs = torch.where(unlabeled_or_pad, 1.0, eps + (1.0 - eps) * obs)

    scores = logits - logits.detach().amax(-1, keepdim=True)
    v = scores.exp().reshape(B, T, 5, 5)
    if not all_valid:
        eye = torch.eye(5, device=v.device, dtype=v.dtype).view(1, 1, 5, 5)
        v = torch.where((~valid_mask).unsqueeze(-1).unsqueeze(-1), eye, v)

    v_obs = v * obs.unsqueeze(-2)
    factors = torch.cat([v, v_obs], dim=0)  # (2B, T, 5, 5)
    padded = 1 << max(1, (T - 1).bit_length())
    if padded > T:
        eye = torch.eye(5, device=factors.device, dtype=factors.dtype)
        factors = torch.cat([factors, eye.expand(2 * B, padded - T, 5, 5)], dim=1)

    log_scale = factors.new_zeros(2 * B)
    while factors.shape[1] > 1:
        factors = factors[:, ::2] @ factors[:, 1::2]
        scale = factors.sum((-2, -1)).detach().clamp_min(1e-30)
        log_scale = log_scale + scale.log().sum(1)
        factors = factors / scale[..., None, None]

    final_sum = factors[:, 0].sum((-2, -1)).clamp_min(1e-30)
    total_z, obs_z = (log_scale + final_sum.log()).chunk(2)
    per_ex_loss = total_z - obs_z
    per_ex_cnt = torch.count_nonzero((y > 0) & valid_mask, dim=1).float()
    if return_per_example:
        return per_ex_loss, per_ex_cnt
    if sample_weights is not None:
        w = sample_weights.float().view(B) * (per_ex_cnt > 0).float()
        return (per_ex_loss * w).sum() / (per_ex_cnt * w).sum().clamp_min(1.0)
    denom = per_ex_cnt.sum().clamp_min(1.0)
    return per_ex_loss[per_ex_cnt > 0].sum() / denom


def _partial_crf_125_loss_logspace(
    logits: torch.Tensor,
    y: torch.Tensor,
    valid_mask: torch.Tensor,
    noise: torch.Tensor | float = 0.003,
    sample_weights: torch.Tensor | None = None,
    all_valid: bool = False,
) -> torch.Tensor:
    """Reference serial log-space 2nd-order 125-dim trigram partial-label CRF NLL in FP32."""
    logits = logits.float()
    B, T, _ = logits.shape

    obs = F.one_hot(y.clamp(0, 5), num_classes=6)[:, :, 1:].float()
    if isinstance(noise, torch.Tensor):
        eps = noise.float().view(B, 1, 1)
    else:
        eps = float(noise)
    unlabeled_or_pad = (y == 0) | (~valid_mask)
    log_obs_obs = torch.where(
        unlabeled_or_pad.unsqueeze(-1),
        0.0,
        (eps + (1.0 - eps) * obs).clamp_min(1e-12).log(),
    )
    log_obs_tot = torch.zeros_like(log_obs_obs)

    scores = (logits - logits.detach().amax(dim=-1, keepdim=True)).reshape(B, T, 5, 5, 5)
    s2 = torch.cat([scores, scores], dim=0)
    lo2 = torch.cat([log_obs_tot, log_obs_obs], dim=0)
    val2 = torch.cat([valid_mask, valid_mask], dim=0)

    alpha = torch.logsumexp(s2[:, 0], dim=1) + lo2[:, 0].unsqueeze(1)
    for t in range(1, T):
        cand = alpha.unsqueeze(-1) + s2[:, t]
        nxt = torch.logsumexp(cand, dim=1) + lo2[:, t].unsqueeze(1)
        alpha = nxt if all_valid else torch.where(val2[:, t].view(2 * B, 1, 1), nxt, alpha)

    log_z_both = torch.logsumexp(alpha, dim=(1, 2))
    total_z, obs_z = log_z_both.chunk(2)
    per_ex_loss = total_z - obs_z
    per_ex_cnt = torch.count_nonzero((y > 0) & valid_mask, dim=1).float()
    if sample_weights is not None:
        w = sample_weights.float().view(B) * (per_ex_cnt > 0).float()
        return (per_ex_loss * w).sum() / (per_ex_cnt * w).sum().clamp_min(1.0)
    denom = per_ex_cnt.sum().clamp_min(1.0)
    return per_ex_loss[per_ex_cnt > 0].sum() / denom


def partial_crf_125_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    valid_mask: torch.Tensor,
    noise: torch.Tensor | float = 0.003,
    sample_weights: torch.Tensor | None = None,
    all_valid: bool = False,
    return_per_example: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Exact 2nd-order 125-dim trigram partial-label CRF NLL in FP32 using O(log T)
    parallel 25x25 tree-reduction (zero per-step CUDA syncs).
    logits: (B, T, 125) reshaped as (B, T, 5, 5, 5) indexing [f_{t-2}, f_{t-1}, f_t].
    """
    logits = logits.float()
    B, T, _ = logits.shape

    obs = F.one_hot(y.clamp(0, 5), num_classes=6)[:, :, 1:].float()
    if isinstance(noise, torch.Tensor):
        eps = noise.float().view(B, 1, 1)
    else:
        eps = float(noise)
    unlabeled_or_pad = ((y == 0) | (~valid_mask)).unsqueeze(-1)
    obs_prob = torch.where(unlabeled_or_pad, 1.0, eps + (1.0 - eps) * obs)

    scores = logits - logits.detach().amax(dim=-1, keepdim=True)
    v = scores.exp().reshape(B, T, 5, 5, 5)
    v_obs = v * obs_prob[:, :, None, None, :]
    v2 = torch.cat([v, v_obs], dim=0)  # (2B, T, 5, 5, 5)

    if T == 1:
        log_z_both = v2[:, 0].sum(dim=(1, 2, 3)).clamp_min(1e-30).log()
    else:
        tm = T - 1
        eye25 = torch.eye(25, device=logits.device, dtype=torch.float32)
        M = logits.new_zeros((2 * B, tm, 5, 5, 5, 5))
        b_idx = torch.arange(5, device=logits.device)
        M[:, :, :, b_idx, b_idx, :] = v2[:, 1:]
        M = M.reshape(2 * B, tm, 25, 25)
        if not all_valid:
            val2 = torch.cat([valid_mask[:, 1:], valid_mask[:, 1:]], dim=0)
            M = torch.where(val2[:, :, None, None], M, eye25.view(1, 1, 25, 25))

        padded = 1 << max(0, (tm - 1).bit_length())
        if padded > tm:
            M = torch.cat([M, eye25.expand(2 * B, padded - tm, 25, 25)], dim=1)

        log_scale = logits.new_zeros(2 * B)
        while M.shape[1] > 1:
            M = M[:, ::2] @ M[:, 1::2]
            scale = M.amax(dim=(-2, -1)).detach().clamp_min(1e-30)
            log_scale = log_scale + scale.log().sum(1)
            M = M / scale[..., None, None]

        alpha0 = v2[:, 0].sum(dim=1).reshape(2 * B, 1, 25)
        final = (alpha0 @ M[:, 0]).sum(dim=(-2, -1)).clamp_min(1e-30)
        log_z_both = log_scale + final.log()

    total_z, obs_z = log_z_both.chunk(2)
    per_ex_loss = total_z - obs_z
    per_ex_cnt = torch.count_nonzero((y > 0) & valid_mask, dim=1).float()
    if return_per_example:
        return per_ex_loss, per_ex_cnt
    if sample_weights is not None:
        w = sample_weights.float().view(B) * (per_ex_cnt > 0).float()
        return (per_ex_loss * w).sum() / (per_ex_cnt * w).sum().clamp_min(1.0)
    denom = per_ex_cnt.sum().clamp_min(1.0)
    return per_ex_loss[per_ex_cnt > 0].sum() / denom


def partial_crf_125_bag_loss(
    logits: torch.Tensor,
    y_bag: torch.Tensor,
    bag_k: torch.Tensor,
    valid_mask: torch.Tensor,
    noise: torch.Tensor | float = 0.003,
    sample_weights: torch.Tensor | None = None,
    all_valid: bool = False,
    return_per_example: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Exact multi-reference Bag-CRF loss for 2nd-order 125-dim trigram CRF:
      L_bag(b) = -log( (1 / K_b) * sum_{k=0}^{K_b-1} P(y_bag[b, k] | x_b) )
               = total_z[b] - (logsumexp_k(obs_z[b, k]) - log(K_b))
    Reduces bit-for-bit to `partial_crf_125_loss` when `bag_k[b] == 1`.
    logits: (B, T, 125), y_bag: (B, K_max, T) int64 in 0..5, bag_k: (B,) int64 >= 1.
    """
    logits = logits.float()
    B, T, _ = logits.shape
    device = logits.device

    scores = logits - logits.detach().amax(dim=-1, keepdim=True)
    v = scores.exp().reshape(B, T, 5, 5, 5)

    bk_cpu = bag_k.detach().cpu().tolist()
    ref_b_idx: list[int] = []
    ref_ys: list[torch.Tensor] = []
    for b in range(B):
        kb = max(1, int(bk_cpu[b]))
        for k in range(kb):
            ref_b_idx.append(b)
            ref_ys.append(y_bag[b, k])
    R = len(ref_b_idx)
    ref_b_t = torch.tensor(ref_b_idx, dtype=torch.long, device=device)
    y_flat = torch.stack(ref_ys, dim=0)  # (R, T)
    val_flat = valid_mask[ref_b_t]       # (R, T)

    obs = F.one_hot(y_flat.clamp(0, 5), num_classes=6)[:, :, 1:].float()
    if isinstance(noise, torch.Tensor):
        eps = noise.float().view(B)[ref_b_t].view(R, 1, 1)
    else:
        eps = float(noise)
    unlabeled_or_pad = ((y_flat == 0) | (~val_flat)).unsqueeze(-1)
    obs_prob = torch.where(unlabeled_or_pad, 1.0, eps + (1.0 - eps) * obs)

    v_obs = v[ref_b_t] * obs_prob[:, :, None, None, :]
    v_all = torch.cat([v, v_obs], dim=0)  # (B + R, T, 5, 5, 5)
    S = B + R

    if T == 1:
        log_z_all = v_all[:, 0].sum(dim=(1, 2, 3)).clamp_min(1e-30).log()
    else:
        tm = T - 1
        eye25 = torch.eye(25, device=device, dtype=torch.float32)
        M = logits.new_zeros((S, tm, 5, 5, 5, 5))
        b_idx = torch.arange(5, device=device)
        M[:, :, :, b_idx, b_idx, :] = v_all[:, 1:]
        M = M.reshape(S, tm, 25, 25)
        if not all_valid:
            val_all = torch.cat([valid_mask[:, 1:], val_flat[:, 1:]], dim=0)
            M = torch.where(val_all[:, :, None, None], M, eye25.view(1, 1, 25, 25))

        padded = 1 << max(0, (tm - 1).bit_length())
        if padded > tm:
            M = torch.cat([M, eye25.expand(S, padded - tm, 25, 25)], dim=1)

        log_scale = logits.new_zeros(S)
        while M.shape[1] > 1:
            M = M[:, ::2] @ M[:, 1::2]
            scale = M.amax(dim=(-2, -1)).detach().clamp_min(1e-30)
            log_scale = log_scale + scale.log().sum(1)
            M = M / scale[..., None, None]

        alpha0 = v_all[:, 0].sum(dim=1).reshape(S, 1, 25)
        final = (alpha0 @ M[:, 0]).sum(dim=(-2, -1)).clamp_min(1e-30)
        log_z_all = log_scale + final.log()

    total_z = log_z_all[:B]
    obs_z_flat = log_z_all[B:]
    ref_cnt_flat = torch.count_nonzero((y_flat > 0) & val_flat, dim=1).float()

    per_ex_loss = logits.new_zeros(B)
    per_ex_cnt = logits.new_zeros(B)
    cur = 0
    for b in range(B):
        kb = max(1, int(bk_cpu[b]))
        oz_b = obs_z_flat[cur : cur + kb]
        cnt_b = ref_cnt_flat[cur : cur + kb]
        cur += kb
        if kb == 1:
            per_ex_loss[b] = total_z[b] - oz_b[0]
            per_ex_cnt[b] = cnt_b[0]
        else:
            active_k = cnt_b > 0
            if active_k.any():
                oz_act = oz_b[active_k]
                k_eff = float(active_k.sum().item())
                per_ex_loss[b] = total_z[b] - (torch.logsumexp(oz_act, dim=0) - float(np.log(k_eff)))
                per_ex_cnt[b] = cnt_b[active_k].mean()
            else:
                per_ex_loss[b] = total_z[b] * 0.0
                per_ex_cnt[b] = 0.0

    if return_per_example:
        return per_ex_loss, per_ex_cnt
    if sample_weights is not None:
        w = sample_weights.float().view(B) * (per_ex_cnt > 0).float()
        return (per_ex_loss * w).sum() / (per_ex_cnt * w).sum().clamp_min(1.0)
    denom = per_ex_cnt.sum().clamp_min(1.0)
    return per_ex_loss[per_ex_cnt > 0].sum() / denom


def partial_crf_loss(
    unary: torch.Tensor,
    trans: torch.Tensor,
    y: torch.Tensor,
    valid_mask: torch.Tensor,
    noise: torch.Tensor | float = 0.002,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decoupled (unary + trans) partial-label CRF loss retained for reference/tests."""
    unary = unary.float()
    trans = trans.float()
    B, T, _ = unary.shape

    obs = F.one_hot(y.clamp(0, 5), num_classes=6)[:, :, 1:].float()
    if isinstance(noise, torch.Tensor):
        eps = noise.float().view(B, 1, 1)
    else:
        eps = float(noise)
    obs = torch.where(((y == 0) | (~valid_mask)).unsqueeze(-1), 1.0, eps + (1.0 - eps) * obs)
    unary = unary * valid_mask.unsqueeze(-1).float()

    step0 = unary[:, 0, :].unsqueeze(1).expand(B, 5, 5)
    rest = trans + unary[:, 1:, None, :]
    pad_step = torch.cat(
        [torch.zeros((B, 1), dtype=torch.bool, device=unary.device), ~valid_mask[:, 1:]],
        dim=1,
    )

    log_scores_all = torch.cat([step0.unsqueeze(1), rest], dim=1)
    m_max = log_scores_all.detach().amax((-2, -1), keepdim=True)
    v = (log_scores_all - m_max).exp()
    if pad_step.any():
        eye = torch.eye(5, device=v.device, dtype=v.dtype).view(1, 1, 5, 5)
        v = torch.where(pad_step.unsqueeze(-1).unsqueeze(-1), eye, v)

    v = torch.cat([v[:, :1] * 0.2, v[:, 1:]], dim=1)
    v_obs = v * obs.unsqueeze(-2)

    factors = torch.cat([v, v_obs], dim=0)
    padded = 1 << max(1, (T - 1).bit_length())
    if padded > T:
        eye = torch.eye(5, device=factors.device, dtype=factors.dtype)
        factors = torch.cat([factors, eye.expand(2 * B, padded - T, 5, 5)], dim=1)

    log_scale = factors.new_zeros(2 * B)
    while factors.shape[1] > 1:
        factors = factors[:, ::2] @ factors[:, 1::2]
        scale = factors.sum((-2, -1)).clamp_min(1e-30)
        log_scale = log_scale + scale.log().sum(1)
        factors = factors / scale[..., None, None]

    final_sum = factors[:, 0].sum((-2, -1)).clamp_min(1e-30)
    log_z_both = log_scale + final_sum.log()
    total_z, obs_z = log_z_both.chunk(2)
    per_ex_loss = total_z - obs_z
    per_ex_cnt = torch.count_nonzero((y > 0) & valid_mask, dim=1).float()
    if sample_weights is not None:
        w = sample_weights.float().view(B) * (per_ex_cnt > 0).float()
        return (per_ex_loss * w).sum() / (per_ex_cnt * w).sum().clamp_min(1.0)
    denom = per_ex_cnt.sum().clamp_min(1.0)
    return per_ex_loss[per_ex_cnt > 0].sum() / denom


def pair_ce_loss(
    pair_logits: torch.Tensor,
    y_u: torch.Tensor,
    y_v: torch.Tensor,
    label_smoothing: float = 0.01,
) -> torch.Tensor:
    mask = (y_u > 0) & (y_v > 0)
    if not mask.any():
        return pair_logits.sum() * 0.0
    target = (y_u[mask] - 1) * 5 + (y_v[mask] - 1)
    return F.cross_entropy(pair_logits[mask], target, label_smoothing=label_smoothing)
