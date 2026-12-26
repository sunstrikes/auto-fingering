"""Exact 10-State Monotonic Slice-Level Chord-Lattice Partial-Label CRF (PyTorch GPU + NumPy inference).

Every single-hand onset slice of size k in {1, 2, 3, 4, 5} has at most C(5, k) <= 10
strictly monotonic valid finger assignments:
  k=1 -> 5, k=2 -> 10, k=3 -> 10, k=4 -> 5, k=5 -> 1.

This module computes:
  1. Exact O(log M) parallel 10x10 tree-reduction partial-label CRF NLL over onset slices,
     coupling note unaries + intra-chord pairwise potentials + cross-slice voice-leading &
     held-overlap potentials end-to-end into the backbone without detaching.
  2. Exact FP64 NumPy forward-backward marginals & Viterbi decoding over the 10-state chord
     lattice, guaranteeing 0 duplicate/non-monotonic chord violations natively.
"""

from __future__ import annotations

import itertools

import numpy as np
import torch
from torch.nn import functional as F

MAX_CHORD_K = 5
MAX_STATES = 10

# Canonical strictly monotonic tuples (0-indexed fingers 0..4) for k=1..5
SLICE_TUPLES: dict[int, list[tuple[int, ...]]] = {
    k: list(itertools.combinations(range(5), k)) for k in range(1, MAX_CHORD_K + 1)
}
# Padded lookup array (6, 10, 5): finger index (0..4) for [k, state_c, note_pos_in_slice], -1 if unused
SLICE_TUPLES_NP = np.full((MAX_CHORD_K + 1, MAX_STATES, MAX_CHORD_K), -1, dtype=np.int64)
SLICE_N_STATES_NP = np.zeros(MAX_CHORD_K + 1, dtype=np.int64)
for _k, _tups in SLICE_TUPLES.items():
    SLICE_N_STATES_NP[_k] = len(_tups)
    for _c, _tup in enumerate(_tups):
        for _a, _f in enumerate(_tup):
            SLICE_TUPLES_NP[_k, _c, _a] = _f

# Precompute pairwise index tables for intra-chord pairs: for each k=2..5, list of (a, b) with a < b
INTRA_PAIR_LIST: dict[int, list[tuple[int, int]]] = {
    k: [(a, b) for a in range(k) for b in range(a + 1, k)] for k in range(2, MAX_CHORD_K + 1)
}


def build_slice_lattice_tensors(
    unary_logits: torch.Tensor,
    slice_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    y: torch.Tensor,
    intra_edge_scores: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    voice_edge_scores: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    held_edge_scores: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Assemble batched slice-level 10-state emit `(B, M, 10)`, trans `(B, M-1, 10, 10)`, and masks.

    `*_edge_scores` tuples are `(eb, eu, ev, scores_25)` where `scores_25` is `(E, 25)` reshaped `(E, 5, 5)`.
    Handles sequences with rare `k > 5` slices gracefully by falling back to a single dummy valid state
    so batching never crashes.
    """
    device = unary_logits.device
    B, T, _ = unary_logits.shape
    tuples_t = torch.from_numpy(SLICE_TUPLES_NP).to(device)  # (6, 10, 5)

    # Map each note (b, t) -> local slice index s in [0..M_b-1] and rank r in [0..k_s-1]
    # Note: slice_ids are monotonic non-decreasing per sample
    is_new = torch.zeros((B, T), dtype=torch.bool, device=device)
    is_new[:, 0] = valid_mask[:, 0]
    if T > 1:
        is_new[:, 1:] = valid_mask[:, 1:] & (slice_ids[:, 1:] != slice_ids[:, :-1])
    sl_idx = (is_new.long().cumsum(dim=1) - 1).clamp_min(0)  # (B, T)
    sl_counts_per_b = is_new.long().sum(dim=1).clamp_min(1)  # (B,)
    M = int(sl_counts_per_b.max().item())

    # Count notes per slice (B, M) and note's rank within its slice (B, T)
    sl_k = torch.zeros((B, M), dtype=torch.long, device=device)
    sl_k.scatter_add_(1, sl_idx, valid_mask.long())

    # Compute start offset of each slice to get rank_in_slice = t - sl_start[b, sl_idx[b, t]]
    sl_end_cum = sl_k.cumsum(dim=1)
    sl_start = sl_end_cum - sl_k
    t_arange = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    rank_in_sl = (t_arange - sl_start.gather(1, sl_idx)).clamp(0, MAX_CHORD_K - 1)  # (B, T)

    sl_valid = torch.arange(M, device=device).unsqueeze(0) < sl_counts_per_b.unsqueeze(1)  # (B, M)
    sl_k_safe = sl_k.clamp(0, MAX_CHORD_K)
    # Valid states mask per slice (B, M, 10)
    n_st_tbl = torch.from_numpy(SLICE_N_STATES_NP).to(device)  # (6,)
    n_st = n_st_tbl[sl_k_safe]  # (B, M)
    c_arange = torch.arange(MAX_STATES, device=device).view(1, 1, MAX_STATES)
    state_valid = sl_valid.unsqueeze(-1) & (c_arange < n_st.unsqueeze(-1)) & (sl_k.unsqueeze(-1) <= MAX_CHORD_K)
    # For rare slices with k > 5 (overflow), keep state 0 valid as pass-through identity
    overflow_sl = sl_valid & (sl_k > MAX_CHORD_K)
    if overflow_sl.any():
        state_valid[:, :, 0] = state_valid[:, :, 0] | overflow_sl

    # 1. Accumulate unary scores into emit (B, M, 10)
    emit = unary_logits.new_zeros((B, M, MAX_STATES), dtype=torch.float32)
    # For every note (b, t), look up the finger assigned to it in each state c=0..9:
    note_k = sl_k.gather(1, sl_idx).clamp(0, MAX_CHORD_K)  # (B, T)
    note_ok = valid_mask & (sl_k.gather(1, sl_idx) <= MAX_CHORD_K)
    # finger_map[b, t, c] in {-1, 0..4}
    finger_map = tuples_t[note_k, :, rank_in_sl]  # (B, T, 10)
    f_clamped = finger_map.clamp_min(0)
    note_u_for_c = unary_logits.float().gather(2, f_clamped)  # (B, T, 10)
    note_u_for_c = note_u_for_c * (note_ok.unsqueeze(-1) & (finger_map >= 0)).float()

    emit.scatter_add_(1, sl_idx.unsqueeze(-1).expand(B, T, MAX_STATES), note_u_for_c)

    # 2. Add intra-chord pairwise scores into emit (B, M, 10)
    if intra_edge_scores is not None:
        eb, eu, ev, sc25 = intra_edge_scores
        if len(eb) > 0:
            su = sl_idx[eb, eu]
            ku = sl_k[eb, su]
            ok_e = ku <= MAX_CHORD_K
            if ok_e.any():
                eb_o, eu_o, ev_o, su_o = eb[ok_e], eu[ok_e], ev[ok_e], su[ok_e]
                sc_o = sc25[ok_e].float().view(-1, 5, 5)
                fu = finger_map[eb_o, eu_o]  # (Eo, 10)
                fv = finger_map[eb_o, ev_o]  # (Eo, 10)
                vm = (fu >= 0) & (fv >= 0)
                pair_sc = sc_o[
                    torch.arange(len(eb_o), device=device).unsqueeze(1),
                    fu.clamp_min(0),
                    fv.clamp_min(0),
                ] * vm.float()  # (Eo, 10)
                flat_emit = emit.view(B * M, MAX_STATES)
                flat_emit.index_add_(0, eb_o * M + su_o, pair_sc)

    # 3. Accumulate adjacent-slice (s -> s+1) transition scores into trans (B, M-1, 10, 10)
    trans = unary_logits.new_zeros((B, max(1, M - 1), MAX_STATES, MAX_STATES), dtype=torch.float32)
    if M > 1:
        flat_trans = trans.view(B * (M - 1), MAX_STATES, MAX_STATES)
        for edge_pack in (voice_edge_scores, held_edge_scores):
            if edge_pack is None:
                continue
            eb, eu, ev, sc25 = edge_pack
            if len(eb) == 0:
                continue
            su = sl_idx[eb, eu]
            sv = sl_idx[eb, ev]
            # Only adjacent slice transitions (sv == su + 1) enter the 1st-order slice lattice directly
            adj = (sv == su + 1) & (sl_k[eb, su] <= MAX_CHORD_K) & (sl_k[eb, sv] <= MAX_CHORD_K)
            if not adj.any():
                continue
            eb_a, eu_a, ev_a, su_a = eb[adj], eu[adj], ev[adj], su[adj]
            sc_a = sc25[adj].float().view(-1, 5, 5)  # (Ea, 5, 5)
            fu = finger_map[eb_a, eu_a]  # (Ea, 10) -> states of slice su
            fv = finger_map[eb_a, ev_a]  # (Ea, 10) -> states of slice sv=su+1
            vm = (fu >= 0).unsqueeze(2) & (fv >= 0).unsqueeze(1)  # (Ea, 10, 10)
            # Gather sc_a[e, fu[e, c1], fv[e, c2]]
            e_idx = torch.arange(len(eb_a), device=device).view(-1, 1, 1)
            edge_mat = sc_a[e_idx, fu.clamp_min(0).unsqueeze(2), fv.clamp_min(0).unsqueeze(1)] * vm.float()
            flat_trans.index_add_(0, eb_a * (M - 1) + su_a, edge_mat)

    # 4. Compute exact partial-label observation compatibility mask per slice (B, M, 10)
    # A slice state c is consistent with labels y if EVERY labeled note in that slice matches finger_map[b,t,c] == y[b,t]-1
    note_labeled = note_ok & (y > 0)
    mismatch = note_labeled.unsqueeze(-1) & (finger_map != (y - 1).unsqueeze(-1))  # (B, T, 10)
    sl_mismatch = torch.zeros((B, M, MAX_STATES), dtype=torch.long, device=device)
    sl_mismatch.scatter_add_(1, sl_idx.unsqueeze(-1).expand(B, T, MAX_STATES), mismatch.long())
    sl_has_label = torch.zeros((B, M), dtype=torch.long, device=device)
    sl_has_label.scatter_add_(1, sl_idx, note_labeled.long())
    sl_obs_match = state_valid & (sl_mismatch == 0)
    # Guard against rare inconsistent ground-truth chords (e.g. non-monotonic GT): treat slice as unobserved if 0 states match
    has_any_match = sl_obs_match.any(dim=-1)  # (B, M)
    effective_obs_slice = (sl_has_label > 0) & has_any_match & (sl_k <= MAX_CHORD_K)

    return {
        "emit": emit,
        "trans": trans,
        "state_valid": state_valid,
        "sl_valid": sl_valid,
        "sl_obs_match": sl_obs_match,
        "effective_obs_slice": effective_obs_slice,
        "sl_has_label": sl_has_label,
        "M": M,
    }


def partial_slice_lattice_crf_loss(
    unary_logits: torch.Tensor,
    slice_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    y: torch.Tensor,
    noise: torch.Tensor | float = 0.005,
    sample_weights: torch.Tensor | None = None,
    intra_edge_scores: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    voice_edge_scores: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    held_edge_scores: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact O(log M) parallel 10x10 tree-reduction partial-label CRF loss over onset-slice chord lattice."""
    lat = build_slice_lattice_tensors(
        unary_logits,
        slice_ids,
        valid_mask,
        y,
        intra_edge_scores=intra_edge_scores,
        voice_edge_scores=voice_edge_scores,
        held_edge_scores=held_edge_scores,
    )
    emit = lat["emit"]                          # (B, M, 10)
    trans = lat["trans"]                        # (B, max(1,M-1), 10, 10)
    state_valid = lat["state_valid"]            # (B, M, 10)
    sl_valid = lat["sl_valid"]                  # (B, M)
    sl_obs_match = lat["sl_obs_match"]          # (B, M, 10)
    eff_obs = lat["effective_obs_slice"]        # (B, M)
    sl_has_label = lat["sl_has_label"]          # (B, M)
    M = lat["M"]
    B = emit.shape[0]
    device = emit.device

    if isinstance(noise, torch.Tensor):
        eps = noise.float().view(B, 1, 1)
    else:
        eps = float(noise)

    # Mask invalid states cleanly before exponentiation
    emit_masked = emit.masked_fill(~state_valid, -1e4)
    # Build per-slice observation probability multiplier (1.0 on unlabeled slices; eps + (1-eps)*match on labeled)
    obs_prob = torch.where(
        eff_obs.unsqueeze(-1),
        eps + (1.0 - eps) * sl_obs_match.float(),
        torch.ones_like(emit),
    ) * state_valid.float()

    # Step 0 vector (2B, 10)
    e0 = emit_masked[:, 0]
    e0_max = e0.detach().amax(dim=-1, keepdim=True)
    v0 = (e0 - e0_max).exp() * state_valid[:, 0].float()
    v0_obs = v0 * obs_prob[:, 0]
    alpha0 = torch.cat([v0, v0_obs], dim=0)  # (2B, 10)

    if M == 1:
        log_z_both = alpha0.sum(dim=-1).clamp_min(1e-30).log()
    else:
        # Transition factor matrices for steps s=1..M-1: score(c_prev, c_curr) = trans[s-1, c_prev, c_curr] + emit[s, c_curr]
        step_scores = trans[:, : M - 1] + emit_masked[:, 1:].unsqueeze(2)  # (B, M-1, 10, 10)
        step_valid_pair = state_valid[:, :-1].unsqueeze(3) & state_valid[:, 1:].unsqueeze(2)
        step_scores = step_scores.masked_fill(~step_valid_pair, -1e4)
        s_max = step_scores.detach().amax(dim=(-2, -1), keepdim=True)
        W = (step_scores - s_max).exp() * step_valid_pair.float()  # (B, M-1, 10, 10)
        W_obs = W * obs_prob[:, 1:].unsqueeze(2)
        F_mat = torch.cat([W, W_obs], dim=0)  # (2B, M-1, 10, 10)

        # Pad invalid slice steps with identity matrix
        eye10 = torch.eye(MAX_STATES, device=device, dtype=torch.float32)
        sl_v2 = torch.cat([sl_valid[:, 1:], sl_valid[:, 1:]], dim=0)  # (2B, M-1)
        F_mat = torch.where(sl_v2[:, :, None, None], F_mat, eye10.view(1, 1, MAX_STATES, MAX_STATES))

        tm = M - 1
        padded = 1 << max(0, (tm - 1).bit_length())
        if padded > tm:
            F_mat = torch.cat([F_mat, eye10.expand(2 * B, padded - tm, MAX_STATES, MAX_STATES)], dim=1)

        log_scale = emit.new_zeros(2 * B)
        while F_mat.shape[1] > 1:
            F_mat = F_mat[:, ::2] @ F_mat[:, 1::2]
            sc = F_mat.amax(dim=(-2, -1)).detach().clamp_min(1e-30)
            log_scale = log_scale + sc.log().sum(1)
            F_mat = F_mat / sc[..., None, None]

        final = (alpha0.unsqueeze(1) @ F_mat[:, 0]).sum(dim=(-2, -1)).clamp_min(1e-30)
        log_z_both = log_scale + final.log()

    total_z, obs_z = log_z_both.chunk(2)
    per_ex_loss = (total_z - obs_z).clamp_min(0.0)
    per_ex_cnt = (sl_has_label * eff_obs.long()).sum(dim=1).float()
    if sample_weights is not None:
        w = sample_weights.float().view(B) * (per_ex_cnt > 0).float()
        return (per_ex_loss * w).sum() / (per_ex_cnt * w).sum().clamp_min(1.0)
    denom = per_ex_cnt.sum().clamp_min(1.0)
    return per_ex_loss[per_ex_cnt > 0].sum() / denom


def decode_slice_lattice_np(
    unary_logits: np.ndarray,
    slice_starts: np.ndarray,
    slice_ends: np.ndarray,
    intra_u: np.ndarray,
    intra_v: np.ndarray,
    intra_scores: np.ndarray,
    voice_u: np.ndarray,
    voice_v: np.ndarray,
    voice_scores: np.ndarray,
    held_u: np.ndarray | None = None,
    held_v: np.ndarray | None = None,
    held_scores: np.ndarray | None = None,
    anchors: np.ndarray | None = None,
    obs_noise: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact FP64 forward-backward note marginals & Viterbi path over the 10-state chord lattice.

    Guarantees 0 duplicate or non-monotonic chord fingers on all slices with k <= 5.
    Returns `(note_marg_log_probs [N, 5], viterbi_fingers [N] in 1..5)`.
    """
    n = len(unary_logits)
    m = len(slice_starts)
    if n == 0 or m == 0:
        return np.zeros((0, 5), dtype=np.float32), np.zeros(0, dtype=np.int64)

    u = unary_logits.astype(np.float64).copy()
    if anchors is not None:
        pen = float(np.log(max(1e-12, obs_noise)))
        for t, a in enumerate(anchors):
            if 1 <= a <= 5:
                mask = np.arange(5) != (int(a) - 1)
                u[t, mask] += pen

    # Map note -> (slice_idx, rank)
    note_sl = np.zeros(n, dtype=np.int64)
    note_rk = np.zeros(n, dtype=np.int64)
    sl_k = slice_ends - slice_starts
    for s in range(m):
        st, en = int(slice_starts[s]), int(slice_ends[s])
        note_sl[st:en] = s
        note_rk[st:en] = np.arange(en - st)

    # Pre-index intra and adjacent-slice edges
    intra_by_sl: list[list[tuple[int, int, np.ndarray]]] = [[] for _ in range(m)]
    for i in range(len(intra_u)):
        a, b = int(intra_u[i]), int(intra_v[i])
        s = int(note_sl[a])
        intra_by_sl[s].append((int(note_rk[a]), int(note_rk[b]), intra_scores[i].astype(np.float64).reshape(5, 5)))

    adj_by_sl: list[list[tuple[int, int, np.ndarray]]] = [[] for _ in range(max(0, m - 1))]
    for eu_arr, ev_arr, sc_arr in (
        (voice_u, voice_v, voice_scores),
        (held_u, held_v, held_scores),
    ):
        if eu_arr is None or len(eu_arr) == 0:
            continue
        for i in range(len(eu_arr)):
            a, b = int(eu_arr[i]), int(ev_arr[i])
            sa, sb = int(note_sl[a]), int(note_sl[b])
            if sb == sa + 1:
                adj_by_sl[sa].append((int(note_rk[a]), int(note_rk[b]), sc_arr[i].astype(np.float64).reshape(5, 5)))

    # Emit scores per slice
    emit_list: list[np.ndarray] = []
    tups_list: list[list[tuple[int, ...]]] = []
    for s in range(m):
        st, en = int(slice_starts[s]), int(slice_ends[s])
        k = en - st
        if k <= MAX_CHORD_K:
            tups = SLICE_TUPLES[k]
            tups_list.append(tups)
            e = np.zeros(len(tups), dtype=np.float64)
            for c, tup in enumerate(tups):
                val = 0.0
                for rk, f in enumerate(tup):
                    val += u[st + rk, f]
                for ra, rb, mat in intra_by_sl[s]:
                    val += mat[tup[ra], tup[rb]]
                e[c] = val
            emit_list.append(e)
        else:
            # Overflow chord (k > 5): single greedy state
            tups_list.append([tuple(int(u[st + rk].argmax()) for rk in range(k))])
            emit_list.append(np.zeros(1, dtype=np.float64))

    # Transition matrices per adjacent slice pair
    trans_list: list[np.ndarray] = []
    for s in range(m - 1):
        t0, t1 = tups_list[s], tups_list[s + 1]
        mat_tr = np.zeros((len(t0), len(t1)), dtype=np.float64)
        for ra, rb, mat in adj_by_sl[s]:
            for c0, tup0 in enumerate(t0):
                fa = tup0[ra]
                for c1, tup1 in enumerate(t1):
                    mat_tr[c0, c1] += mat[fa, tup1[rb]]
        trans_list.append(mat_tr)

    # Forward-backward in log space (FP64, m slices <= ~3000, tiny <=10x10 matrices -> <2ms)
    def _lse(arr: np.ndarray, axis: int) -> np.ndarray:
        mx = np.max(arr, axis=axis, keepdims=True)
        res = mx + np.log(np.sum(np.exp(arr - mx), axis=axis, keepdims=True))
        return np.squeeze(res, axis=axis)

    alpha: list[np.ndarray] = [emit_list[0] - np.max(emit_list[0])]
    for s in range(1, m):
        cand = alpha[s - 1][:, None] + trans_list[s - 1] + emit_list[s][None, :]
        a = _lse(cand, axis=0)
        alpha.append(a - np.max(a))

    beta: list[np.ndarray] = [np.zeros_like(emit_list[s]) for s in range(m)]
    for s in range(m - 2, -1, -1):
        cand = trans_list[s] + emit_list[s + 1][None, :] + beta[s + 1][None, :]
        b = _lse(cand, axis=1)
        beta[s] = b - np.max(b)

    note_probs = np.zeros((n, 5), dtype=np.float64)
    for s in range(m):
        st, en = int(slice_starts[s]), int(slice_ends[s])
        lp = alpha[s] + beta[s]
        lp -= float(_lse(lp, axis=0))
        p_sl = np.exp(lp)
        tups = tups_list[s]
        if en - st <= MAX_CHORD_K:
            for c, tup in enumerate(tups):
                pc = p_sl[c]
                for rk, f in enumerate(tup):
                    note_probs[st + rk, f] += pc
        else:
            # Overflow fallback: softmax of unary
            for rk in range(en - st):
                lu = u[st + rk] - np.max(u[st + rk])
                pu = np.exp(lu)
                note_probs[st + rk] = pu / np.sum(pu)

    note_probs = np.maximum(1e-12, note_probs)
    note_probs /= note_probs.sum(axis=1, keepdims=True)

    # Exact Viterbi over chord lattice
    dp = emit_list[0].copy()
    bps: list[np.ndarray] = []
    for s in range(1, m):
        cand = dp[:, None] + trans_list[s - 1] + emit_list[s][None, :]
        bp = cand.argmax(axis=0)
        bps.append(bp)
        dp = cand[bp, np.arange(len(emit_list[s]))]

    chosen_states = [0] * m
    chosen_states[-1] = int(dp.argmax())
    for s in range(m - 1, 0, -1):
        chosen_states[s - 1] = int(bps[s - 1][chosen_states[s]])

    vit_path = np.zeros(n, dtype=np.int64)
    for s in range(m):
        st, en = int(slice_starts[s]), int(slice_ends[s])
        tup = tups_list[s][chosen_states[s]]
        for rk, f in enumerate(tup):
            vit_path[st + rk] = f + 1

    return np.log(note_probs).astype(np.float32), vit_path
