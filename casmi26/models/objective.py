"""Differentiable comparison and the objective for candidate-list fine-tuning."""

import math

import torch
import torch.nn.functional as F


def coalesced_spectral_sim(pred_it, pred_mz, pred_ok, obs_mz, obs_it, obs_pmz, return_fp=False):
    """Exact 5-mDa coalesced multi-scale spectral similarity (Cauchy-Schwarz <= 1.0, fully vectorized over batch B).

    pred_it: (B, K, 20) float32 >= 0
    pred_mz: (B, K, 20) float64
    pred_ok: (B, K, 20) bool
    obs_mz:  (B, P) float64
    obs_it:  (B, P) float32
    obs_pmz: (B,) float64
    Returns:
      sim:      (B,) float32 composite similarity in [0, 1]
      cos_sq:   (B,) float32 sqrt-intensity cosine
      cos_ss:   (B,) float32 Stein-Scott (mz^0.5 * it^0.5) cosine
      js_sim:   (B,) float32 1 - JS_div(p_pred, p_obs) / ln 2
      valid_b:  (B,) bool (whether spectrum has >= 1 observed fragment peak & >= 1 active pred peak)
    """
    dev = pred_it.device
    B = pred_it.shape[0]
    STRIDE = 10000.0  # cleanly separates spectra in shifted m/z space

    # Filter observed fragment peaks to [40.0, pmz - 1.5)
    o_ok = (obs_it > 0) & (obs_mz >= 40.0) & (obs_mz < (obs_pmz - 1.5)[:, None])
    has_obs = o_ok.any(1)
    has_pred = pred_ok.reshape(B, -1).any(1)
    valid_b = has_obs & has_pred

    # Flatten & shift observed peaks (ensure ascending within each spectrum)
    o_b, o_p = o_ok.nonzero(as_tuple=True)
    if len(o_b) == 0:
        z = torch.zeros(B, device=dev)
        vb0 = torch.zeros(B, dtype=torch.bool, device=dev)
        return (z, z, z, z, vb0, z) if return_fp else (z, z, z, z, vb0)
    o_mz_raw = obs_mz[o_b, o_p]
    o_it_raw = obs_it[o_b, o_p].float()
    # Normalize observed intensities per spectrum by max (base peak = 1)
    o_max = (
        torch.zeros(B, device=dev)
        .scatter_reduce_(0, o_b, o_it_raw, reduce="amax", include_self=False)
        .clamp(min=1e-8)
    )
    o_it_raw = o_it_raw / o_max[o_b]
    o_key = o_b.double() * STRIDE + o_mz_raw
    o_ord = torch.argsort(o_key)
    o_key = o_key[o_ord]
    o_b = o_b[o_ord]
    o_mz = o_mz_raw[o_ord]
    o_it = o_it_raw[o_ord]
    N_o = len(o_key)
    o_tol = torch.clamp(15e-6 * o_mz, min=0.005)

    # Flatten & coalesce predicted peaks within 5 mDa per spectrum
    p_flat_ok = pred_ok.reshape(B, -1)
    p_b, p_idx = p_flat_ok.nonzero(as_tuple=True)
    if len(p_b) == 0:
        z = torch.zeros(B, device=dev)
        vb0 = torch.zeros(B, dtype=torch.bool, device=dev)
        return (z, z, z, z, vb0, z) if return_fp else (z, z, z, z, vb0)
    p_mz_raw = pred_mz.reshape(B, -1)[p_b, p_idx]
    p_it_raw = pred_it.reshape(B, -1)[p_b, p_idx]
    p_key = p_b.double() * STRIDE + p_mz_raw
    p_ord = torch.argsort(p_key)
    p_key_s = p_key[p_ord]
    p_b_s = p_b[p_ord]
    p_mz_s = p_mz_raw[p_ord]
    p_it_s = p_it_raw[p_ord]

    # Single-linkage 5 mDa grouping (gaps > 0.005 start a new cluster; cross-spectrum gaps are >= 8000 >> 0.005)
    is_new = torch.ones(len(p_key_s), dtype=torch.bool, device=dev)
    if len(p_key_s) > 1:
        is_new[1:] = (p_key_s[1:] - p_key_s[:-1]) > 0.005
    cid = is_new.cumsum(0) - 1
    U = int(cid[-1].item()) + 1

    u_it = torch.zeros(U, dtype=torch.float32, device=dev).scatter_add_(0, cid, p_it_s)
    u_cnt = torch.zeros(U, dtype=torch.float64, device=dev).scatter_add_(
        0, cid, torch.ones_like(p_mz_s)
    )
    u_mz = torch.zeros(U, dtype=torch.float64, device=dev).scatter_add_(0, cid, p_mz_s) / u_cnt
    u_key = torch.zeros(U, dtype=torch.float64, device=dev).scatter_add_(0, cid, p_key_s) / u_cnt
    # Spectrum index of each cluster (constant inside cluster)
    u_b = torch.empty(U, dtype=torch.long, device=dev)
    u_b[cid] = p_b_s

    # Match each coalesced predicted peak u to its nearest observed peak in the same spectrum via searchsorted
    pos = torch.searchsorted(o_key, u_key)
    pos_r = pos.clamp(max=N_o - 1)
    pos_l = (pos - 1).clamp(min=0)
    err_r = (o_key[pos_r] - u_key).abs()
    err_l = (o_key[pos_l] - u_key).abs()
    use_l = err_l < err_r
    best_o = torch.where(use_l, pos_l, pos_r)
    best_err = torch.where(use_l, err_l, err_r)
    matched = (best_err <= o_tol[best_o]) & (o_b[best_o] == u_b)

    # Sum matched predicted intensities onto observed peaks; keep unmatched clusters separately
    pred_on_o = torch.zeros(N_o, dtype=torch.float32, device=dev)
    if matched.any():
        pred_on_o.scatter_add_(0, best_o[matched], u_it[matched])
    unm = ~matched
    u_b_unm = u_b[unm]
    u_it_unm = u_it[unm]
    u_mz_unm = u_mz[unm]

    # Scale 1: sqrt-intensity cosine (strict Cauchy-Schwarz <= 1.0)
    o1 = o_it.sqrt()
    p1_m = torch.where(pred_on_o > 0, (pred_on_o + 1e-12).sqrt(), torch.zeros_like(pred_on_o))
    p1_u = (u_it_unm + 1e-12).sqrt() if len(u_it_unm) else torch.zeros(0, device=dev)

    dot1 = torch.zeros(B, device=dev).scatter_add_(0, o_b, o1 * p1_m)
    on1 = torch.zeros(B, device=dev).scatter_add_(0, o_b, o1 * o1)
    pn1 = torch.zeros(B, device=dev).scatter_add_(0, o_b, p1_m * p1_m)
    if len(u_b_unm):
        pn1.scatter_add_(0, u_b_unm, p1_u * p1_u)
    cos_sq = dot1 / (on1.clamp(min=1e-12).sqrt() * pn1.clamp(min=1e-12).sqrt())

    # Scale 2: Stein-Scott mass-weighted cosine (mz^0.5 * it^0.5)
    wo = (o_mz.float() / 100.0).sqrt()
    wu = (u_mz_unm.float() / 100.0).sqrt() if len(u_mz_unm) else torch.zeros(0, device=dev)
    o2, p2_m, p2_u = wo * o1, wo * p1_m, wu * p1_u
    dot2 = torch.zeros(B, device=dev).scatter_add_(0, o_b, o2 * p2_m)
    on2 = torch.zeros(B, device=dev).scatter_add_(0, o_b, o2 * o2)
    pn2 = torch.zeros(B, device=dev).scatter_add_(0, o_b, p2_m * p2_m)
    if len(u_b_unm):
        pn2.scatter_add_(0, u_b_unm, p2_u * p2_u)
    cos_ss = dot2 / (on2.clamp(min=1e-12).sqrt() * pn2.clamp(min=1e-12).sqrt())

    # Scale 3: Jensen-Shannon spectral entropy similarity on sqrt-normalized distributions
    sum_o = torch.zeros(B, device=dev).scatter_add_(0, o_b, o1).clamp(min=1e-8)
    sum_p = torch.zeros(B, device=dev).scatter_add_(0, o_b, p1_m)
    if len(u_b_unm):
        sum_p.scatter_add_(0, u_b_unm, p1_u)
    sum_p = sum_p.clamp(min=1e-8)

    po = o1 / sum_o[o_b]
    pp_m = p1_m / sum_p[o_b]
    mid_m = 0.5 * (po + pp_m)
    kl_o = po * (po.clamp(min=1e-12).log() - mid_m.clamp(min=1e-12).log())
    kl_pm = torch.where(
        pp_m > 0,
        pp_m * (pp_m.clamp(min=1e-12).log() - mid_m.clamp(min=1e-12).log()),
        torch.zeros_like(pp_m),
    )
    js = torch.zeros(B, device=dev).scatter_add_(0, o_b, 0.5 * (kl_o + kl_pm))
    if len(u_b_unm):
        pp_u = p1_u / sum_p[u_b_unm]
        js.scatter_add_(0, u_b_unm, (0.5 * math.log(2.0)) * pp_u)
    js_sim = (1.0 - js / math.log(2.0)).clamp(0.0, 1.0)

    sim = (0.45 * cos_sq + 0.35 * cos_ss + 0.20 * js_sim).clamp(0.0, 1.0)
    if return_fp:
        p_tot = torch.zeros(B, device=dev).scatter_add_(0, o_b, pred_on_o)
        unm_tot = torch.zeros(B, device=dev)
        if len(u_b_unm):
            unm_tot.scatter_add_(0, u_b_unm, u_it_unm)
            p_tot = p_tot + unm_tot
        fp_frac = (unm_tot / p_tot.clamp(min=1e-8)).clamp(0.0, 1.0)
        return sim, cos_sq, cos_ss, js_sim, valid_b, fp_frac
    return sim, cos_sq, cos_ss, js_sim, valid_b


def training_loss(
    prediction, obs_mz, obs_it, precursors, candidate_mask, temperature=0.04, list_weight=0.5
):
    """One true candidate in column zero and up to K-1 negatives for each query.

    Inputs are flattened in query-major order except the boolean mask (Q, K).
    Repeat observations and precursors for each candidate. Return None if no
    true candidate has support and a valid negative.
    """
    _, root, weighted, js, valid = coalesced_spectral_sim(*prediction, obs_mz, obs_it, precursors)
    shape = candidate_mask.shape
    valid = candidate_mask & valid.reshape(shape)
    ok = valid[:, 0] & valid[:, 1:].any(dim=1)
    ok &= (js.reshape(shape)[:, 0] > 1e-6) | (weighted.reshape(shape)[:, 0] > 1e-6)
    if not ok.any():
        return None
    fit = (0.45 * root + 0.35 * weighted + 0.20 * js).reshape(shape)[ok, 0].clamp(0.0, 1.0)
    loss_spectrum = (1 - fit).mean()
    rank_score = (0.75 * js + 0.25 * weighted).reshape(shape)
    logits = (rank_score / temperature).masked_fill(~valid, -1.0e4)[ok]
    target = torch.zeros(len(logits), dtype=torch.long, device=logits.device)
    return (1 - list_weight) * loss_spectrum + list_weight * F.cross_entropy(logits, target)
