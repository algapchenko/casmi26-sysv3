"""Align predicted spectra, compare peak intensities and rescore within a shortlist."""

import numpy as np
import torch

W_BASIC = np.array(
    [
        11.550522976097595,
        3.7161010844025006,
        12.384052902588653,
        -5.584023636104845,
        4.124492382929403,
        -16.410950629801945,
        0.2514125303384212,
        4.781298049046981,
        0.40150610619445803,
    ],
    dtype=np.float64,
)
W_SCALE_SUM = float(W_BASIC[0] + W_BASIC[1])
_CE_W = np.arange(-3, 4, dtype=np.float64) / 3.0


def _h_torch(x):
    return torch.where(x > 0, x * torch.log2(x.clamp(min=1e-30)), torch.zeros_like(x))


@torch.no_grad()
def align_peaks(pred_it, pred_mz, pred_ok, obs_mz_1d, obs_it_1d):
    """Compute one set of per-peak contributions per candidate.

    Inputs are the three tensors returned by ForwardModel and two sorted
    1D NumPy arrays for a single scan. The result contains predicted fractions,
    Jensen-Shannon and weighted cosine contributions, mass support, validity,
    and the measured fractions. Unmatched predictions affect normalization.
    """
    if not len(obs_mz_1d) or np.any(np.diff(obs_mz_1d) <= 0):
        raise ValueError("Expected sorted, distinct m/z values")
    dev = pred_it.device
    B = pred_it.shape[0]
    P = len(obs_mz_1d)
    STRIDE = 10000.0
    o_mz_t = torch.from_numpy(obs_mz_1d).to(dev, dtype=torch.float64)
    o_it_t = torch.from_numpy(obs_it_1d).to(dev, dtype=torch.float32)
    o_b = torch.arange(B, device=dev).repeat_interleave(P)
    o_mz = o_mz_t.repeat(B)
    o_it = o_it_t.repeat(B)
    o_key = o_b.double() * STRIDE + o_mz
    N_o = len(o_key)
    o_tol = torch.clamp(15e-6 * o_mz, min=0.005)

    p_flat_ok = pred_ok.reshape(B, -1)
    cand_has_pred = p_flat_ok.any(dim=1)
    p_b, p_idx = p_flat_ok.nonzero(as_tuple=True)
    if len(p_b) == 0:
        z = np.zeros((B, P), np.float32)
        return z, z, z, np.zeros((B, P), bool), np.zeros(B, bool), np.zeros(P, np.float32)

    p_mz_raw = pred_mz.reshape(B, -1)[p_b, p_idx]
    p_it_raw = pred_it.reshape(B, -1)[p_b, p_idx]
    p_key = p_b.double() * STRIDE + p_mz_raw
    p_ord = torch.argsort(p_key)
    p_key_s = p_key[p_ord]
    p_b_s = p_b[p_ord]
    p_mz_s = p_mz_raw[p_ord]
    p_it_s = p_it_raw[p_ord]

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
    u_b = torch.empty(U, dtype=torch.long, device=dev)
    u_b[cid] = p_b_s

    pos = torch.searchsorted(o_key, u_key)
    pos_r = pos.clamp(max=N_o - 1)
    pos_l = (pos - 1).clamp(min=0)
    err_r = (o_key[pos_r] - u_key).abs()
    err_l = (o_key[pos_l] - u_key).abs()
    use_l = err_l < err_r
    best_o = torch.where(use_l, pos_l, pos_r)
    best_err = torch.where(use_l, err_l, err_r)
    matched = (best_err <= o_tol[best_o]) & (o_b[best_o] == u_b)

    pred_on_o = torch.zeros(N_o, dtype=torch.float32, device=dev)
    supp_on_o = torch.zeros(N_o, dtype=torch.float32, device=dev)
    if matched.any():
        pred_on_o.scatter_add_(0, best_o[matched], u_it[matched])
        supp_on_o.scatter_add_(0, best_o[matched], torch.ones_like(u_it[matched]))

    unm = ~matched
    u_b_unm = u_b[unm]
    u_it_unm = u_it[unm]
    u_mz_unm = u_mz[unm]

    o1 = o_it.sqrt()
    p1_m = torch.where(pred_on_o > 0, (pred_on_o + 1e-12).sqrt(), torch.zeros_like(pred_on_o))
    p1_u = (u_it_unm + 1e-12).sqrt() if len(u_it_unm) else torch.zeros(0, device=dev)

    wo_m = (o_mz.float() / 100.0).sqrt()
    wu_m = (u_mz_unm.float() / 100.0).sqrt() if len(u_mz_unm) else torch.zeros(0, device=dev)
    o2, p2_m, p2_u = wo_m * o1, wo_m * p1_m, wu_m * p1_u
    on2 = torch.zeros(B, device=dev).scatter_add_(0, o_b, o2 * o2).clamp(min=1e-12).sqrt()
    pn2 = torch.zeros(B, device=dev).scatter_add_(0, o_b, p2_m * p2_m)
    if len(u_b_unm):
        pn2.scatter_add_(0, u_b_unm, p2_u * p2_u)
    pn2 = pn2.clamp(min=1e-12).sqrt()
    ss_k = ((o2 * p2_m) / (on2[o_b] * pn2[o_b])).reshape(B, P)

    sum_o = torch.zeros(B, device=dev).scatter_add_(0, o_b, o1).clamp(min=1e-8)
    sum_p = torch.zeros(B, device=dev).scatter_add_(0, o_b, p1_m)
    if len(u_b_unm):
        sum_p.scatter_add_(0, u_b_unm, p1_u)
    sum_p = sum_p.clamp(min=1e-8)
    po = (o1 / sum_o[o_b]).reshape(B, P)
    pp = (p1_m / sum_p[o_b]).reshape(B, P)
    js_k = (0.5 * (_h_torch(po + pp) - _h_torch(po) - _h_torch(pp))).clamp(min=0.0)
    supp = (supp_on_o > 0).reshape(B, P)

    return (
        pp.cpu().numpy().astype(np.float32),
        js_k.cpu().numpy().astype(np.float32),
        ss_k.cpu().numpy().astype(np.float32),
        supp.cpu().numpy(),
        cand_has_pred.cpu().numpy(),
        po[0].cpu().numpy().astype(np.float32),
    )


def _compute_raw_and_rule(nv, vsp, pp_all, js_all, ss_all, sp_all, vk_all, po_refs):
    feats9 = np.zeros((nv, 9), dtype=np.float64)
    cnt = np.zeros(nv, dtype=np.int32)
    for si, (obs_mz, obs_it, pmz, add_i, ce_a) in enumerate(vsp):
        ok_i = np.flatnonzero(vk_all[si])
        if len(ok_i) == 0 or po_refs[si] is None:
            continue
        pp64 = pp_all[si][ok_i].astype(np.float64)
        js64 = js_all[si][ok_i].astype(np.float64)
        ss64 = ss_all[si][ok_i].astype(np.float64)
        feats9[ok_i, 0] += js64.sum(axis=1)
        feats9[ok_i, 1] += ss64.sum(axis=1)
        sc64 = 0.75 * js64 + 0.25 * ss64
        f_pred = (np.rint(pp64 * 10000.0) >= 10.0).mean(axis=0)[None, :]
        f_supp = sp_all[si][ok_i].mean(axis=0)[None, :]
        rel = (obs_mz / max(float(pmz), 1.0))[None, :]
        q_obs = po_refs[si].astype(np.float64)[None, :]
        gap = (q_obs - pp64) / np.maximum(pp64 + q_obs, 1e-8)
        level = float(ce_a[:7].astype(np.float64) @ _CE_W)
        feats9[ok_i, 2] += (sc64 * (0.5 - f_pred)).sum(axis=1)
        feats9[ok_i, 3] += (sc64 * (0.5 - f_supp)).sum(axis=1)
        feats9[ok_i, 4] += (sc64 * (rel - 0.5)).sum(axis=1)
        feats9[ok_i, 5] += (sc64 * (np.sqrt(q_obs) - 0.25)).sum(axis=1)
        feats9[ok_i, 6] += (sc64 * gap).sum(axis=1)
        feats9[ok_i, 7] += (sc64 * np.abs(gap)).sum(axis=1)
        feats9[ok_i, 8] += (sc64 * level).sum(axis=1)
        cnt[ok_i] += 1
    ok = cnt > 0
    feats9[ok] /= cnt[ok, None]
    rv = 0.75 * feats9[:, 0] + 0.25 * feats9[:, 1]
    uv = (feats9 @ W_BASIC) / W_SCALE_SUM
    return rv, uv, ok


def score_candidates(predictions, observations):
    """Return conventional and peak-adjusted scores and a validity mask.

    Pass one (intensity, mass, mask) tensor tuple per scan, with candidates
    in the same order. Each observation is (m/z, intensity, precursor, adduct
    index, energy vector). Array lengths can vary between scans. Pass the
    complete candidate set because the adjustment uses peak frequencies.
    """
    if not len(predictions) or len(predictions) != len(observations):
        raise ValueError("Expected a nonempty prediction list with one item per scan")
    count = len(predictions[0][0])
    parts = []
    for pred, obs in zip(predictions, observations, strict=True):
        if len(pred[0]) != count:
            raise ValueError("Expected the same number of candidates in every scan")
        parts.append(align_peaks(*pred, obs[0], obs[1]))
    return _compute_raw_and_rule(count, observations, *zip(*parts))
