"""Selected ranking operations for the v13c run.

Rows are candidate-aligned arrays for one query. Start with forward_shortlist(),
add the expensive model outputs, then call combined_scores(). The notebook also
applied a list ranker, query networking and duplicate handling before its last
vote. See docs/method.md for scope.
"""

import json
from pathlib import Path

import numpy as np


def settings(subform=False):
    """Notebook defaults and overrides, plus the conditional inverse-model update."""
    path = Path(__file__).resolve().parents[1] / "reference" / "v13c_settings.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if subform:
        cfg.update(
            w_ctr_m=cfg["v12_w_sfi_ctr"],
            w_ctr_m_neg=cfg["v12_w_sfi_ctr_neg"],
            w_fp=cfg["v12_w_sfi_fp"],
        )
    return cfg


def _z_top50(x, min_sd=0.08, nan_fill=-2.0, pure_center=False, topk=50):
    x = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(x)
    nf = int(fin.sum())
    if nf < 2:
        return np.zeros_like(x)
    v = x[fin]
    top = np.partition(v, -topk)[-topk:] if (topk > 0 and nf > topk) else v
    ref = float(np.mean(top))
    sd = float(min_sd) if pure_center else max(float(np.std(top)), float(min_sd))
    out = np.full(len(x), nan_fill, dtype=np.float64)
    out[fin] = np.clip((x[fin] - ref) / sd, -4.0, 5.0)
    return out


def _z_floor(x, min_sd=1e-6, nan_fill=0.0):
    x = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(x)
    if fin.sum() < 2:
        return np.zeros_like(x)
    mu = float(np.mean(x[fin]))
    sd = max(float(np.std(x[fin])), float(min_sd))
    out = np.full(len(x), nan_fill, dtype=np.float64)
    out[fin] = np.clip((x[fin] - mu) / sd, -4.0, 5.0)
    return out


def _forward_terms(r, cfg):
    n = len(r["ik14"])
    add = np.zeros(n, dtype=np.float64)
    if n == 0:
        return add
    min_sd = float(cfg.get("fwd_min_sd", 0.16))
    pure_c = bool(cfg.get("fwd_pure_center", True))
    fc_sd = float(cfg.get("v7_fc_sd", 3.0))
    for col, w_key in [
        ("phys2s_raw", "v7_w_phys_raw"),
        ("phys2s_rule", "v7_w_phys_rule"),
        ("fwd_ext_xl", "v7_w_fxl"),
        ("fwdcross_xl_gen", "v7_w_fcxl_gen"),
    ]:
        w = float(cfg.get(w_key, 0.0))
        if w != 0.0 and col in r and np.isfinite(r[col]).any():
            add = add + w * _z_top50(
                r[col], min_sd=min_sd, nan_fill=-2.0, pure_center=pure_c, topk=50
            )
    for col, w_key in [
        ("fwdcross_v3", "v7_w_fcv3"),
        ("fwdcross_xl", "v7_w_fcxl"),
    ]:
        w = float(cfg.get(w_key, 0.0))
        if w != 0.0 and col in r and np.isfinite(r[col]).any():
            add = add + w * _z_top50(r[col], min_sd=fc_sd, nan_fill=-2.0, pure_center=True, topk=50)
    w_ap4 = float(cfg.get("v7_w_ap4", 0.0))
    if w_ap4 != 0.0 and "ap4_clean" in r and np.isfinite(r["ap4_clean"]).any():
        add = add + w_ap4 * _z_floor(
            r["ap4_clean"], min_sd=float(cfg.get("v7_ap4_sd", 0.85)), nan_fill=0.0
        )
    return add


def _protected(r, cfg):
    sh = float(cfg.get("v7_full_ext_shield", 0.68))
    if sh <= 0.0:
        return False
    em = float(np.max(r["ext_v3_cos"])) if ("ext_v3_cos" in r and len(r["ext_v3_cos"])) else 0.0
    if "lib_cos" in r and len(r["lib_cos"]):
        non_syn = ((r["is_syn"] <= 0) | (r["npdb"] > 0)).astype(np.float64)
        lm = float(np.max(r["lib_cos"].astype(np.float64) * non_syn))
    else:
        lm = 0.0
    return (em >= sh) or (lm >= 0.88)


def base_scores(r, cfg):
    """Active terms of the first-pass score for the v13c settings.

    Required fields are the candidate identities, source and popularity
    attributes. Model outputs can be added as they become available. Every
    array follows the input candidate order.
    """
    n = len(r["ik14"])
    sc = np.zeros(n, dtype=float)
    if n == 0:
        return sc
    pop = np.asarray(r["pop"], dtype=float)
    lotus = np.asarray(r["lotus"], dtype=float)
    npdb = np.asarray(r["npdb"], dtype=float)
    syn = np.asarray(r["is_syn"])
    tier = np.asarray(r["tier"])
    for key, wt in [("ctr_v6", "w_ctr_v"), (cfg["ap_key"], "w_ap")]:
        if key in r:
            sc += cfg[wt] * _z_floor(r[key])
    sc += cfg["w_pop"] * np.minimum(pop, cfg["pop_cap"])
    sc += cfg["w_lotus"] * np.log1p(np.minimum(lotus, 20.0))
    sc += cfg["w_npdb"] * (npdb > 0)
    vt = tier == -1
    if vt.any():
        sc[vt] += cfg["vt_bias"] + cfg["vt_npar_w"] * np.log1p(r["vt_npar"][vt].astype(float))

    # Polarity-specific inverse models. In the late pass ctr_mist is
    # the existing input slot used for the subformula model's prediction.
    alternate = r.get("pol") in ("neg", "posO")
    for key, weight, floor in [
        ("tt6", "w_tt6_neg" if alternate else "w_tt6", 0.14),
        ("ctr_mist", "w_ctr_m_neg" if alternate else "w_ctr_m", 4.1),
        ("fp_ours", "w_fp", 35.0),
        ("form", "w_form", 9.0),
    ]:
        if key in r and cfg[weight]:
            sc += cfg[weight] * _z_floor(r[key], min_sd=floor)
    for name, key in [("afwd_a3", "w_afwd"), ("afwd2_a3", "w_afwd2")]:
        if name in r and cfg[key]:
            sc += cfg[key] * _z_top50(r[name], min_sd=cfg["fwd_min_sd"], pure_center=True)
    if "is_radical" in r:
        sc -= cfg["w_rad_pen"] * r["is_radical"].astype(float)

    # Reference matches can suppress weaker information from related queries.
    network = True
    if "ext_v3_cos" in r:
        sim = np.asarray(r["ext_v3_cos"], dtype=float)
        count = np.asarray(r["ext_v3_nm"], dtype=float)
        pk = np.minimum(count / cfg["ext_v3_pk_ref"], 1.0) * (count >= cfg["ext_v3_min_pk"])
        sc += cfg["w_ext_v3"] * np.maximum(sim - cfg["ext_v3_tau"], 0.0) * pk
        network = not np.any((sim >= cfg["net_ext_shield"]) & (count >= 4))
    if network:
        for name, key, scale in [
            ("net_dl1", "w_dl1", "net_min_sd"),
            ("net_n1c", "w_n1c", "n1c_min_sd"),
        ]:
            if name in r and cfg[key] and np.ptp(r[name]) > 1.0e-6:
                vals = r[name].astype(float)
                sc += cfg[key] * np.clip(
                    (vals - vals.mean()) / max(vals.std(), cfg[scale]), -3.0, 4.0
                )

    if "dppm" in r:
        extra = float(r.get("rounded_extra_ppm", 0.0)) if r.get("rounded_pmz", False) else 0.0
        err = np.abs(r["dppm"].astype(float) - cfg.get("mass_center", 0.0))
        free, full = cfg["mass_free"] + extra, cfg["mass_full"] + extra
        sc -= cfg["w_mass"] * np.clip((err - free) / (full - free), 0.0, 1.0)
    sc += cfg["w_pool_clean"] * ((tier == 1) & (syn <= 0))
    if "npkt_org" in r:
        sc += cfg["w_npkt_org"] * np.minimum(r["npkt_org"].astype(float), 4.0)
    if "npkt_npa" in r:
        sc += cfg["w_npkt_npa"] * (r["npkt_npa"] > 0)
    if "ertl_np" in r and np.isfinite(r["ertl_np"]).any():
        sc += cfg["w_ertl"] * (np.clip(r["ertl_np"].astype(float), -8.0, 10.0) / 3.0)
    sc -= cfg["w_syn_pen"] * ((syn > 0) & (npdb <= 0) & (lotus <= 0))
    if "syn_chem_pen" in r:
        sc -= cfg["w_hal_pen"] * r["syn_chem_pen"].astype(float)
    return sc


def combined_scores(row, cfg):
    """Intermediate candidate scores, before the final list-level adjustments."""
    base = base_scores(row, cfg)
    return base if _protected(row, cfg) else base + _forward_terms(row, cfg)


def forward_shortlist(row, cfg):
    """Indices sent to expensive forward inference, returned in original order."""
    n = len(row["ik14"])
    limit = cfg["fwd_pre_full"]
    if n <= limit:
        return np.arange(n)
    full = dict(cfg, w_afwd=0.0, w_afwd2=0.0, w_n1c=0.0)
    neural = dict(
        full,
        w_pool_clean=0.0,
        w_syn_pen=0.0,
        w_hal_pen=0.0,
        w_ertl=0.0,
        w_npkt_org=0.0,
        w_npkt_npa=0.0,
        w_lotus=0.0,
        w_npdb=0.0,
        w_dl1=0.25,
    )
    parts = [
        np.argsort(-base_scores(row, full), kind="stable")[:limit],
        np.argsort(-base_scores(row, neural), kind="stable")[: cfg["fwd_pre_neur"]],
    ]
    if "ext_v3_cos" in row:
        parts.append(np.flatnonzero(row["ext_v3_cos"] >= 0.65))
    for key, count in [
        ("local_fwd", 60),
        ("ap4_clean", cfg["v13c_fwd_ap4_k"]),
        ("s1_s2b", cfg["v13c_fwd_s2b_k"]),
    ]:
        if key in row and np.isfinite(row[key]).any():
            x = np.where(np.isfinite(row[key]), row[key], -1.0e9)
            parts.append(np.argsort(-x, kind="stable")[:count])
    return np.unique(np.concatenate(parts))


def swap_top_two(row, top, cfg):
    """Vote on reversing the first two indices after ranking. Missing votes abstain."""
    top = np.asarray(top[:25], dtype=int)
    if len(top) < 3:
        return False
    a, b = top[:2]
    allowed = (row["is_syn"] <= 0) | (row["npdb"] > 0)
    if np.max(row["lib_cos"].astype(float) * allowed) >= cfg["v10_cons_lib_guard"]:
        return False
    if "ext_v3_cos" in row:
        sim = np.where(row["ext_v3_nm"] >= 2, row["ext_v3_cos"], 0.0)
        if np.max(sim) >= cfg["v10_cons_ext_guard"]:
            return False
    if abs(float(row["dppm"][a]) - float(row["dppm"][b])) > 1.5:
        return False

    votes = []
    for group in [
        ("phys2s_rule",),
        ("fwdcross_xl", "fwdcross_v3"),
        ("lad4_p",),
        ("tt6", "fp_ours"),
        ("ap4_clean",),
        ("sfgi_v2_fp8",),
    ]:
        diffs = []
        for name in group:
            if name not in row:
                continue
            values = np.asarray(row[name], dtype=float)[top]
            if not np.isfinite(values[:2]).all():
                continue
            sd = values[np.isfinite(values)].std()
            if sd > 1e-9:
                diffs.append((values[1] - values[0]) / sd)
        if diffs:
            votes.append(float(np.mean(diffs)))
    return (
        sum(x > 0.05 for x in votes) >= cfg["v10_cons_min_votes"]
        and min(votes) >= cfg["v10_cons_neg_veto"]
        and float(np.mean(votes)) >= cfg["v10_cons_min_margin"]
    )


_TAUT_CACHE = {}


def bounded_key(smi: str, fallback_ik: str = "") -> str:
    """Approximate the evaluator's key with a bounded tautomer search."""
    cached = _TAUT_CACHE.get((smi, fallback_ik))
    if cached is not None:
        return cached
    try:
        from rdkit import Chem
        from rdkit.Chem.MolStandardize import rdMolStandardize

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            _TAUT_CACHE[(smi, fallback_ik)] = fallback_ik or smi
            return _TAUT_CACHE[(smi, fallback_ik)]
        Chem.RemoveStereochemistry(mol)
        n_hv = mol.GetNumHeavyAtoms()
        n_don = sum(
            1 for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8, 16) and a.GetTotalNumHs() > 0
        )
        ri = mol.GetRingInfo()
        n_rings = ri.NumRings()
        max_rsz = max((len(r) for r in ri.AtomRings()), default=0)
        if n_hv <= 44 and n_don <= 6 and n_rings <= 6 and max_rsz <= 10:
            te = rdMolStandardize.TautomerEnumerator()
            te.SetMaxTautomers(24)
            te.SetMaxTransforms(24)
            mol = te.Canonicalize(mol)
            Chem.RemoveStereochemistry(mol)
        ik14 = Chem.MolToInchiKey(mol)[:14]
        res = ik14 if ik14 else (fallback_ik or smi)
    except (ValueError, RuntimeError, OverflowError):
        res = fallback_ik or smi
    _TAUT_CACHE[(smi, fallback_ik)] = res
    return res


def deduplicate(ranked_items, k_out=25, max_scan=60):
    """Backfill the ordered list after collapsing duplicate structure keys."""
    seen_tik = set()
    iks_q, smis_q, scs_q = [], [], []
    n_taut_drops = 0
    for idx, (ik_, (sc_, sm_)) in enumerate(ranked_items):
        if len(iks_q) >= k_out:
            break
        tik = bounded_key(sm_, fallback_ik=ik_) if idx < max_scan else ik_
        if tik in seen_tik:
            n_taut_drops += 1
            continue
        seen_tik.add(tik)
        iks_q.append(ik_)
        smis_q.append(sm_)
        scs_q.append(float(sc_))
    return iks_q, smis_q, np.asarray(scs_q, dtype=np.float64), n_taut_drops
