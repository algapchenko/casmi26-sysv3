"""Pack variable-sized lists of molecules and fragments into a PyTorch batch."""

import numpy as np
import torch

from ..fragments import MASK_BYTES


def collate_from_dicts(dicts, adds, ces, pmzs, dev):
    """Pack a batch of featurize_mol results, adduct indices, eight energy bins and precursors."""
    B = len(dicts)
    K_max = max(len(d["f_mass"]) for d in dicts)
    A_max = max(len(d["atom_feat"]) for d in dicts)

    af_l, ar_l, ap_l = [], [], []
    src_l, dst_l, bt_l = [], [], []
    mret_pad = np.zeros((B, K_max, MASK_BYTES), dtype=np.uint8)
    mcut_pad = np.zeros((B, K_max, MASK_BYTES), dtype=np.uint8)
    fm_pad = np.zeros((B, K_max), dtype=np.float64)
    fcno_pad = np.zeros((B, K_max, 3), dtype=np.uint8)
    fmeta_pad = np.zeros((B, K_max, 4), dtype=np.uint8)
    fok_pad = np.zeros((B, K_max), dtype=bool)
    na_l = np.zeros(B, dtype=np.int64)
    mm_l = np.zeros(B, dtype=np.float64)

    a_cursor = 0
    for b, d in enumerate(dicts):
        na = len(d["atom_feat"])
        na_l[b] = na
        mm_l[b] = float(d["mol_mass"])
        af_l.append(d["atom_feat"])
        ar_l.append(np.full(na, b, dtype=np.int64))
        ap_l.append(np.arange(na, dtype=np.int64))
        bb = d["bonds"]
        if len(bb):
            src_l.append(bb[:, 0].astype(np.int64) + a_cursor)
            dst_l.append(bb[:, 1].astype(np.int64) + a_cursor)
            bt_l.append(bb[:, 2].astype(np.int64))
        a_cursor += na
        nf = len(d["f_mass"])
        mret_pad[b, :nf] = d["m_ret"]
        mcut_pad[b, :nf] = d["m_cut"]
        fm_pad[b, :nf] = d["f_mass"]
        fcno_pad[b, :nf] = d["f_cno"]
        fmeta_pad[b, :nf] = d["f_meta"]
        fok_pad[b, :nf] = True

    def t(x, dt):
        return torch.from_numpy(np.ascontiguousarray(x)).to(dev, dtype=dt)

    src = np.concatenate(src_l) if src_l else np.zeros(0, dtype=np.int64)
    dst = np.concatenate(dst_l) if dst_l else np.zeros(0, dtype=np.int64)
    bt = np.concatenate(bt_l) if bt_l else np.zeros(0, dtype=np.int64)

    return dict(
        af=t(np.concatenate(af_l), torch.long),
        arow=t(np.concatenate(ar_l), torch.long),
        apos=t(np.concatenate(ap_l), torch.long),
        src=t(src, torch.long),
        dst=t(dst, torch.long),
        bt=t(bt, torch.long),
        m_ret=t(mret_pad, torch.uint8),
        m_cut=t(mcut_pad, torch.uint8),
        f_mass=t(fm_pad, torch.float64),
        f_cno=t(fcno_pad, torch.uint8),
        f_meta=t(fmeta_pad, torch.uint8),
        f_ok=t(fok_pad, torch.bool),
        n_atoms=t(na_l, torch.long),
        mol_mass=t(mm_l, torch.float64),
        add=t(adds, torch.long),
        ce=t(ces, torch.float32),
        pmz=t(pmzs, torch.float64),
        A_max=A_max,
    )
