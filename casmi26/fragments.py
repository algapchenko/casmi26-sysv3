"""Enumerate retained atom sets for the CASMI forward models.

The cleavage costs are ordering heuristics, not measured energies. Rows are
unique by retained atom set. Equal-cost rows can produce different ion masses.
"""

import numpy as np

# The order is part of the checkpoint format.
ADDUCTS = [
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+CH2O2-H]-",
    "[M+NH4]+",
    "[M+Cl]-",
    "[M+K]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M-H2O-H]-",
]
ADDUCT_POS = [a.endswith("+") for a in ADDUCTS]

H_MASS = 1.00782503223
ME = 0.00054857990907
PROTON = H_MASS - ME  # 1.00727645232
NA_ION = 22.989769282 - ME  # 22.989220702
K_ION = 38.963706486 - ME  # 38.963157906

# 20 physical ion channels per retained fragment:
#   0..6:   direct cleavage base + {-4H, -3H, -2H, -1H, 0H, +1H, +2H}
#   7..9:   metal adduct carrier [+M-H, +M, +M-H2O] (active on [M+Na]+ and [M+K]+ only; ch 9 gated on O>=1)
#   10..19: 10 concerted intramolecular neutral losses (atom-count gated on retained C, N, O)
N_ION_CH = 20
DH_SHIFTS = np.array([-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64) * H_MASS
REARR_LOSSES = (
    ("-H2O", 18.01056468),  # ch 10: O >= 1
    ("-2H2O", 36.02112936),  # ch 11: O >= 2
    ("-3H2O", 54.03169404),  # ch 12: O >= 3
    ("-CO", 27.99491462),  # ch 13: C >= 1 & O >= 1
    ("-2CO", 55.98982924),  # ch 14: C >= 2 & O >= 2
    ("-CO2", 43.98982924),  # ch 15: C >= 1 & O >= 2
    ("-NH3", 17.02654910),  # ch 16: N >= 1
    ("-CH2CO", 42.01056468),  # ch 17: C >= 2 & O >= 1
    ("-CH3OH", 32.02621475),  # ch 18: C >= 1 & O >= 1
    ("-HCOOH", 46.00547930),  # ch 19: C >= 1 & O >= 2 (also -H2O-CO)
)
REARR_DM = np.array([x[1] for x in REARR_LOSSES], dtype=np.float64)

# Precomputed (10, 20) exact mass offsets and adduct-level active masks
CH_OFFSETS = np.zeros((len(ADDUCTS), N_ION_CH), dtype=np.float64)
CH_ACTIVE = np.zeros((len(ADDUCTS), N_ION_CH), dtype=bool)
for _aid, _name in enumerate(ADDUCTS):
    _base = PROTON if ADDUCT_POS[_aid] else -PROTON
    CH_OFFSETS[_aid, :7] = _base + DH_SHIFTS
    CH_ACTIVE[_aid, :7] = True
    if _name == "[M+Na]+":
        CH_OFFSETS[_aid, 7:10] = [NA_ION - H_MASS, NA_ION, NA_ION - 18.01056468]
        CH_ACTIVE[_aid, 7:10] = True
    elif _name == "[M+K]+":
        CH_OFFSETS[_aid, 7:10] = [K_ION - H_MASS, K_ION, K_ION - 18.01056468]
        CH_ACTIVE[_aid, 7:10] = True
    else:
        CH_OFFSETS[_aid, 7:10] = _base
        CH_ACTIVE[_aid, 7:10] = False
    CH_OFFSETS[_aid, 10:20] = _base - REARR_DM
    CH_ACTIVE[_aid, 10:20] = True

# Atom element map (0..9 + 10=other)
ATOM_Z_MAP = {6: 0, 7: 1, 8: 2, 15: 3, 16: 4, 9: 5, 17: 6, 35: 7, 53: 8, 14: 9}
N_ELEM_CLS = 11

MAX_ATOMS_PACK = 128
MASK_BYTES = MAX_ATOMS_PACK // 8  # 16 bytes -> up to 128 heavy atoms


def _component(seed, adj):
    seen = fr = 1 << seed
    while fr:
        nb, x = 0, fr
        while x:
            low = x & -x
            nb |= adj[low.bit_length() - 1]
            x ^= low
        fr = nb & ~seen
        seen |= fr
    return seen


def _pack_mask(m_int):
    """Python int bitmask (up to 128 bits) -> (16,) uint8 array, bit a in byte a//8 bit a%8."""
    return np.frombuffer(int(m_int).to_bytes(MASK_BYTES, "little"), dtype=np.uint8).copy()


def _bit_indices(m_int):
    out = []
    x = m_int
    while x:
        low = x & -x
        out.append(low.bit_length() - 1)
        x ^= low
    return out


def _bond_bde_cost(b):
    """Heuristic cut cost used to order candidate fragments."""
    if b.GetIsAromatic():
        return 3.4
    bt = b.GetBondTypeAsDouble()
    if bt >= 2.5:
        return 3.8
    if bt >= 1.5:
        return 3.0
    a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
    z1, z2 = a1.GetAtomicNum(), a2.GetAtomicNum()
    in_r = b.IsInRing()
    if z1 != 6 or z2 != 6:
        if {z1, z2} & {15, 16, 17, 35, 53}:
            return 0.9 if not in_r else 1.4
        if not in_r:
            for a in (a1, a2):
                if a.GetAtomicNum() == 6:
                    o_cnt = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() == 8)
                    has_dbl_o = any(
                        b2.GetBondTypeAsDouble() == 2.0 and b2.GetOtherAtom(a).GetAtomicNum() == 8
                        for b2 in a.GetBonds()
                    )
                    if has_dbl_o or o_cnt >= 2:
                        return 0.85
            return 1.15
        return 1.55
    if not in_r:
        for a in (a1, a2):
            if a.GetIsAromatic() or any(nb.GetAtomicNum() != 6 for nb in a.GetNeighbors()):
                return 1.45
        return 1.85
    return 2.25


def featurize_mol(smiles, max_atoms=96, max_frags=160, max_acyc_pairs=24):
    """Canonicalize SMILES (stereo-free) -> atom/bond graph + <=max_frags cost-ordered cleavage fragments.

    Returns dict of compact numpy arrays or None if invalid / > max_atoms / < 2 atoms.
    """
    from rdkit import Chem

    if max_atoms > MAX_ATOMS_PACK or max_frags < 1 or max_acyc_pairs < 0:
        raise ValueError("Check the atom, fragment and bond limits")
    mol0 = Chem.MolFromSmiles(smiles)
    if mol0 is None:
        return None
    Chem.RemoveStereochemistry(mol0)
    can_smi = Chem.MolToSmiles(mol0)
    if "." in can_smi:
        parts = can_smi.split(".")
        can_smi = max(parts, key=len)
    par = Chem.SmilesParserParams()
    par.removeHs = False
    mol = Chem.MolFromSmiles(can_smi, par)
    if mol is None:
        mol = Chem.MolFromSmiles(can_smi)
        if mol is None:
            return None
    n = mol.GetNumAtoms()
    if n < 2 or n > max_atoms:
        return None

    pt = Chem.GetPeriodicTable()
    BT = Chem.BondType
    bt_map = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2, BT.AROMATIC: 3}
    HYB = Chem.HybridizationType
    hyb_map = {HYB.SP: 1, HYB.SP2: 2, HYB.SP3: 3, HYB.SP3D: 4, HYB.SP3D2: 4}

    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    min_rsize = [0] * n
    for r in atom_rings:
        sz = len(r)
        for a in r:
            if min_rsize[a] == 0 or sz < min_rsize[a]:
                min_rsize[a] = sz

    atom_feat = np.zeros((n, 8), dtype=np.uint8)
    am = np.zeros(n, dtype=np.float64)
    is_c = np.zeros(n, dtype=np.int32)
    is_n = np.zeros(n, dtype=np.int32)
    is_o = np.zeros(n, dtype=np.int32)
    is_het = np.zeros(n, dtype=np.int32)

    for a in mol.GetAtoms():
        i = a.GetIdx()
        z = a.GetAtomicNum()
        nh = a.GetTotalNumHs()
        am[i] = pt.GetMostCommonIsotopeMass(z) + nh * H_MASS
        if z == 6:
            is_c[i] = 1
        elif z == 7:
            is_n[i] = 1
            is_het[i] = 1
        elif z == 8:
            is_o[i] = 1
            is_het[i] = 1
        else:
            is_het[i] = 1
        rs = min_rsize[i]
        rs_code = (
            0
            if rs == 0
            else (1 if rs <= 3 else (2 if rs == 4 else (3 if rs == 5 else (4 if rs == 6 else 5))))
        )
        atom_feat[i, 0] = ATOM_Z_MAP.get(z, 10)
        atom_feat[i, 1] = min(a.GetDegree(), 5)
        atom_feat[i, 2] = min(nh, 4)
        atom_feat[i, 3] = min(max(a.GetFormalCharge() + 1, 0), 2)
        atom_feat[i, 4] = int(a.GetIsAromatic())
        atom_feat[i, 5] = int(a.IsInRing())
        atom_feat[i, 6] = rs_code
        atom_feat[i, 7] = hyb_map.get(a.GetHybridization(), 0)

    bonds = []
    bond_arr = []
    adj = [0] * n
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        in_r = int(b.IsInRing())
        conj = int(b.GetIsConjugated())
        bo = bt_map.get(b.GetBondType(), 0)
        bde = _bond_bde_cost(b)
        bonds.append((i, j, bool(in_r), bo, bde, bool(is_het[i] or is_het[j])))
        bond_arr.append((i, j, bo + 4 * in_r + 8 * conj))
        adj[i] |= 1 << j
        adj[j] |= 1 << i
    bonds_np = np.asarray(bond_arr, dtype=np.int16).reshape(-1, 3)

    # ---- Enumerate connected cleavage fragments ordered by heuristic cut cost
    full = (1 << n) - 1
    # mask -> [bde_cost, cut_type, n_bonds, cut_mask]
    # cut_type: 0=intact, 1=1-acyc-het, 2=1-acyc-CC, 3=2-ring-open, 4=2/3-acyc-or-ring+acyc
    frags = {full: [0.0, 0, 0, 0]}

    def add_frag(mask, bde_c, ctype, nbonds, cmask):
        if mask <= 0 or mask == full:
            return
        prev = frags.get(mask)
        if prev is None:
            frags[mask] = [bde_c, ctype, nbonds, cmask]
        else:
            if bde_c < prev[0] - 1e-6 or (abs(bde_c - prev[0]) <= 1e-6 and nbonds < prev[2]):
                prev[0], prev[1], prev[2] = bde_c, ctype, nbonds
            prev[3] |= cmask

    # 1. Single acyclic bond cuts
    acyc = []  # (bde, s1, i, j)
    for i, j, in_r, bo, bde, het_b in bonds:
        if in_r:
            continue
        a_adj = list(adj)
        a_adj[i] &= ~(1 << j)
        a_adj[j] &= ~(1 << i)
        s1 = _component(i, a_adj)
        s2 = full ^ s1
        ct = 1 if het_b else 2
        add_frag(s1, bde, ct, 1, 1 << i)
        add_frag(s2, bde, ct, 1, 1 << j)
        acyc.append((bde, s1, i, j))
    acyc.sort(key=lambda t: t[0])

    # 2. Ring openings (2 bonds in same ring or fused-ring outer envelope; keep aromatic cuts too at higher BDE cost)
    rings = [tuple(r) for r in ring_info.BondRings() if len(r) <= 12]
    env = []
    if len(rings) <= 12:
        for x in range(len(rings)):
            sx = set(rings[x])
            for y in range(x + 1, len(rings)):
                sy = set(rings[y])
                if sx & sy:
                    e = tuple(sorted(sx ^ sy))
                    if 4 <= len(e) <= 16:
                        env.append(e)
    ring_cuts = []  # (bde_sum, s1, s2, end_all)
    seen_rc = set()
    for ring in rings + env[:20]:
        rl = list(ring)
        for x in range(len(rl)):
            bx = bonds[rl[x]]
            for y in range(x + 1, len(rl)):
                by = bonds[rl[y]]
                bde2 = bx[4] + by[4]
                a_adj = list(adj)
                a_adj[bx[0]] &= ~(1 << bx[1])
                a_adj[bx[1]] &= ~(1 << bx[0])
                a_adj[by[0]] &= ~(1 << by[1])
                a_adj[by[1]] &= ~(1 << by[0])
                s1 = _component(bx[0], a_adj)
                if s1 != full:
                    s2 = full ^ s1
                    end_all = (1 << bx[0]) | (1 << bx[1]) | (1 << by[0]) | (1 << by[1])
                    add_frag(s1, bde2, 3, 2, end_all & s1)
                    add_frag(s2, bde2, 3, 2, end_all & s2)
                    key_rc = s1 if s1 < s2 else s2
                    if key_rc not in seen_rc:
                        seen_rc.add(key_rc)
                        ring_cuts.append((bde2, s1, s2, end_all))
    ring_cuts.sort(key=lambda t: t[0])

    # 3. Two acyclic bond cuts (top labile acyclic bonds)
    sel_a = acyc[:max_acyc_pairs]
    two_acyc = []  # (bde2, m, cm)
    for x in range(len(sel_a)):
        bdx, sx, ix, jx = sel_a[x]
        sxb = full ^ sx
        cx = (1 << ix) | (1 << jx)
        for y in range(x + 1, len(sel_a)):
            bdy, sy, iy, jy = sel_a[y]
            bde2 = bdx + bdy
            syb = full ^ sy
            cxy = cx | (1 << iy) | (1 << jy)
            for m in (sx & sy, sx & syb, sxb & sy, sxb & syb):
                if m and m != full and m != sx and m != sxb and m != sy and m != syb:
                    add_frag(m, bde2, 4, 2, cxy & m)
                    if bde2 <= 3.4:
                        two_acyc.append((bde2, m, cxy & m))

    # 4. Depth-3/4 intersections:
    #    (a) labile acyclic cut x ring opening (aglycone RDA + sidechain loss)
    #    (b) 3 labile acyclic cuts (diglycoside / multi-ester losses)
    #    (c) double-ring cuts in polycyclic systems
    top_labile = [t for t in sel_a[:12] if t[0] <= 1.85]
    for bda, sa, ia, ja in top_labile:
        sab = full ^ sa
        ca = (1 << ia) | (1 << ja)
        for bdr, r1, r2, cr in ring_cuts[:24]:
            bde3 = bda + bdr
            if bde3 > 7.5:
                continue
            car = ca | cr
            for m in (sa & r1, sa & r2, sab & r1, sab & r2):
                if m and m != full and m != sa and m != sab and m != r1 and m != r2:
                    add_frag(m, bde3, 4, 3, car & m)
    two_acyc.sort(key=lambda t: t[0])
    for bda, sa, ia, ja in top_labile[:8]:
        sab = full ^ sa
        ca = (1 << ia) | (1 << ja)
        for bde2, m2, c2 in two_acyc[:24]:
            bde3 = bda + bde2
            if bde3 > 4.8:
                continue
            for m in (m2 & sa, m2 & sab):
                if m and m != m2:
                    add_frag(m, bde3, 4, 3, (c2 | ca) & m)
    # (c) Polycyclic ring x ring cuts
    rc_top = ring_cuts[:20]
    for x in range(len(rc_top)):
        bdr1, r1a, r1b, cr1 = rc_top[x]
        for y in range(x + 1, len(rc_top)):
            bdr2, r2a, r2b, cr2 = rc_top[y]
            bde4 = bdr1 + bdr2
            if bde4 > 9.5:
                continue
            c12 = cr1 | cr2
            for m in (r1a & r2a, r1a & r2b, r1b & r2a, r1b & r2b):
                if m and m != full and m != r1a and m != r1b and m != r2a and m != r2b:
                    add_frag(m, bde4, 4, 3, c12 & m)
    # (d) Bridged-ring 3-bond cuts if rigid polycycle yielded few fragments (e.g. cytisine / adamantane / tropane)
    if len(frags) < 60 and len(rings) >= 2:
        rbonds = sorted({bi for r in rings for bi in r}, key=lambda bi: bonds[bi][4])[:16]
        nr = len(rbonds)
        for x in range(nr):
            bx = bonds[rbonds[x]]
            for y in range(x + 1, nr):
                by = bonds[rbonds[y]]
                for z in range(y + 1, nr):
                    bz = bonds[rbonds[z]]
                    a_adj = list(adj)
                    for bb in (bx, by, bz):
                        a_adj[bb[0]] &= ~(1 << bb[1])
                        a_adj[bb[1]] &= ~(1 << bb[0])
                    s1 = _component(bx[0], a_adj)
                    if s1 != full:
                        s2 = full ^ s1
                        end3 = (
                            (1 << bx[0])
                            | (1 << bx[1])
                            | (1 << by[0])
                            | (1 << by[1])
                            | (1 << bz[0])
                            | (1 << bz[1])
                        )
                        bde3 = bx[4] + by[4] + bz[4]
                        add_frag(s1, bde3, 4, 3, end3 & s1)
                        add_frag(s2, bde3, 4, 3, end3 & s2)

    # Order by cut cost, number of bonds and descending retained mass.
    mol_mass = float(am.sum())
    items = []
    for mask, (bde_c, ct, nb, cm) in frags.items():
        idxs = _bit_indices(mask)
        fm = float(am[idxs].sum())
        if ct > 0 and fm < 26.0:
            continue
        c_cnt = int(is_c[idxs].sum())
        n_cnt = int(is_n[idxs].sum())
        o_cnt = int(is_o[idxs].sum())
        # Store cut cost in units of 1/25 for the learned correction.
        bde_q = min(255, int(round(bde_c * 25.0)))
        items.append((bde_c, nb, -fm, ct, mask, cm, fm, c_cnt, n_cnt, o_cnt, len(idxs), bde_q))
    items.sort(key=lambda t: (t[0], t[1], t[2]))
    items = items[:max_frags]

    K = len(items)
    m_ret = np.zeros((K, MASK_BYTES), dtype=np.uint8)
    m_cut = np.zeros((K, MASK_BYTES), dtype=np.uint8)
    f_mass = np.zeros(K, dtype=np.float64)
    f_cno = np.zeros((K, 3), dtype=np.uint8)
    f_meta = np.zeros((K, 4), dtype=np.uint8)
    for k, (_, nb, _, ct, mask, cm, fm, cc, nc, oc, na, bde_q) in enumerate(items):
        m_ret[k] = _pack_mask(mask)
        m_cut[k] = _pack_mask(cm)
        f_mass[k] = fm
        f_cno[k] = (min(cc, 255), min(nc, 255), min(oc, 255))
        f_meta[k] = (ct, min(nb, 3), min(na, 255), bde_q)

    return dict(
        atom_feat=atom_feat,
        bonds=bonds_np,
        m_ret=m_ret,
        m_cut=m_cut,
        f_mass=f_mass,
        f_cno=f_cno,
        f_meta=f_meta,
        mol_mass=np.float64(mol_mass),
    )
