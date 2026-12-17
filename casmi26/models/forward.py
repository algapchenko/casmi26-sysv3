"""Predict nonnegative intensities on a fixed list of allowed ion masses."""

import torch
import torch.nn.functional as F
from torch import nn

from ..fragments import ADDUCT_POS, CH_ACTIVE, CH_OFFSETS, N_ION_CH
from .blocks import AtomEncoder, DiffBlock, DirectedBoundary, GINEBranch, Relations, active_atoms
from .curves import BondKANGINE, CutCost, FragmentProperties


class ForwardModel(nn.Module):
    """AtomDist with directed cut messages and fragment relations.

    Set curves=True to add the three PhysKAN corrections. The checkpoint names
    match the atom-only models. Both versions use the same ion masks.
    """

    def __init__(
        self,
        *,
        curves=False,
        d=384,
        df=320,
        heads=8,
        g_layers=5,
        atom_layers=6,
        f_layers=4,
        drop=0.1,
    ):
        super().__init__()
        self.d, self.df = d, df
        self.gine = GINEBranch(d, layers=g_layers, drop=drop)
        self.emb_add = nn.Embedding(10, d)
        self.emb_pol = nn.Embedding(2, d)
        self.w_ce = nn.Linear(8, d)
        self.n_seq0 = nn.LayerNorm(d)
        self.n_seq_out = nn.LayerNorm(d)

        # Atom fusion (graph + atom attention + global condition)
        self.w_atom_seq = nn.Linear(d, d)
        self.w_atom_glb = nn.Linear(d, d)
        self.n_atom = nn.LayerNorm(d)

        # Fragment pooling + competition
        self.e_ctype = nn.Embedding(5, df)
        self.e_nbond = nn.Embedding(4, df)
        self.w_fnum = nn.Sequential(nn.Linear(7, df), nn.GELU(), nn.Linear(df, df))
        self.w_fcond = nn.Linear(d, df)
        self.w_fpool = nn.Linear(4 * d, df)
        self.n_f0 = nn.LayerNorm(df)
        self.f_blocks = nn.ModuleList(DiffBlock(df, heads, i, drop) for i in range(f_layers))
        self.n_fout = nn.LayerNorm(df)
        self.head = nn.Linear(df, N_ION_CH)
        nn.init.constant_(self.head.bias, -2.5)

        self.register_buffer("bit_shifts", torch.arange(8, dtype=torch.uint8))
        self.register_buffer("ch_off", torch.tensor(CH_OFFSETS, dtype=torch.float64))
        self.register_buffer("ch_act", torch.tensor(CH_ACTIVE, dtype=torch.bool))
        self.register_buffer("add_pos", torch.tensor(ADDUCT_POS, dtype=torch.long))

        if d % (heads * 2) or df % (heads * 2):
            raise ValueError("Both widths must be divisible by 2 * heads")
        self.encoder = AtomEncoder(self.d, atom_layers, heads, drop, distance=True)
        self.extra = nn.ModuleDict(
            {
                "boundary": DirectedBoundary(self.d, self.df),
                "relations": Relations(self.df, self.df),
            }
        )
        self.curves = curves
        if curves:
            self.kan_gine = BondKANGINE(self.gine)
            self.surv_kan = CutCost()
            self.atom_kan = FragmentProperties()

    def forward(self, batch):
        """Return intensity, theoretical m/z and allowed mask, each (batch, fragments, 20)."""
        dev = batch["af"].device
        B = len(batch["add"])
        A_max = batch["A_max"]
        K = batch["m_ret"].shape[1]

        # Edge aggregation in single precision.
        with torch.autocast("cuda", enabled=False):
            graph = self.kan_gine if self.curves else self.gine
            hg = graph(batch["af"], batch["src"], batch["dst"], batch["bt"])

        # Condition on adduct, polarity and collision energy.
        pol = self.add_pos[batch["add"]]
        cond = self.emb_add(batch["add"]) + self.emb_pol(pol) + self.w_ce(batch["ce"])

        # Atom attention with graph-distance bias.
        mask = active_atoms(batch)
        valid = F.pad(mask, (1, 0), value=True)
        states = hg.new_zeros((B, A_max + 1, self.d))
        states[:, 0] = cond
        states[batch["arow"], batch["apos"] + 1] = hg
        z = self.encoder(self.n_seq0(states) * valid[..., None], valid, batch)
        z = self.n_seq_out(z) * valid[..., None]
        g_mol = z[:, 0]
        h_seq_a = z[batch["arow"], batch["apos"] + 1]

        h_a = self.n_atom(
            hg.to(h_seq_a.dtype) + self.w_atom_seq(h_seq_a) + self.w_atom_glb(g_mol[batch["arow"]])
        )
        H_atom = torch.zeros(B, A_max, self.d, dtype=h_a.dtype, device=dev)
        H_atom[batch["arow"], batch["apos"]] = h_a
        mol_sum = H_atom.sum(1)

        # Combine retained, lost and cut atoms for each fragment.
        nb = (A_max + 7) // 8
        M_ret = (
            ((batch["m_ret"][:, :, :nb, None] >> self.bit_shifts) & 1)
            .reshape(B, K, nb * 8)[:, :, :A_max]
            .to(H_atom.dtype)
        )
        M_cut = (
            ((batch["m_cut"][:, :, :nb, None] >> self.bit_shifts) & 1)
            .reshape(B, K, nb * 8)[:, :, :A_max]
            .to(H_atom.dtype)
        )
        f_ok = batch["f_ok"]

        n_ret = M_ret.sum(-1, keepdim=True).clamp(min=1.0)
        n_mol = batch["n_atoms"][:, None, None].to(H_atom.dtype)
        n_lost = (n_mol - M_ret.sum(-1, keepdim=True)).clamp(min=1.0)
        n_cut = M_cut.sum(-1, keepdim=True).clamp(min=1.0)

        ret_sum = torch.bmm(M_ret, H_atom)
        ret_mean = ret_sum / n_ret
        ret_sqrt = ret_sum / n_ret.sqrt()
        lost_sqrt = (mol_sum[:, None, :] - ret_sum) / n_lost.sqrt()
        cut_mean = torch.bmm(M_cut, H_atom) / n_cut

        f_meta = batch["f_meta"]
        f_cno = batch["f_cno"]
        fm_f = batch["f_mass"].float()
        mm_f = batch["mol_mass"].float()[:, None].clamp(min=1.0)
        fnum = torch.stack(
            [
                fm_f / 500.0,
                fm_f / mm_f,
                f_cno[..., 0].float() / 20.0,
                f_cno[..., 1].float() / 5.0,
                f_cno[..., 2].float() / 10.0,
                f_meta[..., 2].float() / 50.0,
                f_meta[..., 3].float() / 100.0,
            ],
            dim=-1,
        )

        zf = (
            self.w_fpool(torch.cat([ret_mean, ret_sqrt, lost_sqrt, cut_mean], dim=-1))
            + self.e_ctype(f_meta[..., 0].long().clamp(0, 4))
            + self.e_nbond(f_meta[..., 1].long().clamp(0, 3))
            + self.w_fnum(fnum.to(H_atom.dtype))
            + self.w_fcond(g_mol)[:, None, :]
        )
        zf = zf + self.extra["boundary"](H_atom, M_ret, batch)
        zf = self.n_f0(zf) * f_ok[..., None]
        zf = self.extra["relations"](zf, M_ret, M_cut, batch)
        for blk in self.f_blocks:
            zf = blk(zf, f_ok)
        logits = self.head(self.n_fout(zf)).float()
        if self.curves:
            with torch.autocast("cuda", enabled=False):
                logits = (
                    logits
                    + self.surv_kan(pol, f_meta, f_ok)[..., None]
                    + self.atom_kan(fnum, pol, f_ok)[..., None]
                )

        # Each retained atom set has up to 20 ion channels.
        with torch.autocast("cuda", enabled=False):
            pred_mz = batch["f_mass"][..., None] + self.ch_off[batch["add"]][:, None, :]
            gate = self.ch_act[batch["add"]][:, None, :].expand(B, K, N_ION_CH).clone()
            gate &= f_ok[..., None]
            c_, n_, o_ = f_cno[..., 0], f_cno[..., 1], f_cno[..., 2]
            gate[..., 9] &= o_ >= 1
            gate[..., 10] &= o_ >= 1
            gate[..., 11] &= o_ >= 2
            gate[..., 12] &= o_ >= 3
            gate[..., 13] &= (c_ >= 1) & (o_ >= 1)
            gate[..., 14] &= (c_ >= 2) & (o_ >= 2)
            gate[..., 15] &= (c_ >= 1) & (o_ >= 2)
            gate[..., 16] &= n_ >= 1
            gate[..., 17] &= (c_ >= 2) & (o_ >= 1)
            gate[..., 18] &= (c_ >= 1) & (o_ >= 1)
            gate[..., 19] &= (c_ >= 1) & (o_ >= 2)
            pmz_lim = (batch["pmz"] - 1.5)[:, None, None]
            pred_ok = gate & (pred_mz >= 40.0) & (pred_mz < pmz_lim)
            pred_it = F.softplus(logits) * pred_ok.float()
        return pred_it, pred_mz, pred_ok

    @classmethod
    def from_checkpoint(cls, path):
        """Load an AtomDist EMA checkpoint on CPU. Keep exact float64 ion offsets."""
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["arch"] != "atomdist+boundary+relations":
            raise ValueError("Unsupported architecture")
        cfg = dict(ck["cfg"])
        cfg.pop("bpe_vocab_size", None)
        cfg["atom_layers"] = cfg.pop("s_lower") + cfg.pop("s_upper")
        curves = bool(ck.get("use_kan", False))
        if curves and not (ck["scalar_only"] and ck["bde_only"]):
            raise ValueError("Expected the scalar cut-cost model")
        model = cls(curves=curves, **cfg)
        # Some checkpoints store half-precision copies of constant tensors.
        # Only the parameters were learned. The duplicate GINE reference in the
        # curves branch shares parameters with the original graph layer.
        with torch.no_grad():
            for name, param in model.named_parameters():
                value = ck["ema"][name]
                if param.shape != value.shape:
                    raise ValueError("Unexpected parameter shape for " + name)
                param.copy_(value)
        return model.eval()
