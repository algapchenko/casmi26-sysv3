"""The three learned corrections used in the scalar PhysKAN model."""

import torch
import torch.nn.functional as F
from torch import nn


class BondRationalKAN(nn.Module):
    """Add a bond-specific rational correction to ReLU."""

    def __init__(self, n_bond_types=16):
        super().__init__()
        self.n_bt = int(n_bond_types)
        self.num = nn.Parameter(torch.zeros(self.n_bt, 4))
        self.den = nn.Parameter(torch.full((self.n_bt, 2), 0.35))

    def forward(self, x, bt):
        # x: (E, d) or (N, d), bt: (E,) long in [0, n_bt-1]
        xf = x.float()
        xc = xf.clamp(-6.0, 6.0)
        btc = bt.long().clamp(0, self.n_bt - 1)
        a = self.num[btc]  # (E, 4)
        b = self.den[btc]  # (E, 2)
        xc2 = xc * xc
        xc3 = xc2 * xc
        p = a[:, 0:1] + a[:, 1:2] * xc + a[:, 2:3] * xc2 + a[:, 3:4] * xc3
        q = 1.0 + (b[:, 0:1] * xc).abs() + (b[:, 1:2] * xc2).abs()
        out = F.relu(xf) + (p / q)
        return out.to(x.dtype)

    @torch.no_grad()
    def eval_curve(self, bt_id, x_grid):
        """Evaluate exact 1D activation curve phi_{bt}(x) on numpy grid `x_grid`."""
        xt = torch.as_tensor(x_grid, dtype=torch.float32, device=self.num.device)[:, None]
        bt = torch.full((len(x_grid),), int(bt_id), dtype=torch.long, device=self.num.device)
        return self.forward(xt, bt).squeeze(-1).cpu().numpy()


class BondKANGINE(nn.Module):
    """Reuse the graph branch with a different nonlinearity for each edge type."""

    def __init__(self, orig_gine):
        super().__init__()
        self.orig = orig_gine
        self.bond_kans = nn.ModuleList([BondRationalKAN(16) for _ in range(len(orig_gine.mlp))])

    def forward(self, af, src, dst, bt):
        g = self.orig
        h = (
            g.e_el(af[:, 0])
            + g.e_deg(af[:, 1])
            + g.e_nh(af[:, 2])
            + g.e_chg(af[:, 3])
            + g.e_ar(af[:, 4])
            + g.e_rg(af[:, 5])
            + g.e_rs(af[:, 6])
            + g.e_hyb(af[:, 7])
        )
        h = g.norm[0](h)
        if len(src):
            s2, d2 = torch.cat([src, dst]), torch.cat([dst, src])
            bt2 = torch.cat([bt, bt])
        for li, (eb, mlp, bkan) in enumerate(zip(g.eb, g.mlp, self.bond_kans)):
            agg = torch.zeros_like(h)
            if len(src):
                msg = bkan(h[s2] + eb(bt2), bt2)
                agg.index_add_(0, d2, msg.to(agg.dtype))
            h = g.norm[li + 1](h + g.dp(mlp((1.0 + g.eps[li]) * h + agg)))
        return h


class CutCost(nn.Module):
    """Add a learned bias indexed by polarity, cut type and heuristic cut cost."""

    def __init__(self):
        super().__init__()
        # The checkpoint also stores both grids from a separate energy experiment.
        self.register_buffer("ce_grid", torch.arange(10, 80, 10, dtype=torch.float32) / 70)
        self.register_buffer("knots_u", torch.linspace(-2.2, 1.4, 12))
        self.register_buffer("knots_bde", torch.linspace(0.0, 4.2, 8))
        self.w_surv_unk = nn.Parameter(torch.zeros(10, 8))

    def forward(self, pol, meta, valid):
        grp = meta[..., 0].long().clamp(0, 4) + pol[:, None] * 5
        cost = (meta[..., 3].float() / 25.0).clamp(0.0, 4.5)
        diff = cost[..., None] - self.knots_bde
        basis = torch.exp(-0.5 * diff * diff * (1.0 / 0.55**2))
        return (basis * self.w_surv_unk[grp]).sum(-1) * valid.float()


class FragmentProperties(nn.Module):
    """Sum seven curves over mass, mass fraction, C, N, O, atom count and cut cost."""

    def __init__(self):
        super().__init__()
        self.register_buffer("knots", torch.linspace(-0.05, 1.25, 10))
        self.w_scalar = nn.Parameter(torch.zeros(2, 7, 10))

    def forward(self, features, pol, valid):
        diff = features.float().clamp(-0.1, 1.4)[..., None] - self.knots
        basis = torch.exp(-0.5 * diff * diff * (1.0 / 0.16**2))
        return torch.einsum("bkvm,bvm->bk", basis, self.w_scalar[pol]) * valid.float()
