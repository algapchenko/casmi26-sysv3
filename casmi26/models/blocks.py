"""Graph layers, distance-biased attention and fragment relations."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..fragments import N_ELEM_CLS


class DiffAttn(nn.Module):
    """Differential attention with independent queries and keys and shared values."""

    def __init__(self, d, heads, layer, drop=0.1):
        super().__init__()
        self.h, self.dq, self.dv, self.drop = heads, d // heads // 2, d // heads, drop
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.lam0 = 0.8 - 0.6 * math.exp(-0.3 * layer)
        self.lq1, self.lk1, self.lq2, self.lk2 = (
            nn.Parameter(torch.randn(self.dq) * 0.1) for _ in range(4)
        )
        self.norm = nn.RMSNorm(self.dv)

    def forward(self, x, mask):
        B, L, d = x.shape
        q = self.q(x).view(B, L, 2 * self.h, self.dq).transpose(1, 2)
        k = self.k(x).view(B, L, 2 * self.h, self.dq).transpose(1, 2)
        v = self.v(x).view(B, L, self.h, self.dv).transpose(1, 2)
        p = self.drop if self.training else 0.0
        a1 = F.scaled_dot_product_attention(q[:, 0::2], k[:, 0::2], v, attn_mask=mask, dropout_p=p)
        a2 = F.scaled_dot_product_attention(q[:, 1::2], k[:, 1::2], v, attn_mask=mask, dropout_p=p)
        lam = (
            torch.exp((self.lq1 * self.lk1).sum().clamp(-6, 6))
            - torch.exp((self.lq2 * self.lk2).sum().clamp(-6, 6))
            + self.lam0
        )
        y = self.norm(a1 - lam * a2) * (1 - self.lam0)
        return self.o(y.transpose(1, 2).reshape(B, L, d))


class DiffBlock(nn.Module):
    def __init__(self, d, heads, layer, drop=0.1):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = DiffAttn(d, heads, layer, drop)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.dp = nn.Dropout(drop)

    def forward(self, x, mask):
        # mask: (B, L) bool
        m4 = mask[:, None, None, :]
        x = x + self.dp(self.attn(self.n1(x), m4))
        x = x + self.dp(self.ff(self.n2(x)))
        return x * mask[..., None]


class GINEBranch(nn.Module):
    """4-layer bond-aware GINE over heavy atoms (fp32 for exact scatter stability)."""

    def __init__(self, d, layers=4, drop=0.1):
        super().__init__()
        self.e_el = nn.Embedding(N_ELEM_CLS, d)
        self.e_deg = nn.Embedding(6, d)
        self.e_nh = nn.Embedding(5, d)
        self.e_chg = nn.Embedding(3, d)
        self.e_ar = nn.Embedding(2, d)
        self.e_rg = nn.Embedding(2, d)
        self.e_rs = nn.Embedding(6, d)
        self.e_hyb = nn.Embedding(5, d)
        self.eb = nn.ModuleList(nn.Embedding(16, d) for _ in range(layers))
        self.mlp = nn.ModuleList(
            nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            for _ in range(layers)
        )
        self.norm = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers + 1))
        self.eps = nn.Parameter(torch.zeros(layers))
        self.dp = nn.Dropout(drop)

    def forward(self, af, src, dst, bt):
        h = (
            self.e_el(af[:, 0])
            + self.e_deg(af[:, 1])
            + self.e_nh(af[:, 2])
            + self.e_chg(af[:, 3])
            + self.e_ar(af[:, 4])
            + self.e_rg(af[:, 5])
            + self.e_rs(af[:, 6])
            + self.e_hyb(af[:, 7])
        )
        h = self.norm[0](h)
        if len(src):
            s2, d2 = torch.cat([src, dst]), torch.cat([dst, src])
            bt2 = torch.cat([bt, bt])
        for level, (eb, mlp) in enumerate(zip(self.eb, self.mlp)):
            agg = torch.zeros_like(h)
            if len(src):
                msg = F.relu(h[s2] + eb(bt2))
                agg.index_add_(0, d2, msg)
            h = self.norm[level + 1](h + self.dp(mlp((1.0 + self.eps[level]) * h + agg)))
        return h


@torch.no_grad()
def path_buckets(batch):
    """0..6 for exact distances, 7 for further, 8 for the global token."""
    m = len(batch["add"])
    n = batch["A_max"]
    p = batch["apos"]
    i = batch["src"]
    j = batch["dst"]
    row = batch["arow"][i]
    s = p[i]
    t = p[j]
    edge = torch.zeros((m, n, n), device=p.device, dtype=torch.long)
    edge[row, s, t] = batch["bt"] + 1
    edge[row, t, s] = batch["bt"] + 1
    eye = torch.eye(n, device=p.device)[None]
    a = (edge > 0).float() + eye
    reach = eye.expand_as(a)
    out = 1 - reach.long()
    for _ in range(6):
        reach = torch.bmm(reach.float(), a) > 0
        out += ~reach
    return F.pad(out, (1, 0, 1, 0), value=8), F.pad(edge, (1, 0, 1, 0))


class AtomEncoder(nn.Module):
    """Use graph distance and direct bond type as attention biases."""

    def __init__(self, width, layers, heads, drop, distance=True):
        super().__init__()
        self.layers = nn.ModuleList([DiffBlock(width, heads, i, drop) for i in range(layers)])
        self.distance = distance
        self.heads = heads
        if distance:
            self.dist = nn.Embedding(9, heads)
            self.bond = nn.Embedding(17, heads, padding_idx=0)
            with torch.no_grad():
                slope = torch.linspace(0.8, 0.0, heads)
                self.dist.weight[:8].copy_(-torch.arange(8).float()[:, None] * slope[None, :])
                self.dist.weight[8].zero_()
                self.bond.weight.zero_()

    def forward(self, x, valid, batch, pair_bias=None):
        if not self.distance:
            assert pair_bias is None
            for layer in self.layers:
                x = layer(x, valid)
            return x
        d, e = path_buckets(batch)
        bias = (self.dist(d) + self.bond(e)).permute(0, 3, 1, 2).contiguous()
        if pair_bias is not None:
            bias = bias + F.pad(pair_bias, (1, 0, 1, 0))
        bias = bias.masked_fill(~valid[:, None, None, :], -1.0e4)
        for layer in self.layers:
            # Bias shared between layers. Leave the local differential attention and FFN unchanged.
            x = x + layer.dp(layer.attn(layer.n1(x), bias))
            x = (x + layer.dp(layer.ff(layer.n2(x)))) * valid[..., None]
        return x


class DirectedBoundary(nn.Module):
    """A directed message for each bond between the retained part and its complement."""

    def __init__(self, d, df, width=96):
        super().__init__()
        self.left = nn.Linear(d, width)
        self.right = nn.Linear(d, width)
        self.bond = nn.Embedding(16, width)
        self.transform = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.LayerNorm(width))
        self.out = nn.Linear(width, df, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, H, ret, b):
        src = b["src"]
        dst = b["dst"]
        rows = b["arow"][src]
        pos = b["apos"]
        if not len(src):
            return 0.0
        # Keep the identities of both sides of each broken bond.
        s = pos[src]
        t = pos[dst]
        B = H.shape[0]
        left = self.left(H)
        right = self.right(H)
        edge = self.bond(b["bt"])
        direct = self.transform(left[rows, s] + right[rows, t] + edge)
        reverse = self.transform(left[rows, t] + right[rows, s] + edge)
        # Two directed rows per undirected edge, indexed by graph-local edge number.
        with torch.no_grad():
            counts = torch.bincount(rows, minlength=B)
            offset = counts.cumsum(0) - counts
            j = torch.arange(len(rows), device=rows.device) - offset[rows]
            size = int(counts.max().item())
            a = torch.zeros((B, size), device=rows.device, dtype=torch.long)
            c = torch.zeros_like(a)
            a[rows, j] = s
            c[rows, j] = t
            inside = ret.gather(2, a[:, None, :].expand(-1, ret.size(1), -1))
            outside = ret.gather(2, c[:, None, :].expand(-1, ret.size(1), -1))
            m = inside - outside
        messages = direct.new_zeros((B, size, direct.size(-1) * 2))
        messages[rows, j] = torch.cat([direct, reverse], 1)
        v, w = messages.chunk(2, -1)
        pooled = torch.bmm(m.clamp_min(0.0), v) + torch.bmm((-m).clamp_min(0.0), w)
        return self.out(pooled / m.abs().sum(-1, keepdim=True).clamp_min(1.0).sqrt())


def active_atoms(batch):
    return (
        torch.arange(batch["A_max"], device=batch["af"].device)[None, :] < batch["n_atoms"][:, None]
    )


class Readout(nn.Module):
    """Multihead attention with either typed support masks or additive biases."""

    def __init__(self, d, src_dim, width=40, heads=4):
        super().__init__()
        self.h = heads
        self.w = width
        self.q = nn.Linear(d, heads * width, bias=False)
        self.kv = nn.Linear(src_dim, heads * width * 2, bias=False)
        self.out = nn.Linear(heads * width, d, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, z, memory, mask, valid):
        b, t = z.shape[:2]
        s = memory.shape[1]
        h = self.h
        d = self.w
        q = self.q(z).view(b, t, h, d).transpose(1, 2)
        k, v = self.kv(memory).view(b, s, 2, h, d).permute(2, 0, 3, 1, 4).unbind(0)
        if mask.dtype != torch.bool:
            mask = mask.to(q.dtype)
        # Fully masked heads (e.g. no atoms lost) receive zero output in SDPA.
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return (z + self.out(y.transpose(1, 2).reshape(b, t, h * d))) * valid[..., None]


class Relations(Readout):
    """Attend to subfragments, parents, common boundaries, and matching neutral masses."""

    def forward(self, z, ret, cut, batch):
        n = ret.sum(-1)
        shared = torch.bmm(ret, ret.transpose(1, 2))
        smaller = n[:, None, :] < n[:, :, None]
        child = (shared == n[:, None, :]) & smaller
        same_boundary = torch.bmm(cut, cut.transpose(1, 2)) > 0
        m = batch["f_mass"]
        same_mass = (m[:, None, :] - m[:, :, None]).abs() < 0.005
        mask = torch.stack([child, child.transpose(1, 2), same_boundary, same_mass], 1)
        mask &= batch["f_ok"][:, None, None, :]
        mask &= ~torch.eye(n.size(1), device=n.device, dtype=torch.bool)[None, None]
        return super().forward(z, z, mask, batch["f_ok"])
