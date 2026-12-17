"""Figures of the write-up in README.md (figures/fig1 ... fig5).

    python scripts/writeup_figures.py

Reads data/submissions.csv, data/fragment_example.json and
data/physkan_curves.json, writes figures/fig*.png. All figures are 1792 px
wide, light surface, one type family, blue as the main hue and orange as the
second one.

data/fragment_example.json comes from scripts/writeup_fragment_example.py
(public example: CASMI 2022, compound 125). data/physkan_curves.json holds the
learned curves exported from the 7M-parameter PhysKAN-v2 test model.
"""
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "figures"

W, H, DPI = 1792, 1008, 160

INK = "#191919"        # primary text
INK2 = "#666666"       # secondary text, reference line
GRID = "#e7e7e7"       # hairline grid
AXIS = "#c2c2c2"       # baseline, neutral box border
SURFACE = "#ffffff"
BLUE = "#257de0"       # categorical slot 1: my own pipeline
ORANGE = "#f47230"     # categorical slot 2: public notebook
TINT = "#eef5fd"       # box fill for the network families
TINT_EDGE = "#9dc8f7"
PLANE = "#f9f9f9"      # box fill for the neutral steps

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "none"


def px(points_in_px):
    """Font size given in pixels of the final image -> matplotlib points."""
    return points_in_px * 72.0 / DPI


def canvas(height=H):
    fig = plt.figure(figsize=(W / DPI, height / DPI), dpi=DPI, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(height, 0)
    ax.axis("off")
    return fig, ax


def header(ax, title, subtitle):
    ax.text(64, 76, title, fontsize=px(44), fontweight="bold", color=INK, va="center")
    ax.text(64, 130, subtitle, fontsize=px(26), color=INK2, va="center")


# --------------------------------------------------------------------------- #
# Figure 1: how one query is answered
# --------------------------------------------------------------------------- #
def box(ax, x, y, w, h, number, title, lines, tinted=False, foot=None):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0,rounding_size=14",
            facecolor=TINT if tinted else PLANE,
            edgecolor=TINT_EDGE if tinted else AXIS,
            linewidth=1.2,
        )
    )
    cx, cy = x + 46, y + 48
    ax.add_patch(Circle((cx, cy), 21, facecolor=BLUE, edgecolor="none"))
    ax.text(cx, cy + 1, str(number), fontsize=px(25), fontweight="bold",
            color="#ffffff", ha="center", va="center")
    ax.text(x + 82, cy, title, fontsize=px(33), fontweight="bold", color=INK, va="center")
    for i, line in enumerate(lines):
        ax.text(x + 28, y + 106 + i * 41, line, fontsize=px(27), color=INK, va="center")
    if foot:
        ax.text(x + 28, y + h - 36, foot, fontsize=px(23), color=INK2, va="center")


def arrow(ax, x, y0, y1):
    ax.add_patch(
        FancyArrowPatch(
            (x, y0), (x, y1),
            arrowstyle="->,head_length=0.55,head_width=0.32",
            mutation_scale=22, linewidth=1.5, color=INK2, shrinkA=0, shrinkB=0,
        )
    )


def figure_pipeline():
    fig, ax = canvas(height=1000)
    header(
        ax,
        "How one query is answered",
        "In: the spectra of one unknown molecule, its precursor mass and adduct.   "
        "Out: 25 structures, best first.",
    )

    left, right, gap = 64, W - 64, 30
    full = right - left
    third = (full - 2 * gap) / 3
    xs = [left + i * (third + gap) for i in range(3)]
    centres = [x + third / 2 for x in xs]

    y1, h1 = 172, 198
    y2, h2 = y1 + h1 + 50, 280
    y3, h3 = y2 + h2 + 50, 198

    box(ax, left, y1, full, h1, 1, "Search by mass", [
        "Every structure within ±12 ppm of the neutral mass, from PubChem (110M structures) and natural-product databases.",
        "Usually several thousand candidates. Fast models score all of them and keep a few hundred.",
    ])
    box(ax, xs[0], y2, third, h2, 2, "Predict the spectrum", [
        "A graph network turns a candidate",
        "into a spectrum: 320 bond-cut",
        "fragments × 20 ion types.",
    ], tinted=True, foot="4 networks × 20M parameters")
    box(ax, xs[1], y2, third, h2, 3, "Compare directly", [
        "Cross-attention between the",
        "measured peaks and the",
        "candidate's fragments.",
    ], tinted=True, foot="5 networks × 27M parameters")
    box(ax, xs[2], y2, third, h2, 4, "Use related molecules", [
        "Library spectra of up to three",
        "similar molecules, aligned atom",
        "by atom, serve as a hint.",
    ], tinted=True, foot="2 networks × 20M parameters")
    box(ax, left, y3, full, h3, 5, "Combine, and protect the first answer", [
        "Bring every family's scores to a common scale and add them up. Merge tautomers into one answer.",
        "The top two may swap only when at least 5 of 6 model families agree.",
    ])

    for c in centres:
        arrow(ax, c, y1 + h1 + 8, y2 - 8)
        arrow(ax, c, y2 + h2 + 8, y3 - 8)

    fig.savefig(OUT / "fig1_pipeline.png", dpi=DPI, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 2: public vs private for every scored submission
# --------------------------------------------------------------------------- #
def figure_public_private():
    d = pd.read_csv(DATA / "submissions.csv")
    pub = d[d.series == "public_stack"]
    own = d[d.series != "public_stack"]
    r = np.corrcoef(own.public, own.private)[0, 1]

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=SURFACE)
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, W)
    bg.set_ylim(H, 0)
    bg.axis("off")
    header(
        bg,
        "My own pipeline kept its score on private. The public notebook lost 0.15.",
        f"Public vs private MRR@25 for all {len(d)} scored submissions.",
    )

    # square plot on the left
    side = 690
    x0, ytop = 150, 188
    ax = fig.add_axes([x0 / W, 1 - (ytop + side) / H, side / W, side / H])
    lo, hi = 0.10, 0.56
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_facecolor(SURFACE)
    ticks = [0.1, 0.2, 0.3, 0.4, 0.5]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(length=0, labelsize=px(23), labelcolor=INK2, pad=8)
    ax.grid(True, color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(1.0)
    ax.set_xlabel("Public leaderboard", fontsize=px(24), color=INK2, labelpad=12)
    ax.set_ylabel("Private leaderboard", fontsize=px(24), color=INK2, labelpad=12)

    ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1.5, dashes=(6, 4), zorder=1)
    ax.text(0.155, 0.176, "private = public", fontsize=px(21), color=INK2,
            rotation=45, rotation_mode="anchor", ha="left", va="bottom")

    dot = dict(s=78, edgecolors=SURFACE, linewidths=1.3, zorder=3)
    ax.scatter(own.public, own.private, color=BLUE, **dot)
    ax.scatter(pub.public, pub.private, color=ORANGE, **dot)

    picks = d[d.selected == 1]
    ax.scatter(picks.public, picks.private, s=430, facecolors="none",
               edgecolors=INK, linewidths=2.0, zorder=4)
    own_pick = picks[picks.series != "public_stack"].iloc[0]
    pub_pick = picks[picks.series == "public_stack"].iloc[0]
    note = dict(fontsize=px(23), fontweight="bold", color=INK, zorder=5)
    line = dict(arrowstyle="-", color=INK, linewidth=1.2, shrinkA=2, shrinkB=11)
    ax.annotate("Pick 1", xy=(own_pick.public, own_pick.private), xytext=(0.335, 0.497),
                ha="right", va="center", arrowprops=line, **note)
    ax.annotate("Pick 2", xy=(pub_pick.public, pub_pick.private), xytext=(0.497, 0.287),
                ha="center", va="center", arrowprops=line, **note)

    # key and the two picks on the right
    kx = 1010
    y = 250

    def key_dot(yy, color):
        bg.add_patch(Circle((kx + 12, yy), 11, facecolor=color, edgecolor="none"))

    def row(yy, text, weight="normal", color=INK, size=27, dx=40):
        bg.text(kx + dx, yy, text, fontsize=px(size), fontweight=weight, color=color, va="center")

    key_dot(y, BLUE)
    row(y, f"My own pipeline, {len(own)} runs", "bold")
    row(y + 40, f"Public and private agree: correlation {r:.2f}.", color=INK2, size=24)
    y += 118
    key_dot(y, ORANGE)
    row(y, f"Public notebook with my models on top, {len(pub)} runs", "bold")
    row(y + 40, "0.47 to 0.54 on public, 0.37 to 0.39 on private.", color=INK2, size=24)

    y += 150
    bg.add_line(Line2D([kx, W - 64], [y - 52, y - 52], color=GRID, linewidth=1.2))
    row(y, "The two final picks", "bold", size=28, dx=0)
    bg.text(kx + 500, y, "Public", fontsize=px(22), color=INK2, va="center", ha="right")
    bg.text(kx + 640, y, "Private", fontsize=px(22), color=INK2, va="center", ha="right")

    def pick_row(yy, name, color, p):
        key_dot(yy, color)
        row(yy, name)
        bg.text(kx + 500, yy, f"{p.public:.3f}", fontsize=px(26), color=INK, va="center", ha="right")
        bg.text(kx + 640, yy, f"{p.private:.3f}", fontsize=px(26), fontweight="bold",
                color=INK, va="center", ha="right")

    pick_row(y + 58, "Pick 1: my own pipeline", BLUE, own_pick)
    pick_row(y + 110, "Pick 2: public notebook", ORANGE, pub_pick)

    y += 230
    bg.add_line(Line2D([kx, W - 64], [y - 52, y - 52], color=GRID, linewidth=1.2))
    best = own.sort_values("private", ascending=False).iloc[0]
    row(y, "Not picked", "bold", size=28, dx=0)
    key_dot(y + 58, BLUE)
    row(y + 58, "My best run on private")
    bg.text(kx + 500, y + 58, f"{best.public:.3f}", fontsize=px(26), color=INK, va="center", ha="right")
    bg.text(kx + 640, y + 58, f"{best.private:.3f}", fontsize=px(26), fontweight="bold",
            color=INK, va="center", ha="right")

    fig.savefig(OUT / "fig2_public_private.png", dpi=DPI, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Shared helpers for the two data figures below
# --------------------------------------------------------------------------- #
def axes_px(fig, x, y, w, h, height):
    """Axes placed by pixel box (x, y from the top-left corner of the image)."""
    return fig.add_axes([x / W, 1 - (y + h) / height, w / W, h / height])


def quiet(ax, grid_axis="y"):
    ax.set_facecolor(SURFACE)
    ax.tick_params(length=0, labelsize=px(21), labelcolor=INK2, pad=7)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(1.0)


# --------------------------------------------------------------------------- #
# Figure 3: which measured peaks the fragment list can reach
# --------------------------------------------------------------------------- #
def draw_molecule(smiles, kept, size=1300):
    """RDKit drawing with the kept atoms tinted. Returns image and the cut bonds' end points."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(mol)
    kept = set(kept)
    inner, cuts = [], []
    for b in mol.GetBonds():
        a, c = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if a in kept and c in kept:
            inner.append(b.GetIdx())
        elif (a in kept) != (c in kept):
            cuts.append((a, c))
    pen = rdMolDraw2D.MolDraw2DCairo(size, size)
    opt = pen.drawOptions()
    opt.useBWAtomPalette()
    opt.padding = 0.04
    opt.bondLineWidth = 5.0
    opt.highlightBondWidthMultiplier = 8
    opt.continuousHighlight = True
    opt.fillHighlights = True
    opt.setHighlightColour((0.714, 0.835, 0.973))          # blue 150
    pen.DrawMolecule(mol, highlightAtoms=sorted(kept), highlightBonds=inner,
                     highlightAtomRadii={a: 0.3 for a in kept})
    xy = [np.array(list(pen.GetDrawCoords(i))) / size for i in range(mol.GetNumAtoms())]
    pen.FinishDrawing()
    img = plt.imread(io.BytesIO(pen.GetDrawingText()), format="png")
    return img, [(xy[a], xy[c]) for a, c in cuts]


def figure_fragments():
    d = json.loads((DATA / "fragment_example.json").read_text(encoding="utf-8"))
    mz, it, group = np.array(d["mz"]), np.array(d["intensity"]), np.array(d["group"])
    reach = np.array(d["reach"])
    n_frag, n_last = d["fragment_number"], d["last_new_fragment"]
    n160, n320 = int(reach[159]), int(reach[-1])
    height = 1010

    fig = plt.figure(figsize=(W / DPI, height / DPI), dpi=DPI, facecolor=SURFACE)
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, W)
    bg.set_ylim(height, 0)
    bg.axis("off")
    header(
        bg,
        "The model can only predict a peak that one of its fragments reaches",
        f"One molecule with a known answer: which of its {len(mz)} measured peaks the fragment list reaches by mass.",
    )

    # left: the molecule and the fragment that opens the second peak
    bg.text(64, 208, f"Fragment {n_frag}", fontsize=px(30), fontweight="bold", color=INK, va="center")
    bg.text(64, 250, "Two cuts in one ring.", fontsize=px(25), color=INK2, va="center")
    img, cuts = draw_molecule(d["smiles"], d["kept_atoms"])
    side = 520
    ax = axes_px(fig, 54, 272, side, side, height)
    ax.imshow(img, extent=[0, 1, 1, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.axis("off")
    for a, c in cuts:
        mid, v = (a + c) / 2, (c - a)
        nrm = np.array([-v[1], v[0]]) / np.linalg.norm(v) * 0.036
        seg = np.column_stack([mid - nrm, mid + nrm])
        ax.plot(*seg, color=SURFACE, lw=5.2, solid_capstyle="round")
        ax.plot(*seg, color=ORANGE, lw=3.0, solid_capstyle="round")
    kx = 64
    bg.add_patch(FancyBboxPatch((kx, 812), 30, 18, boxstyle="round,pad=0,rounding_size=5",
                                facecolor="#b6d5f8", edgecolor="none"))
    bg.text(kx + 42, 821, f"{len(d['kept_atoms'])} atoms stay in the fragment", fontsize=px(23), color=INK, va="center")
    bg.add_line(Line2D([kx + 2, kx + 28], [858, 858], color=ORANGE, linewidth=3.0, solid_capstyle="round"))
    bg.text(kx + 42, 858, "bonds that are cut", fontsize=px(23), color=INK, va="center")

    bg.add_line(Line2D([640, 640], [186, 884], color=GRID, linewidth=1.2))
    bg.text(64, height - 62, "Example: CASMI 2022, compound 125.", fontsize=px(19), color=INK2, va="center")
    bg.text(64, height - 36, "Data: Goldman et al., Zenodo 8151490, CC BY 4.0.", fontsize=px(19), color=INK2, va="center")

    # right, top: the measured spectrum, coloured by what the list can reach
    rx, rw = 700, W - 64 - 700
    bg.text(rx, 208, "The measured spectrum", fontsize=px(30), fontweight="bold", color=INK, va="center")
    colours = {0: INK, 1: BLUE, 2: AXIS}
    labels = [
        (0, f"within reach of the first 160:  {n160} peak"),
        (1, f"only with 320:  {n320 - n160} peaks"),
        (2, f"out of reach:  {int((group == 2).sum())}"),
    ]
    lx = rx
    for g, text in labels:
        bg.add_line(Line2D([lx, lx + 26], [254, 254], color=colours[g], linewidth=4.0, solid_capstyle="butt"))
        t = bg.text(lx + 36, 254, text, fontsize=px(23), color=INK, va="center")
        fig.canvas.draw()
        lx = t.get_window_extent().x1 + 44
    ax = axes_px(fig, rx, 286, rw, 190, height)
    quiet(ax, grid_axis="y")
    ax.grid(False)
    for g in (2, 1, 0):
        m = group == g
        ax.vlines(mz[m], 0, it[m], color=colours[g], linewidth=1.25)
    ax.set_xlim(45, 305)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([])
    ax.set_xticks([50, 100, 150, 200, 250, 300])
    top = int(np.argmax(it))
    ax.text(mz[top] + 4, 0.93, f"m/z {mz[top]:.3f}", fontsize=px(22), fontweight="bold", color=INK, va="center")
    k = d["new_peak"]
    ax.annotate(f"m/z {mz[k]:.3f}, opened by fragment {n_frag}", xy=(mz[k], it[k] + 0.03), xytext=(mz[k] - 2, 0.50),
                ha="right", va="center", fontsize=px(22), fontweight="bold", color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, linewidth=1.1, shrinkA=3, shrinkB=1,
                                relpos=(1.0, 0.3)))
    bg.text(rx + rw / 2, 528, "m/z", fontsize=px(21), color=INK2, va="center", ha="center")

    # right, bottom: peaks within reach against the length of the list
    bg.text(rx, 588, "Peaks within reach as the list grows", fontsize=px(30), fontweight="bold", color=INK, va="center")
    ax = axes_px(fig, rx, 624, rw, 200, height)
    quiet(ax, grid_axis="y")
    x = np.arange(len(reach) + 1)
    y = np.r_[0, reach]
    ax.step(x[160:], y[160:], where="post", color=BLUE, linewidth=1.6, solid_capstyle="round")
    ax.step(x[:161], y[:161], where="post", color=INK, linewidth=1.6, solid_capstyle="round")
    ax.set_xlim(0, 334)
    ax.set_ylim(-2.5, 52)
    ax.set_xticks([0, 80, 160, 240, 320])
    ax.set_yticks([0, 20, 40])
    for xv, label in ((160, "old limit"), (320, "new limit")):
        ax.plot([xv, xv], [-2.5, 52], color=INK2, linewidth=0.95, dashes=(5, 4), zorder=1)
        ax.text(xv - 4, 51.5, label, fontsize=px(21), color=INK2, ha="right", va="top")
    dot = dict(s=62, edgecolors=SURFACE, linewidths=1.3, zorder=4)
    ax.scatter([160], [reach[159]], color=INK, **dot)
    ax.scatter([n_frag, n_last], [reach[n_frag - 1], reach[n_last - 1]], color=BLUE, **dot)
    note = dict(fontsize=px(22), fontweight="bold", color=INK, va="center")
    ax.text(160 - 5, reach[159] + 6.5, f"{n160} peak", ha="right", **note)
    ax.text(n_frag - 5, reach[n_frag - 1] + 6.5, f"{reach[n_frag - 1]} at fragment {n_frag}", ha="right", **note)
    ax.text(n_last - 7, reach[n_last - 1] + 0.5, f"{n320} at fragment {n_last}", ha="right", **note)
    bg.text(rx + rw / 2, 880, "fragments in the list, cheapest cuts first", fontsize=px(21), color=INK2,
            va="center", ha="center")

    # the consequence for the ranking
    bg.add_patch(FancyBboxPatch((rx, 918), rw, 62, boxstyle="round,pad=0,rounding_size=12",
                                facecolor=TINT, edgecolor=TINT_EDGE, linewidth=1.2))
    bg.text(rx + 26, 949, "The right molecule among its 211 candidates:", fontsize=px(25), color=INK, va="center")
    bg.text(rx + rw - 26, 949, "20th with 160 fragments,  1st with 320", fontsize=px(25), fontweight="bold",
            color=INK, va="center", ha="right")

    fig.savefig(OUT / "fig3_fragments.png", dpi=DPI, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 4: what the learnable curves look like after training
# --------------------------------------------------------------------------- #
def figure_curves():
    d = json.loads((DATA / "physkan_curves.json").read_text(encoding="utf-8"))
    bond, atom = d["bond_kan"], d["atom_kan"]
    height = 846

    fig = plt.figure(figsize=(W / DPI, height / DPI), dpi=DPI, facecolor=SURFACE)
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, W)
    bg.set_ylim(height, 0)
    bg.axis("off")
    header(
        bg,
        "What the learnable curves look like after training",
        "Each solid line is one learned function inside the forward network. "
        "Dashed grey: what a standard network has in its place.",
    )

    left, gap = 64, 58
    pw = (W - 2 * left - 3 * gap) / 4
    xs = [left + i * (pw + gap) for i in range(4)]
    y_title, y_unit, y_ax, h_ax = 204, 246, 270, 300
    pad = 62                                  # room for the y tick labels

    def panel(i, title, unit, xlabel, reading):
        bg.text(xs[i], y_title, title, fontsize=px(28), fontweight="bold", color=INK, va="center")
        bg.text(xs[i], y_unit, unit, fontsize=px(21), color=INK2, va="center")
        ax = axes_px(fig, xs[i] + pad, y_ax, pw - pad, h_ax, height)
        quiet(ax)
        bg.text(xs[i] + pad + (pw - pad) / 2, y_ax + h_ax + 66, xlabel, fontsize=px(21), color=INK2,
                va="center", ha="center")
        for j, line in enumerate(reading):
            bg.text(xs[i], y_ax + h_ax + 126 + j * 36, line, fontsize=px(24), color=INK, va="center")
        return ax

    ref = dict(color=INK2, linewidth=0.95, dashes=(5, 4), zorder=2)
    main = dict(linewidth=1.5, solid_capstyle="round", zorder=3)

    def key(ax, rows, x0=0.05, y0=0.93, dy=0.105):
        for j, (colour, dashed, text) in enumerate(rows):
            yy = y0 - j * dy
            style = dict(ref) if dashed else dict(color=colour, linewidth=1.5)
            style.pop("zorder", None)
            ax.plot([x0, x0 + 0.09], [yy, yy], transform=ax.transAxes, **style)
            ax.text(x0 + 0.12, yy, text, transform=ax.transAxes, fontsize=px(21), color=INK, va="center")

    # 1. the activation itself, for two kinds of bond
    ax = panel(0, "Activation by bond type", "output", "input, first message-passing layer",
               ["A plain single bond gets a bent", "curve. A conjugated double", "bond stays close to ReLU."])
    x = np.array(bond["x"])
    single = np.array(bond["Single (acyclic, non-conj) [id=0]"]["L0"])
    double = np.array(bond["Double (acyclic, conj) [id=9]"]["L0"])
    ax.plot(x, bond["relu"], **ref)
    ax.plot(x, double, color=ORANGE, **main)
    ax.plot(x, single, color=BLUE, **main)
    ax.set_xlim(-3.6, 3.6)
    ax.set_ylim(-0.35, 3.7)
    ax.set_xticks([-3, 0, 3])
    ax.set_yticks([0, 1, 2, 3])
    key(ax, [(BLUE, False, "single bond"), (ORANGE, False, "conjugated double"), (None, True, "ReLU")])

    bonus = "added to the fragment's score"
    lim = (-0.92, 0.46)
    ticks = [-0.8, -0.4, 0.0, 0.4]

    def bonus_axes(ax, x0, x1, xticks):
        ax.plot([x0, x1], [0, 0], **ref)
        ax.set_xlim(x0, x1)
        ax.set_ylim(*lim)
        ax.set_xticks(xticks)
        ax.set_yticks(ticks)
        ax.set_yticklabels(["−0.8", "−0.4", "0", "+0.4"])

    t = np.array(atom["t"])

    # 2. nitrogen count, the two ion modes
    ax = panel(1, "Nitrogens in the fragment", bonus, "nitrogen atoms",
               ["One or two help in positive", "mode, where nitrogen holds", "the proton."])
    n_pos, n_neg = np.array(atom["N_count (0..5) [POS]"]), np.array(atom["N_count (0..5) [NEG]"])
    bonus_axes(ax, -0.25, 5.25, [0, 1, 2, 3, 4, 5])
    ax.plot(t * 5, n_neg, color=ORANGE, **main)
    ax.plot(t * 5, n_pos, color=BLUE, **main)
    whole = np.arange(6)
    dot = dict(s=46, edgecolors=SURFACE, linewidths=1.2, zorder=4)
    ax.scatter(whole, np.interp(whole, t * 5, n_neg), color=ORANGE, **dot)
    ax.scatter(whole, np.interp(whole, t * 5, n_pos), color=BLUE, **dot)
    key(ax, [(BLUE, False, "positive mode"), (ORANGE, False, "negative mode")], y0=0.28)

    # 3. share of the molecule's mass
    ax = panel(2, "Share of the molecule", bonus, "fragment mass ÷ molecule mass",
               ["Pieces near half of the", "molecule are favoured,", "tiny ones are not."])
    bonus_axes(ax, 0, 1, [0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.plot(t, atom["mass_ratio (0..1) [POS]"], color=BLUE, **main)

    # 4. cost of the cut
    ax = panel(3, "Cost of the cut", bonus, "cut cost, hand-set scale",
               ["Cheap cuts get a bonus,", "costly ones a penalty."])
    bonus_axes(ax, 0, 4, [0, 1, 2, 3, 4])
    ax.plot(t * 4, atom["BDE_score (0..4) [POS]"], color=BLUE, **main)

    bg.text(left, height - 36, "Curves read from the 7M-parameter test model, trained with them from the first step. Positive ion mode unless marked.",
            fontsize=px(20), color=INK2, va="center")

    fig.savefig(OUT / "fig4_curves.png", dpi=DPI, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figure 5: how the forward network reads one molecule
# --------------------------------------------------------------------------- #
BLUE_150 = "#b6d5f8"
NEUTRAL = "#8c8c8c"     # bonds and atom outlines that carry no emphasis
RAMP = ["#4f97e6", "#86b8ef", "#b9d6f6", "#e1eefc"]   # one hue, near -> far


def molecule_graph(smiles):
    """Atoms, bonds and bond distances of one molecule, laid out flat by RDKit."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(mol)
    conf = mol.GetConformer()
    xy = np.array([[conf.GetAtomPosition(i).x, -conf.GetAtomPosition(i).y]
                   for i in range(mol.GetNumAtoms())])
    xy = xy - xy.mean(0)
    _, _, vt = np.linalg.svd(xy, full_matrices=False)      # long axis -> horizontal
    xy = xy @ vt.T
    kek = Chem.Mol(mol)
    Chem.Kekulize(kek, clearAromaticFlags=True)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondTypeAsDouble()))
             for b in kek.GetBonds()]
    aromatic = {(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds() if b.GetIsAromatic()}
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    return xy, symbols, bonds, aromatic, Chem.GetDistanceMatrix(mol).astype(int)


def fit(xy, x, y, w, h):
    """Scale the layout into a pixel box, centred."""
    span = xy.max(0) - xy.min(0)
    s = min(w / span[0], h / span[1])
    mid = (xy.max(0) + xy.min(0)) / 2
    return (xy - mid) * s + np.array([x + w / 2, y + h / 2])


def draw_bonds(ax, P, bonds, colour, lw=1.15, only=None, zorder=2):
    for a, c, order in bonds:
        if only is not None and not only(a, c):
            continue
        p, q = P[a], P[c]
        v = q - p
        n = np.array([-v[1], v[0]]) / np.linalg.norm(v)
        col = colour(a, c) if callable(colour) else colour
        for s in ((-3.4, 3.4) if order == 2 else (0.0,)):
            ax.add_line(Line2D([p[0] + n[0] * s, q[0] + n[0] * s], [p[1] + n[1] * s, q[1] + n[1] * s],
                               color=col, linewidth=lw, solid_capstyle="round", zorder=zorder))


def draw_atoms(ax, P, symbols, fill, edge, ink, r=13, lw=1.3):
    for i, s in enumerate(symbols):
        ax.add_patch(Circle(P[i], r, facecolor=fill[i], edgecolor=edge[i], linewidth=lw, zorder=5))
        if s != "C":
            ax.text(P[i][0], P[i][1] + 0.5, s, fontsize=px(17), fontweight="bold", color=ink[i],
                    ha="center", va="center", zorder=6)


def message(ax, P, a, c, colour, size=11.0):
    """Small triangle at the middle of the bond, pointing from atom a to atom c."""
    v = P[c] - P[a]
    u = v / np.linalg.norm(v)
    n = np.array([-u[1], u[0]])
    m = (P[a] + P[c]) / 2
    tri = np.array([m + u * size, m - u * size * 0.7 + n * size * 0.8, m - u * size * 0.7 - n * size * 0.8])
    ax.add_patch(plt.Polygon(tri, closed=True, facecolor=colour, edgecolor=SURFACE, linewidth=0.9, zorder=4))


def figure_model():
    smiles = "NC(Cc1c[nH]c2ccccc12)C(=O)O"          # tryptophan
    xy, sym, bonds, aromatic, dist = molecule_graph(smiles)
    n = len(sym)
    focus = 3                                        # ring carbon that carries the side chain
    kept = set(range(2, 12))                         # cut between the two chain carbons
    cut = (1, 2)
    height = 900

    fig, ax = canvas(height=height)
    header(
        ax,
        "How the forward network reads one molecule",
        "In: a candidate structure, the adduct and the collision energy.   "
        "Out: a height for every peak the molecule can give.",
    )

    left, gap = 64, 46
    pw = (W - 2 * left - 3 * gap) / 4
    xs = [left + i * (pw + gap) for i in range(4)]
    y_title, y_sub, y_art, h_art = 206, 248, 284, 290
    y_key, y_text, y_pill = y_art + h_art + 38, y_art + h_art + 96, y_art + h_art + 228

    def panel(i, title, sub, lines, pill=None):
        cx, cy = xs[i] + 21, y_title
        ax.add_patch(Circle((cx, cy), 21, facecolor=BLUE, edgecolor="none"))
        ax.text(cx, cy + 1, str(i + 1), fontsize=px(25), fontweight="bold", color="#ffffff",
                ha="center", va="center")
        ax.text(xs[i] + 56, y_title, title, fontsize=px(29), fontweight="bold", color=INK, va="center")
        ax.text(xs[i], y_sub, sub, fontsize=px(22), color=INK2, va="center")
        for j, line in enumerate(lines):
            ax.text(xs[i], y_text + j * 37, line, fontsize=px(24), color=INK, va="center")
        if pill:
            ax.add_patch(FancyBboxPatch((xs[i], y_pill - 24), pw, 48, boxstyle="round,pad=0,rounding_size=12",
                                        facecolor=TINT, edgecolor=TINT_EDGE, linewidth=1.2))
            ax.text(xs[i] + 18, y_pill, pill, fontsize=px(21), color=INK, va="center")
        return fit(xy, xs[i] + 16, y_art + 14, pw - 32, h_art - 28)

    for i in range(3):
        x0 = xs[i] + pw + 7
        ax.add_patch(FancyArrowPatch((x0, y_art + h_art / 2), (x0 + gap - 14, y_art + h_art / 2),
                                     arrowstyle="->,head_length=0.55,head_width=0.32", mutation_scale=20,
                                     linewidth=1.4, color=INK2, shrinkA=0, shrinkB=0))

    def key(i, items):
        """Small legend row under a drawing: (kind, colour, label)."""
        x = xs[i]
        for kind, colour, label in items:
            if kind == "dot":
                ax.add_patch(Circle((x + 10, y_key), 10, facecolor=colour[0], edgecolor=colour[1], linewidth=1.3))
            else:
                ax.add_line(Line2D([x + 1, x + 19], [y_key + 9, y_key - 9], color=colour, linewidth=2.6,
                                   solid_capstyle="round"))
            t = ax.text(x + 28, y_key, label, fontsize=px(21), color=INK2, va="center")
            fig.canvas.draw()
            x = t.get_window_extent().x1 + 22

    white = [SURFACE] * n

    # 1. message passing: neighbours write into the marked atom, their neighbours into them
    P = panel(0, "Message passing", "5 layers (GINE)",
              ["Every atom collects messages", "from its bonded neighbours.", "Five rounds: five bonds deep."],
              pill="PhysKAN: activation by bond type")
    near = [i for i in range(n) if dist[focus, i] == 1]
    MID = RAMP[1]

    def ring(a, c):
        return sorted((int(dist[focus, a]), int(dist[focus, c])))

    draw_bonds(ax, P, bonds, lambda a, c: BLUE if ring(a, c) == [0, 1] else MID if ring(a, c) == [1, 2] else NEUTRAL,
               lw=1.35)
    for a, c, _ in bonds:
        for s_, t_ in ((a, c), (c, a)):
            if dist[focus, t_] == 1 and dist[focus, s_] == 2:
                message(ax, P, s_, t_, MID)
            if t_ == focus:
                message(ax, P, s_, t_, BLUE)
    fill = [BLUE if i == focus else BLUE_150 if i in near else SURFACE for i in range(n)]
    edge = [BLUE if dist[focus, i] <= 1 else NEUTRAL for i in range(n)]
    ink = ["#ffffff" if i == focus else INK for i in range(n)]
    draw_atoms(ax, P, sym, fill, edge, ink)
    key(0, [("dot", (BLUE, BLUE), "one atom"), ("dot", (BLUE_150, BLUE), "its neighbours")])

    # 2. attention: the marked atom sees all the others and knows how far each one is
    P = panel(1, "Attention over all atoms", "6 layers (graph transformer)",
              ["Every atom attends to every other", "one. The number of bonds between", "them biases the attention."])
    draw_bonds(ax, P, bonds, GRID, lw=1.0)
    for i in range(n):
        if i != focus:
            ax.add_line(Line2D([P[focus][0], P[i][0]], [P[focus][1], P[i][1]], color=BLUE, linewidth=0.75,
                               alpha=0.55, zorder=3))
    far = int(dist[focus].max())
    fill = [BLUE if i == focus else RAMP[min(dist[focus, i], len(RAMP)) - 1] for i in range(n)]
    edge = [BLUE] * n
    draw_atoms(ax, P, sym, fill, edge, ink)
    t = ax.text(xs[1], y_key, "bonds away:", fontsize=px(21), color=INK2, va="center")
    fig.canvas.draw()
    x = t.get_window_extent().x1 + 14
    for d in range(1, far + 1):
        ax.add_patch(Circle((x + 10, y_key), 10, facecolor=RAMP[d - 1], edgecolor=BLUE, linewidth=1.3))
        ax.text(x + 27, y_key, str(d), fontsize=px(21), color=INK2, va="center")
        x += 56

    # 3. one fragment: the atoms it keeps, the atoms it loses, the atom at the cut
    P = panel(2, "Fragments", "up to 320 per molecule",
              ["Code cuts bonds and lists the", "pieces. Each is described by the", "atoms kept, lost and at the cut."],
              pill="PhysKAN: cut cost, mass, atom counts")
    draw_bonds(ax, P, bonds, AXIS, only=lambda a, c: not (a in kept and c in kept))
    draw_bonds(ax, P, bonds, BLUE, only=lambda a, c: a in kept and c in kept)
    fill = [BLUE_150 if i in kept else SURFACE for i in range(n)]
    edge = [BLUE if i in kept else AXIS for i in range(n)]
    ink = [INK if i in kept else NEUTRAL for i in range(n)]
    draw_atoms(ax, P, sym, fill, edge, ink)
    a, c = P[cut[0]], P[cut[1]]
    mid, v = (a + c) / 2, c - a
    nrm = np.array([-v[1], v[0]]) / np.linalg.norm(v) * 21
    for colour, lw in ((SURFACE, 5.0), (ORANGE, 2.6)):
        ax.add_line(Line2D([mid[0] - nrm[0], mid[0] + nrm[0]], [mid[1] - nrm[1], mid[1] + nrm[1]],
                           color=colour, linewidth=lw, solid_capstyle="round", zorder=7))
    key(2, [("dot", (BLUE_150, BLUE), "kept"), ("dot", (SURFACE, AXIS), "lost"), ("cut", ORANGE, "cut")])

    # 4. the output: a height for each ion type of each fragment (sketch, not model output)
    panel(3, "Peak heights", "4 attention layers, then 20 ion types",
          ["Fragments exchange information.", "Each gets a height for each of its", "20 ion types; the masses are exact."])
    bx, bw, base = xs[3] + 10, pw - 20, y_art + h_art - 46
    slots = np.array([0.07, 0.13, 0.21, 0.26, 0.33, 0.41, 0.47, 0.52, 0.60, 0.66, 0.73, 0.81, 0.88, 0.94])
    tall = np.array([0.10, 0.34, 0.06, 0.18, 0.72, 0.12, 0.05, 0.46, 0.08, 1.00, 0.22, 0.05, 0.30, 0.09])
    for s, t in zip(slots, tall):
        xx = bx + s * bw
        ax.add_line(Line2D([xx, xx], [base, base - 200], color=AXIS, linewidth=1.0, dashes=(2, 3), zorder=1))
        ax.add_line(Line2D([xx, xx], [base, base - 200 * t], color=BLUE, linewidth=2.2,
                           solid_capstyle="butt", zorder=3))
    ax.add_line(Line2D([bx, bx + bw], [base, base], color=AXIS, linewidth=1.0, zorder=2))
    ax.text(bx + bw / 2, base + 26, "m/z", fontsize=px(21), color=INK2, va="center", ha="center")
    ax.add_line(Line2D([xs[3] + 10, xs[3] + 10], [y_key + 11, y_key - 11], color=AXIS, linewidth=1.3, dashes=(2, 3)))
    t = ax.text(xs[3] + 26, y_key, "possible peak", fontsize=px(21), color=INK2, va="center")
    fig.canvas.draw()
    x = t.get_window_extent().x1 + 30
    ax.add_line(Line2D([x, x], [y_key + 11, y_key - 11], color=BLUE, linewidth=2.4, solid_capstyle="butt"))
    ax.text(x + 16, y_key, "predicted height", fontsize=px(21), color=INK2, va="center")

    ax.text(left, height - 36,
            "Molecule: tryptophan, hydrogens not drawn. Panel 4 is a sketch of the output, not a model prediction.",
            fontsize=px(20), color=INK2, va="center")

    fig.savefig(OUT / "fig5_model.png", dpi=DPI, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    figure_pipeline()
    figure_public_private()
    figure_fragments()
    figure_curves()
    figure_model()
    print("wrote", sorted(p.name for p in OUT.glob("fig[0-9]_*.png")))
