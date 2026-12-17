"""Redraw the figures from the public example, archived ranks and scoreboard."""

import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from rdkit import Chem
from rdkit.Chem import rdDepictor, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi26.coverage import EXAMPLE, sweep
from casmi26.results import comparisons, curve_comparison, read_csv

OUT = ROOT / "figures"
INK = "#162c3b"
MUTED = "#496170"
FAINT = "#9caeb7"
GRID = "#dce4e7"
SEA = "#00796e"
SKY = "#1759ac"
HEAT = "#bf4925"
BG = "#ffffff"
WIDTH, HEIGHT = 1200, 675
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})


def canvas(height=675):
    global HEIGHT
    HEIGHT = height
    return plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=180, facecolor=BG)


def txt(f, x, y, s, size=20, color=INK, bold=False, align="left", **kw):
    return f.text(
        x / WIDTH,
        1 - y / HEIGHT,
        s,
        fontsize=size * 0.72,
        color=color,
        fontweight="bold" if bold else "normal",
        ha=align,
        va="center",
        **kw,
    )


def segment(f, x, y, x1, y1, color=GRID, width=1.2, **kw):
    f.add_artist(
        Line2D(
            [x / WIDTH, x1 / WIDTH],
            [1 - y / HEIGHT, 1 - y1 / HEIGHT],
            transform=f.transFigure,
            color=color,
            linewidth=0.72 * width,
            **kw,
        )
    )


def area(f, x, y, w, h):
    return f.add_axes((x / WIDTH, 1 - (y + h) / HEIGHT, w / WIDTH, h / HEIGHT))


def save(f, name):
    OUT.mkdir(exist_ok=True)
    f.savefig(OUT / (name + ".png"), dpi=180, facecolor=BG, metadata={"Software": "CASMI 2026"})
    plt.close(f)


def header(f, title, caption):
    txt(f, 44, 49, title, 36, bold=True)
    if caption:
        txt(f, 45, 93, caption, 20, MUTED)
    segment(f, 45, 124, 1155, 124)


def molecule(record, features, row):
    mol = Chem.MolFromSmiles(record["smiles"])
    Chem.RemoveStereochemistry(mol)
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    rdDepictor.Compute2DCoords(mol)
    assert rdMolDescriptors.CalcMolFormula(mol) == record["formula"]
    assert mol.GetNumAtoms() == len(features["atom_feat"])
    assert np.array_equal(
        features["bonds"][:, :2], [[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()]
    )
    atoms = np.flatnonzero(np.unpackbits(features["m_ret"][row], bitorder="little")).tolist()
    inner, cuts = [], []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in atoms and b in atoms:
            inner.append(bond.GetIdx())
        elif (a in atoms) != (b in atoms):
            cuts.append((a, b))
            assert bond.IsInRing()
    assert len(cuts) == 2
    size = 1350
    pen = rdMolDraw2D.MolDraw2DCairo(size, size)
    opt = pen.drawOptions()
    opt.useBWAtomPalette()
    opt.padding = 0.051
    opt.bondLineWidth = 5.5
    opt.highlightBondWidthMultiplier = 8
    opt.continuousHighlight = True
    opt.fillHighlights = True
    opt.setHighlightColour((0.53, 0.87, 0.79))
    pen.DrawMolecule(
        mol, highlightAtoms=atoms, highlightBonds=inner, highlightAtomRadii={a: 0.28 for a in atoms}
    )
    coords = [np.array(list(pen.GetDrawCoords(i))) / size for i in range(mol.GetNumAtoms())]
    pen.FinishDrawing()
    return plt.imread(io.BytesIO(pen.GetDrawingText()), format="png"), [
        (coords[a], coords[b]) for a, b in cuts
    ]


def fragment_figure():
    record = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    features, masses, mz, hits = sweep(record)
    counts = hits.sum(axis=1)
    first = int(np.flatnonzero(counts[160:] > counts[159])[0] + 160)
    assert first == 244 and counts[159] == counts[243] == 1 and counts[-1] == 39
    (added,) = np.flatnonzero(hits[first] & ~hits[first - 1])
    assert abs(masses[first, 14] - mz[added]) < 0.005
    intensity = np.array(record["relative_intensity"])
    f = canvas()
    header(
        f,
        "The first 244 fragments matched just one peak",
        "CASMI 2022  /  Compound 125     ·     64 retained peaks     ·     Measured heights, adjusted m/z",
    )
    segment(f, 453, 148, 453, 632)
    txt(f, 45, 162, f"Fragment {first + 1}", 24, SEA, True)
    txt(f, 45, 197, "Two cuts in the same ring", 19, MUTED)
    img, cuts = molecule(record, features, first)
    ax = area(f, 48, 212, 360, 360)
    ax.imshow(img, extent=[0, 1, 1, 0])
    ax.set_axis_off()
    for a, b in cuts:
        xy = (a + b) / 2
        n = (b - a)[::-1] * [1, -1]
        d = 0.038 * n / np.linalg.norm(n)
        ax.plot(*np.column_stack([xy - d, xy + d]), color=BG, lw=4.8, solid_capstyle="round")
        ax.plot(*np.column_stack([xy - d, xy + d]), color=HEAT, lw=2.7, solid_capstyle="round")
    txt(f, 45, 592, "Highlighted atoms are retained.", 19, INK, True)
    txt(f, 45, 624, f"One allowed ion fits m/z {mz[added]:.4f}.", 18.5, MUTED)

    txt(f, 490, 162, "Measured spectrum", 23, INK, True)
    # The spectra are measured. Color encodes mass support, never predicted intensity.
    groups = [
        (hits[159], INK, "1 by 160", 490),
        (hits[-1] & ~hits[159], SEA, "38 more by 320", 675),
        (~hits[-1], FAINT, "25 unmatched", 910),
    ]
    for mask, color, label, xpos in groups:
        segment(f, xpos, 202, xpos + 19, 202, color, 5)
        txt(f, xpos + 28, 202, label, 17.4, MUTED)
    ax = area(f, 492, 227, 652, 123)
    for mask, color, _, _ in reversed(groups):
        ax.vlines(mz[mask], 0, intensity[mask], color=color, lw=2.05)
    ax.set(xlim=(47, 303), ylim=(0, 1.05), xticks=[50, 100, 150, 200, 250, 300], yticks=[])
    ax.tick_params(axis="x", labelsize=11.4, colors=MUTED, length=3, pad=5)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(FAINT)
    ax.text(mz[intensity.argmax()] + 6, 0.88, "105.033", color=INK, fontsize=12, weight="bold")
    ax.annotate(
        "257.189",
        xy=(mz[added], intensity[added] + 0.045),
        xytext=(231, 0.63),
        textcoords="data",
        ha="center",
        fontsize=12,
        fontweight="bold",
        color=SEA,
        arrowprops=dict(arrowstyle="-", lw=1.15, color=SEA),
    )
    txt(f, 1153, 386, "m/z", 16.5, MUTED, align="right")

    txt(f, 490, 424, "How many peaks could the model match?", 23, INK, True)
    ax = area(f, 498, 467, 628, 118)
    ax.set(xlim=(0, 331), ylim=(-2, 43), xticks=[0, 80, 160, 240, 320], yticks=[])
    ax.tick_params(axis="x", labelsize=11.4, colors=MUTED, length=3, pad=6)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.step(np.arange(321), np.r_[0, counts], where="post", color=SEA, lw=2.5)
    ax.step(np.arange(161), np.r_[0, counts[:160]], where="post", color=INK, lw=2.5)
    for x, label, xy, c in [
        (160, "1 at 160", (111, 18), INK),
        (245, "2 at 245", (202, 28), SEA),
        (273, "39 at 273", (308, 32), SEA),
    ]:
        ax.scatter(x, counts[x - 1], s=45, c=c, zorder=4, edgecolor=BG, lw=0.9)
        if x == 273:
            ax.text(
                x - 4,
                counts[x - 1] + 4.3,
                label,
                ha="center",
                color=c,
                fontsize=12.4,
                weight="bold",
            )
        else:
            ax.annotate(
                label,
                (x, counts[x - 1] + 2),
                xytext=xy,
                ha="center",
                fontsize=12.4,
                color=c,
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", lw=1.15, color=c),
            )
    txt(f, 811, 641, "Number of fragments considered", 17.6, MUTED, align="center")
    save(f, "fragment-245")


def picks_figure():
    selected = [s for s in read_csv("submissions.csv") if s["selected"] == "1"]
    assert len(selected) == 2
    selected.sort(key=lambda x: -float(x["public"]))
    f = canvas(468)
    header(
        f,
        "My two final picks traded places",
        "CASMI 2026    ·    Mean reciprocal rank at 25    ·    Higher is better",
    )
    left, right = 522, 1029
    for x, label in [(left, "Public"), (right, "Private")]:
        txt(f, x, 169, label, 23, INK, True, "center")
        segment(f, x, 199, x, 417, GRID, 1.35)

    def ordinate(y):
        return 215 + 1175 * (0.537 - y)

    for it, (name, caption, c) in zip(
        selected,
        [
            ("Public + my reranker", "Atom20 Peak", HEAT),
            ("My own pipeline", "SYSV3 v13c Wide", SEA),
        ],
        strict=True,
    ):
        assert caption == it["label"]
        a, b = float(it["public"]), float(it["private"])
        y, z = ordinate(a), ordinate(b)
        txt(f, 45, y - 1, name, 23, c, True)
        txt(f, 45, y + 31, caption, 18.5, MUTED)
        for q, width in [(BG, 10), (c, 5.5)]:
            segment(f, left, y, right, z, q, width, solid_capstyle="round")
        for x, t in ((left, y), (right, z)):
            segment(f, x, t, x, t, c, 1, marker="o", mec=BG, ms=12, mew=1.6)
        txt(f, left - 25, y, f"{a:.3f}", 27, c, True, "right")
        txt(f, right + 25, z, f"{b:.3f}", 27, c, True)
    save(f, "two-picks")


def budget_figure():
    f = canvas(607)
    header(
        f,
        "What changed when I doubled the fragment limit?",
        "Change in MRR@25 from 160 to 320 fragments    ·    Fixed candidate lists    ·    95% paired intervals",
    )

    def x(v):
        return 445 + (0.015 + v) * 11100

    for val in [-0.01, 0, 0.01, 0.02, 0.03]:
        xx = x(val)
        segment(f, xx, 190, xx, 475, FAINT if not val else GRID, 2 if not val else 1)
        txt(f, xx, 505, f"{val:+.2f}" if val else "0", 19, MUTED, align="center")
    txt(f, 45, 158, "Validation set", 19, MUTED, True)
    txt(f, 257, 158, "Model", 19, MUTED, True)
    txt(f, (x(-0.01) + x(0.03)) / 2, 158, "Difference in MRR@25", 19, MUTED, True, "center")
    txt(f, 1154, 158, "Change", 19, MUTED, True, "right")
    for group, (panel, name, note) in enumerate(
        [("main", "Main set", "936 queries"), ("second", "Second set", "300 queries")]
    ):
        y = 248 + 161 * group
        txt(f, 45, y - 16, name, 24, INK, True)
        txt(f, 45, y + 16, note, 19, MUTED)
        rows = [
            r
            for r in comparisons(panel)
            if r["start"] == "160" and r["end"] == "320" and r["pair"] in ("curves", "standard")
        ]
        for row, dy, c, desc in zip(
            rows, [-31, 31], [SEA, SKY], ["PhysKAN", "Standard"], strict=True
        ):
            yy = y + dy
            txt(f, 257, yy, desc, 21, c, True)
            segment(f, x(row["lo"]), yy, x(row["hi"]), yy, c, 3.8, solid_capstyle="round")
            for v in (row["lo"], row["hi"]):
                segment(f, x(v), yy - 8, x(v), yy + 8, c, 2.1)
            xx = x(row["delta"])
            segment(f, xx, yy, xx, yy, c, 1, marker="o", mec=BG, ms=11, mew=1.5)
            txt(f, 1154, yy, f"{row['delta']:+.4f}", 22, c, True, "right")
    segment(f, 45, 329, 1155, 329)
    txt(
        f,
        45,
        561,
        "Each line compares the same two trained networks at both limits. Resampling keeps related queries together.",
        18.1,
        MUTED,
    )
    save(f, "fragment-budget")


def curve_figure():
    flips, _, _, _ = curve_comparison()
    # Show each affected query once. Order the columns by how the two runs changed.
    a, b = flips
    assert not (a * b < 0).any()
    groups = [
        np.flatnonzero((a == 1) & (b == 0)),
        np.flatnonzero((a == 1) & (b == 1)),
        np.flatnonzero((a == 0) & (b == 1)),
        np.flatnonzero((a == -1) & (b == 0)),
        np.flatnonzero((a == 0) & (b == -1)),
    ]
    assert [len(g) for g in groups] == [9, 1, 12, 10, 9]
    cols = np.concatenate(groups)
    n_gain = sum(len(g) for g in groups[:3])
    f = canvas(421)
    header(
        f,
        "Only one query gained first place in both runs",
        "PhysKAN with learned vs. frozen curves    ·    "
        "Each column is one of the 41 queries that changed in either run.",
    )
    x = 162 + np.arange(len(cols)) * 23.75
    x[n_gain:] += 30
    shared = x[len(groups[0])]
    txt(f, x[0] - 9, 166, "22 queries gained first place", 22, SEA, True)
    txt(f, x[n_gain] - 9, 166, "19 queries lost first place", 22, HEAT, True)
    split = (x[n_gain - 1] + x[n_gain]) / 2
    segment(f, split, 150, split, 284)
    segment(f, shared, 201, shared, 273, "#b7e9df", 23, solid_capstyle="round")
    for run, y in enumerate((210, 264)):
        txt(f, 45, y, f"Run {run + 1}", 21, INK, True)
        for pos, event in zip(x, flips[run, cols], strict=True):
            col = SEA if event == 1 else HEAT if event == -1 else GRID
            marker = "s" if event == -1 else "o"
            size = 10 if event == -1 else 12 if event else 6
            segment(f, pos, y, pos, y, col, 0, marker=marker, ms=size, mec=col, mew=0)
    segment(f, shared, 286, shared, 305, SEA, 1.8)
    txt(f, shared, 325, "Same query", 19, SEA, True, align="center")
    txt(
        f, 1155, 325, "A grey dot means no change in first-place accuracy.", 17, MUTED, align="right"
    )
    segment(f, 45, 354, 1155, 354)
    txt(
        f,
        45,
        387,
        "On the other 895 queries, both runs agreed with their controls "
        "about whether the top answer was correct.",
        18,
        MUTED,
    )
    save(f, "curve-control")


def system_figure():
    """Summarise the routes into the forward shortlist and the final ranker."""
    from matplotlib.patches import FancyBboxPatch

    settings = json.loads((ROOT / "reference" / "v13c_settings.json").read_text(encoding="utf-8"))
    full, neutral = settings["fwd_pre_full"], settings["fwd_pre_neur"]
    limit, extra = settings["top_final_v6"], settings["v13_s1_s2b_reserve"]
    votes = settings["v10_cons_min_votes"]
    assert settings["v13_use_4s_nat320"]
    f = canvas(790)
    header(
        f,
        "How I ranked candidates for one unknown molecule",
        "CASMI 2026    ·    The same structure could be nominated by several models.",
    )
    xs = (220, 600, 980)

    def panel(x, y, w, h, fill, border):
        box = FancyBboxPatch(
            ((x - w / 2) / WIDTH, 1 - (y + h) / HEIGHT),
            w / WIDTH,
            h / HEIGHT,
            transform=f.transFigure,
            boxstyle="round,pad=0,rounding_size=0.012",
            linewidth=1.1,
            facecolor=fill,
            edgecolor=border,
        )
        f.add_artist(box)

    def arrow(x, y, y1):
        col = "#708a92"
        segment(f, x, y, x, y1 - 2, col, 2.4)
        for side in (-1, 1):
            segment(f, x, y1 - 1, x + side * 7, y1 - 9, col, 2.4)

    def cards(y, colour, fill, edge, items):
        for x, (label, a, b) in zip(xs, items, strict=True):
            panel(x, y, 350, 123, fill, edge)
            txt(f, x, y + 31, label, 23, colour, True, align="center")
            txt(f, x, y + 70, a, 20, INK, align="center")
            txt(f, x, y + 97, b, 20, INK, align="center")
            arrow(x, y + 125, y + 153)

    cards(
        151, SKY, "#f2f7fc", "#c5d8ed",
        [
            ("Search by mass", "Look up structures in PubChem", "and natural product databases"),
            ("Read the spectrum", "Predict the formula and likely", "structural features"),
            ("Find reference spectra", "Check for close matches", "in spectral libraries"),
        ],
    )
    panel(600, 307, 1110, 112, "#ffffff", "#a9bec6")
    txt(f, 600, 332, "Choose candidates for detailed scoring", 24, INK, True, align="center")
    txt(
        f, 600, 394,
        f"Top {full} overall   +   top {neutral} with fewer database bonuses"
        "   +   individual picks and library hits",
        21, INK, align="center",
    )
    txt(
        f, 600, 363,
        f"The main search kept up to {limit} structures."
        f" A separate model could add up to {extra} more.",
        19, MUTED, align="center",
    )
    for x in xs:
        arrow(x, 421, 449)
    cards(
        452, SEA, "#eef8f6", "#add7cc",
        [
            ("Predict the spectrum", "Four networks, each using", "up to 320 fragments"),
            ("Compare directly", "Score how well each structure", "fits the measured peaks"),
            ("Use related molecules", "Predict peaks with help from", "a known analogue"),
        ],
    )
    panel(600, 608, 1110, 103, "#ffffff", "#a9bec6")
    txt(f, 600, 638, "Combine the evidence and remove duplicates", 24, INK, True, align="center")
    txt(
        f, 600, 676,
        "Strong library matches limit reordering. The final list holds up to 25 distinct guesses.",
        21, INK, align="center",
    )
    txt(f, 46, 751, "A final check", 22, HEAT, True)
    txt(
        f, 235, 751,
        f"Swapping the first two answers required at least {votes} of 6 model families to agree.",
        21, INK,
    )
    save(f, "search-and-rank")


def history_figure():
    rows = read_csv("submissions.csv")
    attempt = np.array([int(r["attempt"]) for r in rows])
    public = np.array([float(r["public"]) for r in rows])
    private = np.array([float(r["private"]) for r in rows])
    chosen = np.array([r["selected"] == "1" for r in rows])
    last = np.array([r["series"] == "last_five" for r in rows])
    forks = np.array([r["series"] == "public_stack" for r in rows])
    assert np.array_equal(np.sort(np.argsort(private)[-5:]), np.flatnonzero(last))
    assert np.array_equal(attempt[chosen], [50, 60])
    colors = np.where(last, SEA, np.where(forks, HEAT, FAINT))
    f = canvas(630)
    header(
        f,
        "My last five submissions were my best five on private",
        "",
    )
    for x, label, colour, marker in [
        (55, "My last 5 runs", SEA, "o"),
        (268, "Public notebook variants (9)", HEAT, "^"),
        (658, "Other runs (43)", FAINT, "o"),
    ]:
        segment(f, x, 94, x, 94, colour, 0, marker=marker, ms=10, mec=colour, mew=0)
        txt(f, x + 20, 94, label, 20, MUTED)
    segment(f, 941, 94, 941, 94, INK, 0, marker="o", ms=12, mfc="white", mew=1.5)
    txt(f, 962, 94, "Final picks", 20, MUTED)
    panels = [
        (
            area(f, 104, 224, 414, 289),
            (0.10, 0.56),
            (0.10, 0.47),
            [0.1, 0.2, 0.3, 0.4, 0.5],
            [0.1, 0.2, 0.3, 0.4],
        ),
        (
            area(f, 683, 224, 455, 289),
            (0.40, 0.55),
            (0.36, 0.455),
            [0.40, 0.45, 0.50, 0.55],
            [0.36, 0.38, 0.40, 0.42, 0.44],
        ),
    ]
    txt(f, 46, 164, "All 57 runs by MRR@25", 22, INK, True)
    txt(f, 625, 164, "Detail at the top right", 22, INK, True)
    segment(f, 576, 153, 576, 581)
    for i, (ax, xlim, ylim, xticks, yticks) in enumerate(panels):
        ax.set(xlim=xlim, ylim=ylim, xticks=xticks, yticks=yticks)
        ax.tick_params(axis="both", labelsize=11.6, colors=MUTED, length=0, pad=8)
        ax.spines[:].set_visible(False)
        ax.grid(axis="both", color=GRID, linewidth=0.75, zorder=0)
        ax.set_axisbelow(True)
        ax.text(
            -0.005,
            1.065,
            "Private",
            transform=ax.transAxes,
            color=MUTED,
            fontsize=12,
            weight="bold",
        )
        ax.text(
            0.5,
            -0.20,
            "Public",
            transform=ax.transAxes,
            color=MUTED,
            fontsize=12,
            weight="bold",
            ha="center",
        )
        if not i:
            from matplotlib.patches import Rectangle

            ax.add_patch(
                Rectangle(
                    (0.4, 0.36),
                    0.15,
                    0.095,
                    edgecolor=MUTED,
                    facecolor="#f0f5f6",
                    ls="--",
                    lw=1,
                    zorder=1,
                )
            )
        for m, symbol in [(~last & ~forks, "o"), (last, "o"), (forks, "^")]:
            ax.scatter(
                public[m],
                private[m],
                s=39 if not i else 61,
                color=colors[m],
                marker=symbol,
                edgecolors=BG,
                lw=0.65,
                alpha=0.95,
                zorder=3,
            )
        ax.scatter(
            public[chosen],
            private[chosen],
            s=140 if not i else 196,
            facecolors="none",
            edgecolors=colors[chosen],
            linewidth=1.6,
            zorder=4,
        )
    ax = panels[1][0]
    for num, caption, xy, c, align in [
        (56, "Best  0.443", (0.495, 0.444), SEA, "left"),
        (60, "Selected  0.437", (0.467, 0.417), SEA, "left"),
        (50, "Selected  0.384", (0.519, 0.403), HEAT, "center"),
    ]:
        j = np.flatnonzero(attempt == num)[0]
        ax.annotate(
            caption,
            (public[j], private[j]),
            xytext=xy,
            va="center",
            ha=align,
            fontsize=12,
            color=c,
            fontweight="bold",
            bbox=dict(fc=BG, alpha=0.92, ec="none", pad=1.6),
            arrowprops=dict(arrowstyle="-", lw=1.05, color=c, shrinkB=8),
            zorder=5,
        )
    save(f, "all-submissions")


if __name__ == "__main__":
    fragment_figure()
    picks_figure()
    budget_figure()
    history_figure()
    curve_figure()
    system_figure()
