"""Rebuild the four main rows and the full comparison table from ranks.csv."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi26.results import comparisons, load_panel, rr

DOCS = ROOT / "docs"


def render():
    summary = []
    lines = [
        "# Fixed-list comparisons",
        "",
        "See the [experiment](experiment.md) for definitions. Each row is a paired change in MRR@25. Wins and losses count changes in first place only.",
        "",
    ]
    for panel, label in [("main", "Main set"), ("second", "Second set")]:
        groups, ranks = load_panel(panel)
        changes = comparisons(panel)
        lines.extend(
            [
                f"## {label} · {len(groups)} queries",
                "",
                "| Pair | Score | Start → end | Before | After | Change | Paired 95% interval | Wins | Losses |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for c in changes:
            name = "PhysKAN" if c["pair"].startswith("curves") else "Standard"
            score = "Plain" if c["pair"].endswith("_raw") else "Adjusted"
            lines.append(
                f"| {name} | {score} | {c['start']} → {c['end']} | {c['start_mrr']:.5f} | {c['end_mrr']:.5f} | "
                f"{c['delta']:+.5f} | [{c['lo']:+.5f}, {c['hi']:+.5f}] | {c['gain']} | {c['loss']} |"
            )
            if score == "Adjusted" and c["start"] == "160" and c["end"] == "320":
                a, b, d = rr(ranks[c["pair"]]).mean(0)
                summary.append(
                    f"| {label} | {name} | {a:.4f} | {b:.4f} | {d:.4f} | {c['gain']} / {c['loss']} |"
                )
        lines.append("")
    return "\n".join(summary), "\n".join(lines)


def main():
    summary, full = render()
    doc = DOCS / "experiment.md"
    text = doc.read_text(encoding="utf-8")
    start = text.index("\n", text.index("| --- | --- | ---: | ---: | ---: | ---: |")) + 1
    end = text.index("\n\n", start)
    doc.write_text(text[:start] + summary + text[end:], encoding="utf-8", newline="\n")
    (DOCS / "comparisons.md").write_text(full, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
