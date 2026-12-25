"""Optional vector figures for the paper. Run reproduce.py first."""

import argparse
import csv
import json
import math
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

INK = "#172D43"
BLUE = "#215589"
TEAL = "#006E68"
AMBER = "#A35017"
GREY = "#465C6C"
GRID = "#D0DCE2"
PALE = "#F1F5F8"
WIDTH = 396


def label(c, x, y, s, sz=8.4, color=INK, b=False, align="left"):
    c.setFillColor(HexColor(color))
    c.setFont("FB" if b else "FR", sz)
    getattr(
        c,
        dict(left="drawString", right="drawRightString", center="drawCentredString")[
            align
        ],
    )(x, y, s)


def line(c, x1, y1, x2, y2, color=GREY, lw=0.85):
    c.setLineWidth(lw)
    c.setStrokeColor(HexColor(color))
    c.line(x1, y1, x2, y2)


def arrow(c, x, y, u, v, col=GREY):
    line(c, x, y, u, v, col, 1.15)
    angle = math.atan2(v - y, u - x)
    p = c.beginPath()
    p.moveTo(u, v)
    for delta in (-0.49, 0.49):
        p.lineTo(u - 5 * math.cos(angle + delta), v - 5 * math.sin(angle + delta))
    p.close()
    c.setFillColor(HexColor(col))
    c.drawPath(p, stroke=0, fill=1)


def canvas(out, key, height, title):
    c = Canvas(
        str(out / (key + ".pdf")),
        pagesize=(WIDTH, height),
        invariant=1,
        initialFontName="FR",
    )
    c.setTitle(title)
    c.setAuthor("Kernel agent experiment")
    return c


def system(out):
    c = canvas(out, "loop", 126, "From a tensor equation to a frozen implementation")

    def box(x, y, title, desc, color):
        c.setFillColor(
            HexColor({TEAL: "#E6F4F0", BLUE: "#EAF1F9", AMBER: "#FBF2E7"}[color])
        )
        c.rect(x, y, 118, 33, stroke=0, fill=1)
        line(c, x, y + 33, x + 118, y + 33, color, 1.6)
        label(c, x + 59, y + 19, title, 9.3, color, True, "center")
        label(c, x + 59, y + 6, desc, 8, INK, False, "center")

    box(1, 89, "1   Task", "Equation and tolerances", BLUE)
    box(139, 89, "2   Logical graph", "Indices and reduction axes", BLUE)
    box(277, 89, "3   LLM proposals", "Tiling and microkernels", BLUE)
    box(277, 36, "4   Compile and check", "Values, storage, dispatch", TEAL)
    box(139, 36, "5   Measure", "Eager times and counters", TEAL)
    box(1, 36, "6   Select", "Keep or replace incumbent", TEAL)
    for x in (121, 259):
        arrow(c, x, 105, x + 15, 105)
    arrow(c, 336, 87, 336, 72, TEAL)
    for x in (275, 137):
        arrow(c, x, 52, x - 15, 52, TEAL)
    line(c, 60, 70, 60, 79, AMBER, 1.1)
    line(c, 60, 79, 131, 79, AMBER, 1.1)
    label(c, 197, 76, "Prior code + diagnostics", 8.4, AMBER, True, "center")
    line(c, 263, 79, 289, 79, AMBER, 1.1)
    arrow(c, 289, 79, 289, 88, AMBER)
    arrow(c, 60, 35, 60, 23, TEAL)
    c.setFillColor(HexColor(PALE))
    c.rect(1, 0, 394, 21, stroke=0, fill=1)
    label(c, 10, 7, "Frozen evaluation", 8.8, INK, True)
    line(c, 100, 4, 100, 17, GRID, 1)
    label(
        c,
        112,
        7,
        "Two fresh processes time the initial, selected and vendor code.",
        8.5,
        INK,
    )
    c.save()


def distribution(out, rows):
    c = canvas(out, "distribution", 132, "Empirical distribution of full eager ratios")
    for x0, title, lines in [
        (25, "RTX 4090", (("cuda", "All paired", TEAL), ("slow", "Prior slow", AMBER))),
        (228, "P800", (("p800", "Selected", TEAL), ("initial", "Initial", AMBER))),
    ]:
        top = 96
        bottom = 24
        w = 162
        label(c, x0, 122, title, 9.5, INK, True)
        for j, (_, text, col) in enumerate(lines):
            a = x0 + j * 82
            if j:
                c.setDash(3, 1.5)
            line(c, a, 110, a + 13, 110, col, 1.8)
            c.setDash()
            label(c, a + 17, 107, text, 8.3, col, True)
        for p in [0, 0.25, 0.5, 0.75, 1]:
            y = bottom + (top - bottom) * p
            line(c, x0, y, x0 + w, y, GRID, 0.5)
            label(c, x0 - 3, y - 2.8, f"{p:.0%}", 7.5, GREY, False, "right")

        def xpos(value):
            return x0 + w * (math.log2(value) + 2) / 5

        for j in range(-2, 4):
            x = xpos(2**j)
            line(c, x, bottom, x, top, INK if j == 0 else GRID, 0.85 if j == 0 else 0.4)
            label(c, x, 13, f"{2**j:g}", 8.1, INK, j == 0, "center")
        for j, (k, _, col) in enumerate(lines):
            values = sorted(
                float(r["speedup"])
                for r in rows
                if r["study"] == k or (k == "slow" and r["prior_slow"] == "1")
            )
            path = c.beginPath()
            y = lambda i: bottom + (top - bottom) * i / len(values)
            path.moveTo(x0, y(sum(v < 0.25 for v in values)))
            for i, v in enumerate(values):
                if 0.25 <= v <= 8:
                    path.lineTo(xpos(v), y(i))
                    path.lineTo(xpos(v), y(i + 1))
            path.lineTo(x0 + w, y(sum(v <= 8 for v in values)))
            if j:
                c.setDash(3, 1.5)
            c.setStrokeColor(HexColor(col))
            c.setLineWidth(1.45)
            c.drawPath(path)
            c.setDash()
    label(
        c,
        209,
        1.5,
        "Reference time / agent time   (log scale, faster to the right)",
        8.2,
        INK,
        False,
        "center",
    )
    c.save()


def catalog(out, d):
    c = canvas(out, "catalog", 119, "P800 outcomes against XPyTorch")
    label(c, 1, 108, "P800 vs. XPyTorch", 9.4, INK, True)
    columns = [
        ("wins", "Wins", TEAL, 305),
        ("mixed", "Mixed", GREY, 341),
        ("losses", "Losses", AMBER, 378),
    ]
    for _, name, col, x in columns:
        label(c, x, 108, name, 8.5, col, True, "center")
    line(c, 1, 102, 395, 102, GRID, 0.6)
    start, width = 48, 232
    for i, (key, name) in enumerate([("initial", "Initial"), ("p800", "Selected")]):
        group = d["groups"][key]
        y = 82 - 32 * i
        label(c, 1, y - 3, name, 8.9, INK, True)
        left = start
        for metric, _, col, x in columns:
            span = width * group[metric] / group["n"]
            c.setFillColor(HexColor(col))
            c.rect(left, y - 10, span, 20, stroke=0, fill=1)
            label(c, x, y - 3, str(group[metric]), 9.1, INK, True, "center")
            left += span
    line(c, start, 35, start + width, 35, GRID, 0.6)
    for i in range(5):
        x = start + width * i / 4
        line(c, x, 35, x, 31, GRID, 0.6)
        label(c, x, 20, f"{25*i}%", 8, GREY, False, "center")
    lost = d["transitions"]["loss"]
    summary = (
        f"Of {sum(lost.values())} initial losses, {lost['win']} became wins, "
        f"{lost['mixed']} became mixed and {lost['loss']} remained losses."
    )
    label(c, 198, 3, summary, 8.6, INK, False, "center")
    c.save()


def recheck(out, d):
    c = canvas(out, "selection", 111, "Why the archived candidate failed confirmation")
    (saved,) = [r for r in d["reviews"] if r["slot"] == "archive"]
    test = d["final"]["S064"]["retained"]["vs_start"]
    a, b = 99, 251

    def x(gap):
        return a + (gap + 0.2) * (b - a) / 1.0

    label(c, 1, 100, "Measurement", 8.5, INK, True)
    label(c, (a + b) / 2, 100, "Quartile gap (µs)", 8.5, INK, True, "center")
    label(c, 299, 100, "Gap", 8.5, INK, True, "right")
    label(c, 345, 100, "Ratio", 8.5, INK, True, "right")
    label(c, 392, 100, "Wins", 8.5, INK, True, "right")
    line(c, 1, 94, 395, 94, GREY, 0.65)
    for j in range(-1, 5):
        xx = x(j * 0.2)
        line(c, xx, 19, xx, 92, INK if j == 0 else GRID, 0.95 if j == 0 else 0.45)
        label(c, xx, 7, ("0" if j == 0 else f"{j/5:.1f}"), 8.0, GREY, j == 0, "center")
    for i, p in enumerate(saved["per_process"] + test["per_process"]):
        y = 83 - 17 * i - (5 if i >= 2 else 0)
        color = TEAL if p["gap"] > 0 else AMBER
        label(
            c,
            1,
            y - 3,
            ("Confirmation" if i < 2 else "Final test") + f"  ·  P{i+1}",
            8.6,
            INK,
        )
        line(c, x(0), y, x(p["gap"]), y, color, 2)
        c.setFillColor(HexColor(color))
        c.circle(x(p["gap"]), y, 2.5, stroke=0, fill=1)
        label(c, 299, y - 3, f"{p['gap']:+.3f}", 8.2, color, True, "right")
        label(c, 345, y - 3, f"{p['ratio']:.4f}", 8.5, INK, False, "right")
        label(c, 392, y - 3, f"{p['won']} / {p['blocks']}", 8.5, INK, False, "right")
    line(c, 1, 55, 395, 55, GRID, 0.6)
    c.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("results/figures"))
    p.add_argument(
        "--fonts", type=Path, default=Path("/usr/share/fonts/truetype/liberation")
    )
    args = p.parse_args()
    for key, name in [("FR", "Regular"), ("FB", "Bold")]:
        pdfmetrics.registerFont(
            TTFont(key, str(args.fonts / f"LiberationSans-{name}.ttf"))
        )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.results / "cases.csv").open() as f:
        distribution(args.out, list(csv.DictReader(f)))
    tables = json.loads((args.results / "tables.json").read_text())
    catalog(args.out, tables)
    recheck(args.out, tables)
    system(args.out)
