"""Schematic of the global symmetric track-stitching algorithm.

Four panels: (a) endpoint states from short linear fits; (b) the symmetric
candidate gates with gap-scaled tolerance; (c) global cost-ordered
one-to-one acceptance; (d) chain joining, gap fill, and iteration.
Output: docs/figures/stitching_algorithm.{png,pdf}.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

INK = "#1f2328"
MUTED = "#5b6472"
FAINT = "#b8bec6"
BLUE = "#18578f"     # forward extrapolation
ORANGE = "#e8722c"   # backward extrapolation
GREEN = "#2e7d32"    # accepted join
RED = "#b03030"      # rejected

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"


def path(x):
    return 0.55 + 0.33 * np.sin(1.05 * x - 0.4)


def draw_fragment(ax, xs, *, color=INK, ms=4.0, lw=1.4, zorder=3):
    ax.plot(xs, path(xs), "-", color=color, linewidth=lw, zorder=zorder)
    ax.plot(xs, path(xs), "o", color=color, markersize=ms,
            markeredgewidth=0, zorder=zorder + 1)


def arrow(ax, p0, p1, color, *, lw=2.0, style="-", zorder=5, mutation=14):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=mutation, linewidth=lw,
        linestyle=style, color=color, zorder=zorder, shrinkA=0, shrinkB=0))


def panel_tag(ax, tag, title):
    ax.text(0.0, 1.06, tag, transform=ax.transAxes, fontsize=13,
            fontweight="bold", ha="left", color=INK)
    ax.text(0.075, 1.06, title, transform=ax.transAxes, fontsize=11.5,
            ha="left", va="center", color=INK)


def clean(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("auto")
    ax.axis("off")


def panel_a(ax):
    """One physical object, three detected fragments; endpoint fits."""
    xs = np.linspace(0.2, 9.2, 33)
    seg1, gap1, seg2, gap2, seg3 = xs[:10], xs[10:13], xs[13:22], \
        xs[22:26], xs[26:]
    for seg in (seg1, seg2, seg3):
        draw_fragment(ax, seg)
    for gap in (gap1, gap2):
        ax.plot(gap, path(gap), "o", markerfacecolor="white",
                markeredgecolor=FAINT, markersize=4.0, markeredgewidth=1.0,
                zorder=2)
    ax.annotate("missed detections\n(track breaks)",
                xy=(gap1[1], path(gap1[1])), xytext=(2.4, 0.04),
                fontsize=9.5, color=MUTED, ha="center",
                arrowprops=dict(arrowstyle="-", color=FAINT, lw=1.0))

    # Tail state of fragment 1: linear fit over last 8 samples.
    tail = seg1[-8:]
    fit_x = np.array([tail[0], tail[-1] + 0.0])
    coef = np.polyfit(tail, path(tail), 1)
    ax.plot(fit_x, np.polyval(coef, fit_x), "-", color=BLUE, linewidth=3.0,
            alpha=0.35, zorder=2, solid_capstyle="round")
    p_i = np.array([seg1[-1], path(seg1[-1])])
    v = np.array([1.0, coef[0]]) / np.hypot(1.0, coef[0])
    arrow(ax, p_i, p_i + 1.05 * v, BLUE)
    ax.text(p_i[0] + 0.30, p_i[1] + 0.30, r"tail state $(p_i,\ v_i)$"
            "\nline fit, last 8 samples", fontsize=9.5, color=BLUE)

    # Head state of fragment 2.
    head = seg2[:8]
    coef_h = np.polyfit(head, path(head), 1)
    q_j = np.array([seg2[0], path(seg2[0])])
    u = np.array([1.0, coef_h[0]]) / np.hypot(1.0, coef_h[0])
    ax.plot(head, np.polyval(coef_h, head), "-", color=ORANGE, linewidth=3.0,
            alpha=0.35, zorder=2, solid_capstyle="round")
    arrow(ax, q_j, q_j - 1.05 * u, ORANGE)
    ax.text(q_j[0] - 0.1, q_j[1] - 0.42, r"head state $(q_j,\ u_j)$"
            "\nfit to first 8, aimed backward", fontsize=9.5, color=ORANGE,
            ha="left")
    clean(ax, (-0.2, 9.6), (-0.15, 1.35))


def panel_b(ax):
    """The symmetric gates for one candidate pair, and a rejected decoy."""
    xs_i = np.linspace(0.3, 2.6, 9)
    xs_j = np.linspace(4.4, 6.9, 9)
    draw_fragment(ax, xs_i)
    draw_fragment(ax, xs_j)
    p_i = np.array([xs_i[-1], path(xs_i[-1])])
    q_j = np.array([xs_j[0], path(xs_j[0])])
    ax.text(p_i[0] - 0.12, p_i[1] + 0.13, r"$p_i$", fontsize=11, color=INK)
    ax.text(q_j[0] + 0.06, q_j[1] + 0.13, r"$q_j$", fontsize=11, color=INK)
    ax.text(3.5, 1.24, "gap  $g$ = 8 frames", fontsize=10, color=MUTED,
            ha="center")

    # Forward forecast of i lands within tol(g) of q_j.
    slope_i = np.polyfit(xs_i[-8:], path(xs_i[-8:]), 1)[0]
    v_i = np.array([1.0, slope_i]) / np.hypot(1.0, slope_i)
    fwd = p_i + 1.72 * v_i
    arrow(ax, p_i, fwd, BLUE, style=(0, (5, 3)), lw=2.0)
    tol = 0.42
    ax.add_patch(Circle(fwd, tol, facecolor=BLUE, alpha=0.10,
                        edgecolor=BLUE, linewidth=1.2, zorder=1))
    ax.annotate(r"forward: $\|p_i + v_i g - q_j\| \leq \mathrm{tol}(g)$",
                xy=fwd, xytext=(0.6, 1.55), fontsize=9.5, color=BLUE,
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.9,
                                alpha=0.6))
    # Backward forecast of j lands within tol(g) of p_i.
    slope_j = np.polyfit(xs_j[:8], path(xs_j[:8]), 1)[0]
    u_j = np.array([1.0, slope_j]) / np.hypot(1.0, slope_j)
    bwd = q_j - 1.72 * u_j
    arrow(ax, q_j, bwd, ORANGE, style=(0, (5, 3)), lw=2.0)
    ax.add_patch(Circle(bwd, tol, facecolor=ORANGE, alpha=0.10,
                        edgecolor=ORANGE, linewidth=1.2, zorder=1))
    ax.annotate(r"backward: $\|q_j - u_j g - p_i\| \leq \mathrm{tol}(g)$",
                xy=bwd, xytext=(3.9, -0.52), fontsize=9.5, color=ORANGE,
                ha="left",
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.9,
                                alpha=0.6))
    ax.text(3.5, 0.32, r"$\mathrm{tol}(g) = 4 + 1\cdot g$ px"
            "\n(grows with the gap)", fontsize=9.5, color=MUTED, ha="center")

    # Decoy: close in space, wrong velocity -> velocity gate rejects.
    xs_k = np.linspace(4.15, 5.6, 6)
    y_k = 1.62 - 0.34 * (xs_k - 4.15)
    ax.plot(xs_k, y_k, "-", color=MUTED, linewidth=1.4, zorder=3)
    ax.plot(xs_k, y_k, "o", color=MUTED, markersize=4, markeredgewidth=0,
            zorder=4)
    q_k = np.array([xs_k[0], y_k[0]])
    u_k = np.array([1.0, -0.34]) / np.hypot(1.0, 0.34)
    arrow(ax, q_k, q_k - 0.9 * u_k, MUTED, lw=1.6)
    ax.text(5.15, 1.72, r"decoy: $\|v_i - u_k\| > dv_{\max}$"
            "\nvelocity gate rejects  ✕", fontsize=9.5, color=RED)
    clean(ax, (-0.2, 7.4), (-0.75, 2.05))


def panel_c(ax):
    """Global cost-ordered one-to-one acceptance."""
    ends = {"E1": (0.6, 1.55), "E2": (0.6, 0.45)}
    starts = {"S1": (4.4, 1.75), "S2": (4.4, 0.95), "S3": (4.4, 0.10)}
    for label, (x, y) in ends.items():
        ax.plot([x - 0.55, x], [y, y], "-", color=INK, linewidth=1.6)
        ax.plot([x - 0.5, x - 0.25, x], [y] * 3, "o", color=INK,
                markersize=4, markeredgewidth=0)
        ax.text(x - 0.62, y, label, fontsize=10, color=INK, ha="right",
                va="center")
    for label, (x, y) in starts.items():
        ax.plot([x, x + 0.55], [y, y], "-", color=INK, linewidth=1.6)
        ax.plot([x, x + 0.25, x + 0.5], [y] * 3, "o", color=INK,
                markersize=4, markeredgewidth=0)
        ax.text(x + 0.62, y, label, fontsize=10, color=INK, ha="left",
                va="center")

    def link(a, b, cost, rank, accepted, why="", frac=0.5, dy=0.10):
        (x0, y0), (x1, y1) = ends[a], starts[b]
        color = GREEN if accepted else FAINT
        style = "-" if accepted else (0, (4, 3))
        arrow(ax, (x0 + 0.05, y0), (x1 - 0.05, y1), color,
              lw=2.4 if accepted else 1.5, style=style, mutation=12)
        mx = x0 + frac * (x1 - x0)
        my = y0 + frac * (y1 - y0) + dy
        tag = f"cost {cost}"
        if accepted:
            tag += f"   ✓ accepted #{rank}"
        elif why:
            tag += f"   ✕ {why}"
        ax.text(mx, my, tag, fontsize=9, ha="center",
                color=GREEN if accepted else MUTED)

    link("E1", "S1", 2.3, 1, True, frac=0.42, dy=0.13)
    link("E2", "S2", 5.0, 2, True, frac=0.72, dy=0.13)
    link("E2", "S1", 4.1, None, False, "S1 taken", frac=0.24, dy=0.14)
    link("E1", "S3", 9.9, None, False, "E1 used", frac=0.80, dy=-0.24)
    ax.text(2.5, -0.62,
            "cost = fwd miss + bwd miss + $\\|\\Delta v\\| \\cdot g$\n"
            "sort ALL candidates by cost; accept in order,\n"
            "each end and each start used once per pass",
            fontsize=9.5, color=INK, ha="center")
    ax.text(2.5, 2.18, "2024 queue: whichever track was processed first "
            "claimed the match", fontsize=9, color=MUTED, ha="center",
            style="italic")
    clean(ax, (-0.9, 6.1), (-1.0, 2.35))


def panel_d(ax):
    """Chains, gap fill, iteration."""
    xs = np.linspace(0.3, 8.9, 30)
    segs = [xs[:8], xs[11:19], xs[22:]]
    gaps = [xs[8:11], xs[19:22]]
    y_hi = 1.35
    for seg in segs:
        ax.plot(seg, path(seg) + y_hi, "-", color=INK, linewidth=1.4)
        ax.plot(seg, path(seg) + y_hi, "o", color=INK, markersize=4,
                markeredgewidth=0)
    for a, b in [(segs[0], segs[1]), (segs[1], segs[2])]:
        arrow(ax, (a[-1] + 0.06, path(a[-1]) + y_hi),
              (b[0] - 0.06, path(b[0]) + y_hi), GREEN, lw=2.2,
              style=(0, (4, 2)))
    ax.text(4.6, y_hi + 1.06, "pass 1: A→B and B→C both accepted "
            "→ the chain joins in one pass", fontsize=9.5, ha="center",
            color=GREEN)

    ax.annotate("", xy=(4.6, 0.86), xytext=(4.6, 1.28),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6,
                                mutation_scale=16))
    ax.plot(xs, path(xs), "-", color=INK, linewidth=1.4)
    keep = np.ones(len(xs), dtype=bool)
    keep[8:11] = keep[19:22] = False
    ax.plot(xs[keep], path(xs[keep]), "o", color=INK, markersize=4,
            markeredgewidth=0)
    for gap in gaps:
        ax.plot(gap, path(gap), "s", markerfacecolor="white",
                markeredgecolor=GREEN, markersize=5.2, markeredgewidth=1.3,
                zorder=5)
    ax.annotate("gaps filled by linear interpolation\n(the 2024 convention)",
                xy=(gaps[0][1], path(gaps[0][1])), xytext=(0.3, -0.42),
                fontsize=9.5, color=GREEN,
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.9,
                                alpha=0.6))
    ax.text(9.3, -0.42, "then repeat with the new, longer endpoints\n"
            "until a pass makes no joins (≤ 12 passes)", fontsize=9.5,
            color=MUTED, ha="right")
    clean(ax, (-0.2, 9.4), (-0.72, 2.75))


def main() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6))
    fig.patch.set_facecolor("white")
    panel_a(axes[0, 0])
    panel_tag(axes[0, 0], "(a)", "endpoint states: fragments of one object")
    panel_b(axes[0, 1])
    panel_tag(axes[0, 1], "(b)", "symmetric gates, gap-scaled tolerance")
    panel_c(axes[1, 0])
    panel_tag(axes[1, 0], "(c)", "global cost-ordered one-to-one acceptance")
    panel_d(axes[1, 1])
    panel_tag(axes[1, 1], "(d)", "chains join, gaps fill, passes repeat")
    fig.suptitle("Global symmetric track stitching", fontsize=15, x=0.02,
                 ha="left", fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "stitching_algorithm.png", dpi=250,
                bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "stitching_algorithm.pdf", bbox_inches="tight",
                facecolor="white")
    print(f"saved {OUT / 'stitching_algorithm.png'}")


if __name__ == "__main__":
    main()
