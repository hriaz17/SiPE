#!/usr/bin/env python3
"""Animated overview of the SiPE method, matching the blog palette."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
FRAMES = os.path.join(OUT, "frames")
os.makedirs(FRAMES, exist_ok=True)

INK      = "#1F2937"
MUTED    = "#6B7280"
FAINT    = "#9CA3AF"
RULE     = "#E5E7EB"
ORANGE   = "#B45F06"
GREEN    = "#2E7D32"
GREEN_BG = "#E8F5E9"
BLUE     = "#4059AD"
BLUE_BG  = "#E7EAF6"
GRAY_BG  = "#F1F2F4"
PURPLE   = "#7C3AED"
CREAM    = "#FDFCFA"

plt.rcParams["font.family"] = "DejaVu Sans"

WORDS = ["she", "watches", "funny", "videos"]
ARCS  = [(1, 0, "nsubj"), (1, 3, "obj"), (3, 2, "amod")]
TERM  = ["↗", "↖", "↗", "↖"]
NONT  = ["⇗ᴿ", "⇗ᴸ", "⇖ᴿ", "EOS"]
WX    = [1.55, 3.35, 5.15, 6.95]

FPS, W, H, DPI = 30, 1600, 900, 100


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def seg(f, a, b):
    """Progress of a stage running from frame a to b."""
    return ease((f - a) / float(b - a)) if b > a else 1.0


def new_ax():
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    fig.patch.set_facecolor(CREAM)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    return fig, ax


def title(ax, f):
    a = seg(f, 0, 12)
    ax.text(0.42, 8.42, "SiPE", fontsize=27, fontweight="bold", color=ORANGE, alpha=a, va="center")
    ax.text(1.72, 8.44, "Syntax-Informed Positional Embeddings",
            fontsize=15.5, color=INK, alpha=a, va="center")
    ax.plot([0.42, 15.58], [8.06, 8.06], color=RULE, lw=1.2, alpha=a)
    steps = [(0, "dependency parse"), (1, "hexatags"), (2, "tag tables"), (3, "into the model")]
    active = 0 if f < 78 else 1 if f < 130 else 2 if f < 196 else 3
    x = 0.42
    for i, label in steps:
        on = i <= active
        ax.text(x, 7.66, f"{i+1}. {label}", fontsize=10.5,
                color=ORANGE if i == active else (MUTED if on else "#D8DBE0"),
                fontweight="bold" if i == active else "normal", alpha=a, va="center")
        x += 3.05


def draw_words(ax, f, alpha=1.0):
    for i, w in enumerate(WORDS):
        t = seg(f, 6 + i * 4, 22 + i * 4)
        ax.text(WX[i], 5.62, w, fontsize=16.5, color=INK, ha="center", va="center",
                alpha=alpha * t)


def draw_arcs(ax, f, alpha=1.0):
    """Dependency arcs drawn above the words, head -> dependent."""
    for k, (h, d, lab) in enumerate(ARCS):
        t = seg(f, 34 + k * 10, 58 + k * 10)
        if t <= 0.001:
            continue
        x0, x1 = WX[h], WX[d]
        span = abs(x1 - x0)
        top = 6.05 + 0.30 * span
        ts = np.linspace(0, t, 60)
        bez = lambda s, p0, p1, p2, p3: ((1-s)**3)*p0 + 3*((1-s)**2)*s*p1 + 3*(1-s)*(s**2)*p2 + (s**3)*p3
        xs = bez(ts, x0, x0, x1, x1)
        ys = bez(ts, 5.95, top, top, 5.95)
        ax.plot(xs, ys, color=ORANGE, lw=2.0, alpha=alpha, solid_capstyle="round")
        if t > 0.96:
            ax.annotate("", xy=(x1, 5.90), xytext=(x1, 5.90 + 0.16),
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.0,
                                        mutation_scale=13, shrinkA=0, shrinkB=0), alpha=alpha)
            ax.text((x0 + x1) / 2, top + 0.10, lab, fontsize=10, color=ORANGE,
                    ha="center", va="bottom", alpha=alpha, style="italic",
                    path_effects=[pe.withStroke(linewidth=3.4, foreground=CREAM)])


def draw_tags(ax, f, alpha=1.0):
    """Two hexatags per word, revealed under each token."""
    for i in range(4):
        t = seg(f, 84 + i * 7, 104 + i * 7)
        if t <= 0.001:
            continue
        a = alpha * t
        y = 4.62 + 0.28 * (1 - t)
        for j, (tag, col, bg) in enumerate(
                [(TERM[i], BLUE, BLUE_BG), (NONT[i], GREEN, GREEN_BG)]):
            x = WX[i] + (-0.42 if j == 0 else 0.42)
            ax.add_patch(FancyBboxPatch((x - 0.34, y - 0.27), 0.68, 0.54,
                                        boxstyle="round,pad=0.02,rounding_size=0.1",
                                        fc=bg, ec=col, lw=1.4, alpha=a))
            ax.text(x, y, tag, fontsize=15 if tag != "EOS" else 9.5,
                    color=col, ha="center", va="center", alpha=a,
                    fontweight="bold" if tag == "EOS" else "normal")
    lab = seg(f, 112, 128)
    if lab > 0.001:
        ax.text(8.05, 4.62, "2 tags per word", fontsize=11, color=MUTED,
                va="center", alpha=alpha * lab, style="italic")


def draw_tables(ax, f, alpha=1.0):
    """The two lookup tables the tags index into."""
    specs = [("E$^{τ}$", "terminal · 2 × D", BLUE, BLUE_BG, 2, 1.45, 0),
             ("E$^{ν}$", "non-terminal · 5 × D", GREEN, GREEN_BG, 5, 4.55, 2)]
    TOP, cw, rh = 3.42, 1.95, 0.26
    for si, (name, sub, col, bg, rows, cx, lit_row) in enumerate(specs):
        t = seg(f, 136 + si * 12, 164 + si * 12)
        if t <= 0.001:
            continue
        a = alpha * t
        h = rows * rh
        y0 = TOP - h
        ax.add_patch(FancyBboxPatch((cx - cw / 2 - 0.10, y0 - 0.12), cw + 0.20, h + 0.24,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=col, lw=1.5, alpha=a))
        for r in range(rows):
            lit = (r == lit_row)
            ax.add_patch(Rectangle((cx - cw / 2, y0 + r * rh + 0.03), cw, rh - 0.06,
                                   fc=col if lit else bg, ec="none",
                                   alpha=a * (0.92 if lit else 0.7)))
        ax.text(cx, TOP + 0.70, name, fontsize=14, color=col, ha="center",
                va="center", alpha=a, fontweight="bold")
        ax.text(cx, TOP + 0.42, sub, fontsize=9.5, color=MUTED, ha="center",
                va="center", alpha=a)

    note = seg(f, 176, 194)
    if note > 0.001:
        ax.text(0.52, 1.72,
                "two small tables  ·  about 7·D parameters  ·  under 0.01% of the model",
                fontsize=11.5, color=INK, va="center", ha="left", alpha=alpha * note)


def draw_stack(ax, f, alpha=1.0):
    """Token + position + tag embeddings summing into the encoder."""
    t = seg(f, 198, 224)
    if t <= 0.001:
        return
    a = alpha * t
    x0, cw, ch = 10.55, 0.78, 0.34
    rows = [("token", "#D9DCE1"), ("position", GRAY_BG), ("τ tag", BLUE_BG), ("ν tag", GREEN_BG)]
    for r, (lab, c) in enumerate(rows):
        y = 1.62 + r * (ch + 0.10)
        for k in range(4):
            ax.add_patch(Rectangle((x0 + k * (cw + 0.07), y), cw, ch,
                                   fc=c, ec="white", lw=1.0, alpha=a))
        ax.text(x0 - 0.22, y + ch / 2, lab, fontsize=9.5, color=MUTED,
                ha="right", va="center", alpha=a)

    plus = seg(f, 218, 232)
    if plus > 0.001:
        ax.text(x0 + 1.72, 3.42, "+", fontsize=25, color=ORANGE, ha="center",
                va="center", alpha=alpha * plus, fontweight="bold")

    up = seg(f, 228, 246)
    if up > 0.001:
        ax.add_patch(FancyArrowPatch((x0 + 1.72, 3.72), (x0 + 1.72, 4.28),
                                     arrowstyle="-|>", mutation_scale=17,
                                     color=FAINT, lw=2.0, alpha=alpha * up))

    box = seg(f, 240, 262)
    if box > 0.001:
        a2 = alpha * box
        ax.add_patch(FancyBboxPatch((x0 - 0.30, 4.34), 4.05, 0.82,
                                    boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc="white", ec=INK, lw=1.6, alpha=a2))
        ax.text(x0 + 1.72, 4.86, "Transformer", fontsize=13.5, color=INK,
                ha="center", va="center", alpha=a2, fontweight="bold")
        ax.text(x0 + 1.72, 4.58, "self-attention unchanged", fontsize=9.5,
                color=MUTED, ha="center", va="center", alpha=a2, style="italic")

    heads = seg(f, 256, 280)
    if heads > 0.001:
        a3 = alpha * heads
        for k, (lab, col) in enumerate([("token", PURPLE), ("τ", BLUE), ("ν", GREEN)]):
            hx = x0 + 0.28 + k * 1.44
            ax.add_patch(FancyBboxPatch((hx - 0.52, 5.42), 1.04, 0.46,
                                        boxstyle="round,pad=0.02,rounding_size=0.09",
                                        fc="white", ec=col, lw=1.5, alpha=a3))
            ax.text(hx, 5.65, lab, fontsize=11, color=col, ha="center",
                    va="center", alpha=a3, fontweight="bold")
            ax.add_patch(FancyArrowPatch((hx, 5.20), (hx, 5.38), arrowstyle="-|>",
                                         mutation_scale=12, color=col, lw=1.5, alpha=a3))
        ax.text(x0 + 1.72, 6.12, "$\\mathcal{L}_{MLM} + \\mathcal{L}_{τ} + \\mathcal{L}_{ν}$",
                fontsize=13, color=INK, ha="center", va="center", alpha=a3)


def draw_payoff(ax, f):
    t = seg(f, 292, 316)
    if t <= 0.001:
        return
    ax.add_patch(FancyBboxPatch((0.42, 0.34), 15.16, 1.00,
                                boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="white", ec=ORANGE, lw=1.6, alpha=t))
    items = [("SyntaxGym", "+10.3%"), ("perplexity", "−9.0%"),
             ("GLUE", "+8.2%"), ("cost", "one parse")]
    for k, (lab, val) in enumerate(items):
        it = seg(f, 298 + k * 6, 314 + k * 6)
        x = 2.42 + k * 3.72
        ax.text(x, 1.00, val, fontsize=19, color=ORANGE, ha="center",
                va="center", alpha=t * it, fontweight="bold")
        ax.text(x, 0.62, lab, fontsize=10.5, color=MUTED, ha="center",
                va="center", alpha=t * it)


def hold_all(ax, f):
    """Everything drawn at full strength; earlier stages fade back slightly."""
    dim = 1.0 - 0.42 * seg(f, 196, 236)
    draw_words(ax, f, dim)
    draw_arcs(ax, f, dim)
    draw_tags(ax, f, dim)
    draw_tables(ax, f, 1.0)
    draw_stack(ax, f, 1.0)


N_FRAMES = 360
for f in range(N_FRAMES):
    fig, ax = new_ax()
    title(ax, f)
    hold_all(ax, f)
    draw_payoff(ax, f)
    fig.savefig(os.path.join(FRAMES, f"f{f:04d}.png"), facecolor=CREAM)
    plt.close(fig)
    if f % 60 == 0:
        print("frame", f)
print("done", N_FRAMES)
