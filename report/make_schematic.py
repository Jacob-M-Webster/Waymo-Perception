#!/usr/bin/env python3
"""Draw Fig. 1 of the report: the zones the behavioral features are measured in (not to scale).

    python make_schematic.py            # writes figures/zones.pdf and figures/zones.png
"""
import os

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, ROAD, LINE = "#1D2228", "#5A636B", "#E9E7E2", "#FFFFFF"
AMBER, GRAY, BLUE = "#B87400", "#8A939B", "#3B6EA8"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 7.5, "mathtext.fontset": "stix",
                     "pdf.fonttype": 42})   # TrueType, not Type 3 (IEEE PDF checks reject Type 3)

R = 2.0          # half-width of each road (two lanes per direction, lane width 1)


def car(ax, x, y, horizontal=False, color=INK):
    w, h = (0.9, 0.5) if horizontal else (0.5, 0.9)
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, color=color, lw=0, zorder=5))


def arrow(ax, p, q, color):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=color, lw=1.0, zorder=4))


fig, ax = plt.subplots(figsize=(3.45, 3.3))
ax.set_xlim(-9.5, 9.5); ax.set_ylim(-11.5, 8.5); ax.set_aspect("equal"); ax.axis("off")

# roads and intersection box
ax.add_patch(Rectangle((-R, -12), 2 * R, 21, color=ROAD, lw=0))
ax.add_patch(Rectangle((-10, -R), 20, 2 * R, color=ROAD, lw=0))
for x in (-1, 1):                                    # lane dividers on the N-S road
    ax.plot([x, x], [-12, -R], color=LINE, lw=0.8, ls=(0, (3, 3)))
    ax.plot([x, x], [R, 9], color=LINE, lw=0.8, ls=(0, (3, 3)))
for y in (-1, 1):                                    # lane dividers on the E-W road
    ax.plot([-10, -R], [y, y], color=LINE, lw=0.8, ls=(0, (3, 3)))
    ax.plot([R, 10], [y, y], color=LINE, lw=0.8, ls=(0, (3, 3)))
ax.plot([0, 0], [-12, -R], color="#C9C5BD", lw=1.0)  # centre lines
ax.plot([0, 0], [R, 9], color="#C9C5BD", lw=1.0)

# ego lane = northbound inner lane x in [0, 1]; stop line at y = -R
ax.add_patch(Rectangle((0, -10.5), 1, 10.5 - R + 0.35, color=AMBER, alpha=0.28, lw=0, zorder=2))
ax.add_patch(Rectangle((0, -R + 0.35), 1, 7.6, facecolor="none", edgecolor=INK, hatch="////", lw=0.0, alpha=0.45, zorder=2))
ax.plot([0, 2], [-R, -R], color=INK, lw=1.6, zorder=3)
ax.text(2.25, -R - 0.05, "stop line", color=INK, va="center", fontsize=6.5)

# queue in the ego lane (lead car closest to the line), plus a crossing car
for y in (-3.0, -4.4, -5.8):
    car(ax, 0.5, y, color=INK)
car(ax, 0.5, 3.3, color=INK)
arrow(ax, (0.5, 3.9), (0.5, 5.0), INK)

# parallel lane (same direction), oncoming lanes, conflicting (cross) lanes
car(ax, 1.5, -5.4, color=GRAY); arrow(ax, (1.5, -4.75), (1.5, -3.55), GRAY)
car(ax, -0.5, 5.2, color=GRAY); arrow(ax, (-0.5, 4.4), (-0.5, 3.2), GRAY)
car(ax, -4.8, -0.5, horizontal=True, color=GRAY); arrow(ax, (-4.1, -0.5), (-2.6, -0.5), GRAY)
car(ax, 5.2, 0.5, horizontal=True, color=GRAY); arrow(ax, (4.5, 0.5), (3.0, 0.5), GRAY)

# 60 m context radius around the stop point
BOX = dict(facecolor="white", edgecolor="none", pad=0.6)
ax.add_patch(Circle((0.5, -R), 8.6, fill=False, ls=(0, (4, 3)), lw=0.8, color=MUTED, zorder=1))
ax.text(-4.6, -7.3, "60 m context radius", color=MUTED, fontsize=6.5, rotation=40, ha="center", va="center", bbox=BOX)

# labels (white backing so the dashed circle never runs through text)
ax.annotate("Own-lane approach\n40 m before the line\nto 2 m past it", xy=(0.95, -8.6), xytext=(2.6, -9.9),
            fontsize=7, color=AMBER, weight="bold", va="center", bbox=BOX,
            arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.6))
ax.annotate("Own-lane crossing\n2–30 m past the line,\n> 2 m/s", xy=(0.95, 4.2), xytext=(3.0, 6.2),
            fontsize=7, color=INK, weight="bold", va="center", bbox=BOX,
            arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
ax.text(-9.3, 3.0, "Conflicting\n60–120° off", color=MUTED, fontsize=7, va="center", bbox=BOX)
ax.text(-6.2, 6.6, "Opposing\n> 150° off", color=MUTED, fontsize=7, va="center", bbox=BOX)
ax.text(2.3, -5.4, "Parallel\n< 20° off", color=MUTED, fontsize=7, va="center", bbox=BOX)
# just below the drawing, so the dashed circle never runs through it
ax.text(-9.3, -11.7, "Not to scale. Ego lane heading north.", color=MUTED, fontsize=6, style="italic",
        va="top", clip_on=False)

os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "figures", f"zones.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("wrote figures/zones.pdf")
