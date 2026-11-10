"""Shared static-figure style for the final QPI asset pack."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("data/benchmarks/qpi_final/figures")
COLORS = {"astrometry": "#d5892e", "geometry": "#738097", "voting": "#3678c6",
          "selection": "#008c82"}
LABELS = {"astrometry": "Astrometry.net-style*", "geometry": "Geometry only",
          "voting": "Feature voting", "selection": "Feature selection + voting"}
INK, MUTED, GOOD, BAD = "#233347", "#64748b", "#008c82", "#cc5365"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12,
    "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#c5cdd5", "grid.color": "#e5e9ee", "grid.alpha": 1,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "svg.fonttype": "none", "pdf.fonttype": 42,
})


def heading(fig, number, title, subtitle):
    fig.text(.055, .975, number.upper(), fontsize=10, weight="bold", color=GOOD, va="top")
    fig.text(.055, .93, title, fontsize=21, weight="bold", va="top")
    fig.text(.055, .872, subtitle, fontsize=11, color=MUTED, va="top")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=180, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)
