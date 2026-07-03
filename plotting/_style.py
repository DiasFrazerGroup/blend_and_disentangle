"""Shared matplotlib style for publication figure notebooks."""

from __future__ import annotations

import matplotlib.pyplot as plt

FONT_SIZE_LABEL = 8
FONT_SIZE_TICK = 8
FONT_SIZE_LEGEND = 7

MODEL_COLORS = {
    "AWSEM": "#1f77b4",
    "PottsMPNN": "#2ca02c",
    "ESMif": "#d62728",
    "ProteinMPNN": "#00acc1",
    "ThermoMPNN": "#ff7f0e",
}

NATURAL_BACKGROUNDS = {"natural", "natural_mutated_but_included_in_thermoMPNN"}
ARTIFICIAL_BACKGROUNDS = {"artificial", "artificial_excluded_from_thermoMPNN"}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": FONT_SIZE_TICK,
            "axes.labelsize": FONT_SIZE_LABEL,
            "axes.titlesize": FONT_SIZE_LABEL,
            "xtick.labelsize": FONT_SIZE_TICK,
            "ytick.labelsize": FONT_SIZE_TICK,
            "legend.fontsize": FONT_SIZE_LEGEND,
            "axes.linewidth": 0.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_figure(fig, path_stem) -> None:
    """Save PNG and PDF to path_stem (no extension) and display inline.

    Callers close the figure right after calling this (to avoid leaking
    figures across a batch of panels), so the figure must be displayed here
    — otherwise notebooks show no plot output at all.
    """
    from pathlib import Path

    from IPython.display import display

    display(fig)

    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
