"""Human GoF/LoF figures: Fig4 panel A only.

Ports `draw_panel_a_dark_fold_box_zoom_new` from
`publication_blends/scripts_figures/Fig4/make_Fig4.py` as a standalone panel —
no composite layout, no other panels.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from plotting._style import FONT_SIZE_LABEL, FONT_SIZE_LEGEND, apply_style, save_figure

CLASSES = ["HI", "AR", "Other LOF", "GOF", "gnomAD"]
CLASS_COLORS = {
    "HI": "#2171b5",
    "AR": "#2171b5",
    "Other LOF": "#2171b5",
    "GOF": "#de2d26",
    "gnomAD": "#636363",
}
CLASS_LABELS = {"HI": "HI", "AR": "AR", "Other LOF": "Other LOF", "GOF": "GOF", "gnomAD": "Benign"}
PCT_LEVELS = [100, 90, 80, 70, 60, 50, 40, 30, 20, 10]

FONT_SIZE_TICK = 8


def load_data(data_dir: Path) -> tuple[pd.DataFrame, dict[int, float]]:
    annotated = pd.read_csv(data_dir / "human_gof_lof" / "annotated_variants.csv")
    ref = pd.read_csv(data_dir / "human_subset" / "reference_dark_energy.csv")
    ref["de_evo"] = ref["de_fold"] + ref["de_dark"]
    thresholds = {p: float(np.percentile(ref["de_evo"].dropna(), 100 - p)) for p in PCT_LEVELS}
    return annotated, thresholds


def _prepare_class_df(annotated: pd.DataFrame) -> pd.DataFrame:
    df = annotated.copy()
    df["de_evo"] = df["de_fold"] + df["de_dark"]
    hgmd = df[df["Class"] == "HGMD Disesae"].copy()
    gnomad = df[df["Class"] == "gnomAD"].copy()
    gnomad["Gene_mechanism_label"] = "gnomAD"
    out = pd.concat([hgmd, gnomad], ignore_index=True)
    out["class"] = out["Gene_mechanism_label"]
    return out


def _set_colored_class_xticklabels(ax: plt.Axes, subset: pd.DataFrame) -> None:
    labels = [f"{CLASS_LABELS[cls]}\n(n={(subset['class'] == cls).sum():,})" for cls in CLASSES]
    ax.set_xticks(np.arange(1, len(CLASSES) + 1))
    ax.set_xticklabels(labels, fontsize=FONT_SIZE_TICK - 1)
    for tick, cls in zip(ax.get_xticklabels(), CLASSES):
        tick.set_color(CLASS_COLORS[cls])


def plot_panel_a(
    df: pd.DataFrame,
    thresholds: dict[int, float],
    out_dir: Path,
    y_lim: tuple[float, float] = (-0.1, 1.3),
) -> None:
    """Fig4A — ΔE^dark/ΔE^fold box + strip + diamond-median per variant class (all variants)."""
    apply_style()
    subset = df[df["de_evo"] >= thresholds[100]].copy()
    positions = np.arange(1, len(CLASSES) + 1)
    offsets = {"de_dark": -0.18, "de_fold": 0.18}
    colors = {"de_dark": "black", "de_fold": "#2ca02c"}
    labels = {"de_dark": r"$\Delta E^{dark}$", "de_fold": r"$\Delta E^{fold}$"}

    fig, ax = plt.subplots(figsize=(5, 3.5))
    rng = np.random.default_rng(7)
    for col in ("de_dark", "de_fold"):
        values = [subset.loc[subset["class"] == cls, col].dropna().to_numpy() for cls in CLASSES]
        pos = positions + offsets[col]
        box = ax.boxplot(
            values, positions=pos, widths=0.26, patch_artist=True, showfliers=False,
            medianprops=dict(color="white", lw=0.0),
            whiskerprops=dict(color=colors[col], lw=0.8),
            capprops=dict(color=colors[col], lw=0.8),
        )
        for patch in box["boxes"]:
            patch.set_facecolor("white")
            patch.set_edgecolor(colors[col])
            patch.set_alpha(0.85)
            patch.set_linewidth(1.0)

        for p, vals in zip(pos, values):
            visible = vals[(vals >= y_lim[0]) & (vals <= y_lim[1])]
            if len(visible) > 450:
                visible = rng.choice(visible, size=450, replace=False)
            jitter = rng.normal(0, 0.030, size=len(visible))
            ax.scatter(
                np.full(len(visible), p) + jitter, visible, s=3, color=colors[col],
                alpha=0.12 if col == "de_dark" else 0.18, linewidths=0, rasterized=True, zorder=2,
            )
            if len(vals):
                ax.scatter(p, np.median(vals), marker="D", s=22, color=colors[col],
                           edgecolors="white", linewidths=0.6, zorder=6)

    _set_colored_class_xticklabels(ax, subset)
    ax.set_ylim(*y_lim)
    ax.set_yticks([t / 2 for t in range(-2, 6) if y_lim[0] <= t / 2 <= y_lim[1]])
    ax.set_xlim(0.4, len(CLASSES) + 0.6)
    ax.set_ylabel("Energy [kcal/mol]", fontsize=FONT_SIZE_LABEL)
    ax.set_xlabel("Variant class", fontsize=FONT_SIZE_LABEL, color="black")
    ax.grid(axis="y", ls="--", alpha=0.25, zorder=0)
    ax.tick_params(labelsize=FONT_SIZE_TICK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        handles=[
            Patch(facecolor=colors["de_dark"], edgecolor=colors["de_dark"], label=labels["de_dark"]),
            Patch(facecolor=colors["de_fold"], edgecolor=colors["de_fold"], label=labels["de_fold"]),
        ],
        fontsize=FONT_SIZE_LEGEND, loc="upper right", framealpha=0.9, edgecolor="#cccccc",
    )
    save_figure(fig, out_dir / "panel_a_class_box")
    plt.close(fig)
