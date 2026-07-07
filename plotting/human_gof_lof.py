"""Human GoF/LoF figures: Fig4 panels A and B.

Reproduces the published panel designs as standalone panels — no composite
layout, no other panels.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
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
    annotated = pd.read_csv(data_dir / "human_gof_lof" / "annotated_variants.csv.gz")
    ref = pd.read_csv(data_dir / "human_subset" / "reference_dark_energy.csv.gz")
    ref["de_evo"] = ref["de_fold"] + ref["de_dark"]
    thresholds = {p: float(np.percentile(ref["de_evo"].dropna(), 100 - p)) for p in PCT_LEVELS}
    return annotated, thresholds


def _prepare_class_df(annotated: pd.DataFrame) -> pd.DataFrame:
    df = annotated.copy()
    df["de_fold"] = df["de_fold_blend_awsem_pottsmpnn"]
    df["de_dark"] = df["de_dark_blend_awsem_pottsmpnn"]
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

    fig, ax = plt.subplots(figsize=(4.30, 3.20))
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
        fontsize=FONT_SIZE_LEGEND, loc="upper left", framealpha=0.9, edgecolor="#cccccc",
    )
    save_figure(fig, out_dir / "panel_a_class_box")
    plt.close(fig)


def _gof_bar_col(base: str, suffix: str) -> str:
    return base if suffix == "" else f"{base}_{suffix}"


def _bootstrap_median_ci(series: pd.Series, n_boot: int = 2000, ci: float = 95.0, seed: int = 42) -> tuple[float, float]:
    """Bootstrap 95% CI half-widths for the median: (median - lo, hi - median)."""
    data = series.dropna().to_numpy()
    n = len(data)
    if n < 2:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_meds = np.median(data[idx], axis=1)
    lo = np.percentile(boot_meds, (100.0 - ci) / 2.0)
    hi = np.percentile(boot_meds, 100.0 - (100.0 - ci) / 2.0)
    med = float(np.median(data))
    return float(med - lo), float(hi - med)


_ERR_KW = dict(elinewidth=0.7, capsize=2.0, capthick=0.7, ecolor="#333333")

GOF_BAR_MODEL_COLORS = {
    "PottsMPNN": "#2ca02c",
    "ProteinMPNN": "#00acc1",
    "ESMif": "#d62728",
    "AWSEM": "#1f77b4",
    "ThermoMPNN": "#ff7f0e",
}
GOF_BAR_PURE_MODELS = [
    ("pure_pottsMPNN", "PottsMPNN", "PottsMPNN"),
    ("pure_proteinmpnn", "ProteinMPNN", "ProteinMPNN"),
    ("pure_esmif", "ESM-IF", "ESMif"),
    ("pure_thermompnn", "ThermoMPNN", "ThermoMPNN"),
]
GOF_BAR_BLEND_MODELS = [
    ("", "AWSEM\nPottsMPNN", "PottsMPNN"),
    ("blend_awsem_proteinmpnn", "AWSEM\nProteinMPNN", "ProteinMPNN"),
    ("blend_awsem_esmif", "AWSEM\nESM-IF", "ESMif"),
]
GOF_BAR_ALL_MODELS = GOF_BAR_PURE_MODELS + GOF_BAR_BLEND_MODELS


def plot_panel_b(df: pd.DataFrame, thresholds: dict[int, float], out_dir: Path) -> None:
    """Fig4B — GOF median ΔE^fold/ΔE^dark horizontal bar, Fig2D style.

    Each model group shows a ΔE^fold bar (solid, model colour) above a
    ΔE^dark bar (black fill, model-colour hatch). Pure and Blend sections are
    labelled on the right; legend has two entries only (fold / dark).
    """
    apply_style()
    gof = df[df["class"] == "GOF"].copy()
    subset = gof[gof["de_evo"] >= thresholds[100]]

    bar_h, gap_in, gap_out = 0.22, 0.02, 0.14
    n_pure = len(GOF_BAR_PURE_MODELS)

    y_positions, y_heights, bar_values, bar_cis, bar_colors, bar_hatches = [], [], [], [], [], []
    y_tick_pos, y_tick_labels = [], []
    section_bounds: dict[str, list[tuple[float, float]]] = {"Pure": [], "Blend": []}

    cursor = 0.0
    for i, (suffix, label, color_key) in enumerate(GOF_BAR_ALL_MODELS):
        color = GOF_BAR_MODEL_COLORS[color_key]
        group_start = cursor
        section = "Pure" if i < n_pure else "Blend"

        fold_series = subset[_gof_bar_col("de_fold", suffix)]
        y_positions.append(cursor)
        y_heights.append(bar_h)
        bar_values.append(float(fold_series.dropna().median()))
        bar_cis.append(_bootstrap_median_ci(fold_series))
        bar_colors.append(color)
        bar_hatches.append(None)
        cursor += bar_h + gap_in

        dark_series = subset[_gof_bar_col("de_dark", suffix)]
        y_positions.append(cursor)
        y_heights.append(bar_h)
        bar_values.append(float(dark_series.dropna().median()))
        bar_cis.append(_bootstrap_median_ci(dark_series))
        bar_colors.append(color)
        bar_hatches.append("////")
        cursor += bar_h

        y_tick_pos.append((group_start + cursor) / 2)
        y_tick_labels.append(label)
        section_bounds[section].append((group_start, cursor))
        cursor += gap_out

    fig, ax = plt.subplots(figsize=(3.4, 4.0))
    for y, val, h, col, hatch, ci in zip(y_positions, bar_values, y_heights, bar_colors, bar_hatches, bar_cis):
        if np.isfinite(val):
            xerr = [[ci[0]], [ci[1]]]
            if hatch:
                ax.barh(y, val, height=h, facecolor="black", edgecolor=col, hatch=hatch,
                        linewidth=0.0, alpha=0.75, align="edge", xerr=xerr, error_kw=_ERR_KW)
            else:
                ax.barh(y, val, height=h, color=col, edgecolor=col, alpha=0.85,
                        align="edge", xerr=xerr, error_kw=_ERR_KW)

    ax.axvline(0, color="#888888", lw=0.6, ls="--", zorder=1)

    finite_hi = [v + c[1] for v, c in zip(bar_values, bar_cis) if np.isfinite(v)]
    x_max = max(finite_hi) if finite_hi else 1.0
    ax.set_xlim(0, x_max + x_max * 0.08)

    pure_end = section_bounds["Pure"][-1][1]
    blend_start = section_bounds["Blend"][0][0]
    ax.axhline((pure_end + blend_start) / 2, color="#cccccc", lw=0.8, ls="--", zorder=0)

    ax.set_yticks(y_tick_pos)
    ax.set_yticklabels(y_tick_labels, fontsize=FONT_SIZE_TICK - 1, linespacing=1.25)
    ax.set_ylim(-gap_out / 2, cursor - gap_out + gap_out / 2)
    ax.invert_yaxis()

    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for section, bounds in section_bounds.items():
        ymid = (bounds[0][0] + bounds[-1][1]) / 2
        ax.text(1.02, ymid, section, transform=trans, ha="left", va="center",
                fontsize=FONT_SIZE_TICK - 1.5, fontweight="bold", color="#333333", clip_on=False)

    ax.set_xlabel("Median energy [kcal/mol]", fontsize=FONT_SIZE_LABEL)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", ls="--", alpha=0.2, zorder=0)
    ax.tick_params(labelsize=FONT_SIZE_TICK - 1)

    green = GOF_BAR_MODEL_COLORS["PottsMPNN"]
    ax.legend(
        handles=[
            Patch(facecolor=green, edgecolor=green, alpha=0.85, label=r"$\Delta E^{fold}$"),
            Patch(facecolor="black", edgecolor=green, alpha=0.75, hatch="////", label=r"$\Delta E^{dark}$"),
        ],
        fontsize=FONT_SIZE_LEGEND, loc="lower right", framealpha=0.9, edgecolor="#cccccc",
        handlelength=1.4, columnspacing=0.8,
    )
    ax.set_title(f"GOF variants (n={len(subset):,})", fontsize=FONT_SIZE_LABEL, pad=4, color=CLASS_COLORS["GOF"])
    save_figure(fig, out_dir / "panel_b_gof_bar")
    plt.close(fig)
