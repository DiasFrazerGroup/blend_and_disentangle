"""Cancer gene figures: Fig3 (simplified panels)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plotting._style import FONT_SIZE_LABEL, apply_style, save_figure

COLOR_FOLD = "#2ca02c"
COLOR_DARK = "black"
COLOR_TSG = "#2171b5"
COLOR_ONC = "#de2d26"


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    observed = pd.read_csv(data_dir / "cancer" / "observed_variants.csv")
    ref = pd.read_csv(data_dir / "human_subset" / "reference_dark_energy.csv")
    ref["de_evo"] = ref["de_fold"] + ref["de_dark"]
    threshold_90 = float(np.percentile(ref["de_evo"].dropna(), 90))
    return observed, ref, threshold_90


def plot_observed_distribution(observed: pd.DataFrame, gene_type: str, out_path: Path) -> None:
    """Fig3A/B style — de_fold vs de_dark for observed variants."""
    apply_style()
    sub = observed[observed["gene_type"] == gene_type].copy()
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(sub["de_fold"], sub["de_dark"], s=8, alpha=0.5, c=COLOR_ONC if "Onco" in gene_type else COLOR_TSG)
    ax.axhline(0, color="0.8", lw=0.5)
    ax.axvline(0, color="0.8", lw=0.5)
    ax.set_xlabel(r"ΔE$_{\mathrm{fold}}$ [kcal mol$^{-1}$]")
    ax.set_ylabel(r"ΔE$_{\mathrm{dark}}$ [kcal mol$^{-1}$]")
    ax.set_title(gene_type, fontsize=FONT_SIZE_LABEL)
    save_figure(fig, out_path)
    plt.close(fig)


def plot_top10_gene_bars(observed: pd.DataFrame, threshold: float, out_dir: Path) -> None:
    """Fig3G style — mean de_fold/de_dark for genes in top 10% evolutionary energy."""
    apply_style()
    df = observed.copy()
    df["de_evo"] = df["de_fold"] + df["de_dark"]
    top = df[df["de_evo"] >= threshold].copy()
    if "gene_name" not in top.columns:
        return
    agg = top.groupby(["gene_name", "gene_type"], as_index=False).agg(
        de_fold=("de_fold", "mean"),
        de_dark=("de_dark", "mean"),
        n=("de_fold", "count"),
    )
    agg = agg[agg["n"] >= 5].sort_values("de_fold")
    if agg.empty:
        return

    fig, ax = plt.subplots(figsize=(max(6, len(agg) * 0.25), 3.5))
    x = np.arange(len(agg))
    ax.bar(x, agg["de_fold"], color=COLOR_FOLD, label=r"ΔE$_{\mathrm{fold}}$")
    ax.bar(x, agg["de_dark"], bottom=agg["de_fold"], color=COLOR_DARK, label=r"ΔE$_{\mathrm{dark}}$")
    colors = [COLOR_TSG if "Suppressor" in gt else COLOR_ONC for gt in agg["gene_type"]]
    ax.set_xticks(x)
    ax.set_xticklabels(agg["gene_name"], rotation=90, fontsize=6, color=colors)
    ax.set_ylabel(r"Mean energy [kcal mol$^{-1}$]")
    ax.set_title("Top 10% evolutionary energy — observed variants", fontsize=FONT_SIZE_LABEL)
    ax.legend(fontsize=7)
    save_figure(fig, out_dir / "gene_stacked_top10pct")
    plt.close(fig)
