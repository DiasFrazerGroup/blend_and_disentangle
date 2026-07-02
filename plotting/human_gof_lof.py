"""Human GoF/LoF figures: Fig4 (simplified panels)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plotting._style import FONT_SIZE_LABEL, apply_style, save_figure

CLASSES = ["HI", "AR", "Other LOF", "GOF", "gnomAD"]
CLASS_COLORS = {
    "HI": "#2171b5",
    "AR": "#2171b5",
    "Other LOF": "#2171b5",
    "GOF": "#de2d26",
    "gnomAD": "#636363",
}
PCT_LEVELS = [100, 90, 80, 70, 60, 50, 40, 30, 20, 10]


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


def plot_class_means(df: pd.DataFrame, thresholds: dict[int, float], out_dir: Path) -> None:
    """Fig4A — mean de_fold / de_dark by mechanism class up to 10% threshold."""
    apply_style()
    thr10 = thresholds[10]
    sub = df[df["de_evo"] >= thr10]

    stats = []
    for cls in CLASSES:
        csub = sub[sub["class"] == cls]
        stats.append({
            "class": cls,
            "de_fold": csub["de_fold"].mean(),
            "de_dark": csub["de_dark"].mean(),
            "n": len(csub),
        })
    tab = pd.DataFrame(stats)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    x = np.arange(len(tab))
    w = 0.35
    ax.bar(x - w / 2, tab["de_fold"], w, color="#2ca02c", label=r"ΔE$_{\mathrm{fold}}$")
    ax.bar(x + w / 2, tab["de_dark"], w, color="black", label=r"ΔE$_{\mathrm{dark}}$")
    ax.set_xticks(x)
    ax.set_xticklabels(tab["class"], rotation=30, ha="right")
    ax.set_ylabel(r"Mean energy [kcal mol$^{-1}$]")
    ax.set_title("Human GoF/LoF variants — top 10% evolutionary energy", fontsize=FONT_SIZE_LABEL)
    ax.legend(fontsize=7)
    save_figure(fig, out_dir / "class_means_top10pct")
    plt.close(fig)


def plot_kcnj2_scatter(annotated: pd.DataFrame, out_dir: Path) -> None:
    """Fig4B — KCNJ2 HGMD variants scatter."""
    apply_style()
    sub = annotated[(annotated["Gene"] == "KCNJ2") & (annotated["Class"] == "HGMD Disesae")]
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(sub["de_fold"], sub["de_dark"], s=20, c=CLASS_COLORS["GOF"], alpha=0.8)
    ax.axhline(0, color="0.8", lw=0.5)
    ax.axvline(0, color="0.8", lw=0.5)
    ax.set_xlabel(r"ΔE$_{\mathrm{fold}}$ [kcal mol$^{-1}$]")
    ax.set_ylabel(r"ΔE$_{\mathrm{dark}}$ [kcal mol$^{-1}$]")
    ax.set_title("KCNJ2 HGMD variants", fontsize=FONT_SIZE_LABEL)
    save_figure(fig, out_dir / "kcnj2_scatter")
    plt.close(fig)
