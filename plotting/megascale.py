"""Megascale figures: Fig1 blend curves and Fig2A/B RMSE panels."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from plotting._style import (
    ARTIFICIAL_BACKGROUNDS,
    FONT_SIZE_LABEL,
    FONT_SIZE_LEGEND,
    MODEL_COLORS,
    NATURAL_BACKGROUNDS,
    apply_style,
    save_figure,
)

N_LAMBDA = 51
MODEL_COLS = ["AWSEM", "PottsMPNN", "ProteinMPNN", "ESMif"]


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions = pd.read_csv(data_dir / "megascale" / "predictions.csv")
    sites = pd.read_csv(data_dir / "megascale" / "site_table.csv")
    calibration = pd.read_csv(data_dir / "megascale" / "blend_calibration.csv")
    return predictions, sites, calibration


def plot_blend_pearson(
    ax: plt.Axes,
    df: pd.DataFrame,
    model_1: str,
    backgrounds: set[str] | None,
    title: str,
) -> None:
    """Pearson r vs blend weight λ (Fig1 panels)."""
    sub = df if backgrounds is None else df[df["background"].isin(backgrounds)]
    sub = sub.dropna(subset=["exp_ddG"])
    lambdas = np.linspace(0, 1, N_LAMBDA)

    for m2 in MODEL_COLS:
        if m2 == model_1:
            continue
        cols = ["protein_id", "exp_ddG", model_1, m2]
        if not all(c in sub.columns for c in cols):
            continue
        g = sub[cols].dropna()
        curves = []
        for _, grp in g.groupby("protein_id"):
            if len(grp) < 2:
                continue
            x = grp["exp_ddG"].values
            s = grp[model_1].values
            d = grp[m2].values
            rs = [pearsonr(x, (1 - lam) * s + lam * d)[0] for lam in lambdas]
            curves.append(rs)
        if not curves:
            continue
        mat = np.array(curves)
        mean_r = np.nanmean(mat, axis=0)
        sem_r = np.nanstd(mat, axis=0, ddof=1) / np.sqrt(mat.shape[0])
        color = MODEL_COLORS.get(m2, "gray")
        ax.plot(lambdas, mean_r, color=color, lw=1.2, label=m2)
        ax.fill_between(lambdas, mean_r - sem_r, mean_r + sem_r, color=color, alpha=0.12)

    ax.set_title(title, fontsize=FONT_SIZE_LABEL)
    ax.set_xlabel("Blend weight λ")
    ax.set_ylabel("Pearson $r$ (mean ± SEM)")
    ax.set_xlim(0, 1)
    ax.grid(True, linewidth=0.3, alpha=0.4)
    n_prot = sub["protein_id"].nunique()
    ax.text(
        0.97, 0.04, f"n = {n_prot} proteins",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=FONT_SIZE_LEGEND, color="0.35",
    )


def _sweep_rmse(sites: pd.DataFrame, model_names: list[str], step: int = 5) -> pd.DataFrame:
    percentiles = list(range(0, 100, step)) + [96, 97, 98, 99]
    rows = []
    for pct in percentiles:
        thr = np.percentile(sites["de_dark_site"].dropna(), pct)
        tail = sites[sites["de_dark_site"] >= thr]
        row = {
            "percentile_cutoff": pct,
            "de_dark_site_threshold_kcal_mol": thr,
            "n_sites": len(tail),
        }
        for m in model_names:
            col = f"{m}_site"
            if col not in tail.columns:
                continue
            err = tail[f"{m}_site"] - tail["exp_site"]
            row[f"mean_rmse_{m}"] = np.sqrt((err ** 2).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def plot_rmse_panel(
    ax: plt.Axes,
    sites: pd.DataFrame,
    model_names: list[str],
    title: str,
    blend: bool = False,
    calibration: pd.DataFrame | None = None,
) -> None:
    """RMSE vs dark-energy percentile (Fig2A pure, Fig2B blend)."""
    rmse_df = _sweep_rmse(sites, model_names)
    pct = rmse_df["percentile_cutoff"].to_numpy()
    thr = rmse_df["de_dark_site_threshold_kcal_mol"].to_numpy()
    tail = 100 - pct

    for m in model_names:
        col = f"mean_rmse_{m}"
        if col not in rmse_df.columns:
            continue
        y = rmse_df[col].to_numpy()
        mask = np.isfinite(y) & (tail > 0)
        color = MODEL_COLORS.get(m, "gray")
        ax.plot(thr[mask], y[mask], color=color, lw=1.2, label=m)

    ax.set_xscale("log")
    ax.set_title(title, fontsize=FONT_SIZE_LABEL)
    ax.set_xlabel(r"Dark energy threshold [kcal mol$^{-1}$]")
    ax.set_ylabel("Site RMSE [kcal mol$^{-1}$]")
    ax.legend(fontsize=FONT_SIZE_LEGEND, loc="upper left")


def make_blend_panels(predictions: pd.DataFrame, out_dir: Path) -> None:
    """Fig1-style blend curves: three scopes × AWSEM as model 1."""
    apply_style()
    scopes = [
        ("all_proteins", None, "All proteins"),
        ("natural", NATURAL_BACKGROUNDS, "Natural proteins"),
        ("denovo", ARTIFICIAL_BACKGROUNDS, "De novo proteins"),
    ]
    for key, bgs, title in scopes:
        fig, ax = plt.subplots(figsize=(3.5, 3.5))
        plot_blend_pearson(ax, predictions, "AWSEM", bgs, title)
        ax.legend(fontsize=FONT_SIZE_LEGEND)
        save_figure(fig, out_dir / f"blend_pearson_{key}")
        plt.close(fig)


def make_rmse_panels(
    sites: pd.DataFrame,
    calibration: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Fig2A (pure) and Fig2B (blend placeholder — pure models shown)."""
    apply_style()
    for stem, title in (("rmse_pure", "Pure models"), ("rmse_blend", "Blend models")):
        fig, ax = plt.subplots(figsize=(3.5, 3.4))
        plot_rmse_panel(ax, sites, MODEL_COLS, title, blend=(stem == "rmse_blend"))
        save_figure(fig, out_dir / stem)
        plt.close(fig)
