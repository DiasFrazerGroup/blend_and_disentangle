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
    predictions = pd.read_csv(data_dir / "megascale" / "predictions.csv.gz")
    sites = pd.read_csv(data_dir / "megascale" / "site_table.csv.gz")
    calibration = pd.read_csv(data_dir / "megascale" / "blend_calibration.csv.gz")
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


def _percentile_grid(step: int = 5) -> np.ndarray:
    pts = list(range(0, 96, max(1, step))) + list(range(96, 100))
    return np.unique(np.array(sorted(set(pts)), dtype=int))


def _sem(vals: list[float]) -> float:
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return float("nan")
    return float(np.std(a, ddof=1) / np.sqrt(len(a)))


def _sweep_rmse(sites: pd.DataFrame, model_names: list[str], step: int = 5) -> pd.DataFrame:
    """RMSE per protein for sites above each de_dark percentile; mean ± SEM across proteins."""
    dd = sites["de_dark_site"].to_numpy(float)
    exp = sites["exp_site"].to_numpy(float)
    pid = sites["protein_id"].astype(str).to_numpy()
    rows = []
    for p in _percentile_grid(step):
        if p <= 0:
            mask = np.isfinite(dd)
            thr = float("nan")
        else:
            thr = float(np.quantile(dd[np.isfinite(dd)], p / 100.0))
            mask = dd >= thr
        row = {"percentile_cutoff": int(p), "de_dark_site_threshold_kcal_mol": thr}
        for m in model_names:
            col = f"{m}_site"
            pred = sites[col].to_numpy(float) if col in sites.columns else None
            rmses = []
            for prot in np.unique(pid[mask]):
                sel = mask & (pid == prot)
                if pred is None:
                    continue
                ok = np.isfinite(exp[sel]) & np.isfinite(pred[sel])
                if not np.any(ok):
                    continue
                rmses.append(float(np.sqrt(np.mean((pred[sel][ok] - exp[sel][ok]) ** 2))))
            row[f"mean_rmse_{m}"] = float(np.mean(rmses)) if rmses else float("nan")
            row[f"sem_rmse_{m}"] = _sem(rmses)
        rows.append(row)
    return pd.DataFrame(rows)


def _add_blend_columns(
    sites: pd.DataFrame, calibration: pd.DataFrame, partners: list[str]
) -> pd.DataFrame:
    """Overwrite each {partner}_site column with the per-protein AWSEM blend:

    (1 - λ) * AWSEM_site + λ * partner_site, with λ = the protein's calibrated
    best_lambda (AWSEM-vs-partner, Pearson r on natural proteins — the only
    combination in blend_calibration.csv) — falling back to the mean
    best_lambda across proteins when a protein has no calibration row.
    """
    sites = sites.copy()
    cal = calibration
    awsem = sites["AWSEM_site"].to_numpy(float)
    for partner in partners:
        pcol = f"{partner}_site"
        if pcol not in sites.columns:
            continue
        partner_cal = cal[cal["model_2"] == partner]
        lam_lookup = partner_cal.set_index("protein_id")["best_lambda"].to_dict()
        mean_lam = float(partner_cal["best_lambda"].mean()) if lam_lookup else 0.5
        lams = sites["protein_id"].astype(str).map(lambda pid: lam_lookup.get(pid, mean_lam)).to_numpy(float)
        part = sites[pcol].to_numpy(float)
        sites[pcol] = (1.0 - lams) * awsem + lams * part
    return sites


def plot_rmse_panel(
    ax: plt.Axes,
    sites: pd.DataFrame,
    model_names: list[str],
    title: str,
    blend: bool = False,
    calibration: pd.DataFrame | None = None,
) -> None:
    """RMSE vs dark-energy percentile.

    Fig2A (blend=False): each pure model plotted individually.
    Fig2B (blend=True): AWSEM blended with each other model, per-protein
    optimal λ from `calibration` — AWSEM itself is not plotted since every
    blend curve already includes it as the fixed base.
    """
    if blend:
        if calibration is None:
            raise ValueError("calibration is required when blend=True")
        partners = [m for m in model_names if m != "AWSEM"]
        sites = _add_blend_columns(sites, calibration, partners)
        curve_names = partners
    else:
        curve_names = model_names

    rmse_df = _sweep_rmse(sites, curve_names)
    # pct=100 (tail=0) is dropped: undefined on a log axis
    rmse_df = rmse_df[rmse_df["percentile_cutoff"] < 100].copy()
    pct = rmse_df["percentile_cutoff"].to_numpy()
    thr = rmse_df["de_dark_site_threshold_kcal_mol"].to_numpy()
    tail = 100.0 - pct  # fraction of sites retained (x-axis)
    n_prot = sites["protein_id"].nunique()

    for m in curve_names:
        mcol = f"mean_rmse_{m}"
        scol = f"sem_rmse_{m}"
        if mcol not in rmse_df.columns:
            continue
        y = rmse_df[mcol].to_numpy(float)
        sem = rmse_df[scol].to_numpy(float)
        valid = np.isfinite(y)
        color = MODEL_COLORS.get(m, "gray")
        label = f"AWSEM+{m}" if blend else m
        ax.plot(tail[valid], y[valid], color=color, lw=1.2, label=label, zorder=3)
        sem_lo = np.where(np.isfinite(sem), y - sem, np.nan)
        sem_hi = np.where(np.isfinite(sem), y + sem, np.nan)
        ax.fill_between(tail[valid], sem_lo[valid], sem_hi[valid], color=color, alpha=0.12, zorder=2)

    ax.set_xscale("log")
    tail_vals = np.sort(tail)
    ax.set_xlim(tail_vals.max() * 1.3, max(tail_vals.min() * 0.8, 0.5))
    tick_tail = np.array([1, 2, 5, 10, 20, 50, 100])
    tick_tail = tick_tail[(tick_tail >= tail.min() * 0.9) & (tick_tail <= tail.max() * 1.1)]
    ax.set_xticks(tick_tail)
    ax.get_xaxis().set_minor_formatter(plt.NullFormatter())
    tick_pcts = 100.0 - tick_tail
    tick_thrs = [thr[np.argmin(np.abs(pct - p))] if len(pct) else float("nan") for p in tick_pcts]
    ax.set_xticklabels(
        [f"{int(t)}%\n{'' if not np.isfinite(th) else f'{th:.1f}'}" for t, th in zip(tick_tail, tick_thrs)]
    )
    # Matches the label used in the final assembled Fig2A/B (make_AB_panels overrides
    # the more verbose default label from figure1.py's standalone _rmse_panel).
    ax.set_xlabel(r"Dark Energy percentiles [kcal mol$^{-1}$]", fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel(r"RMSE (kcal mol$^{-1}$, mean ± SEM)")
    ax.set_title(title, fontsize=FONT_SIZE_LABEL)
    ax.grid(True, linewidth=0.3, alpha=0.4, which="both")
    ax.text(0.97, 0.96, f"n = {n_prot} proteins", transform=ax.transAxes,
            ha="right", va="top", fontsize=FONT_SIZE_LEGEND, color="0.35")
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
    """Fig2A (pure models) + Fig2B (AWSEM blends), side by side sharing the y-axis
    (Row 0 of the assembled Fig2)."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True)
    for ax, stem, title in zip(axes, ("rmse_pure", "rmse_blend"), ("Pure models", "Blend models")):
        is_blend = stem == "rmse_blend"
        plot_rmse_panel(
            ax, sites, MODEL_COLS, title, blend=is_blend,
            calibration=calibration if is_blend else None,
        )
    axes[1].set_ylabel("")
    fig.tight_layout()
    save_figure(fig, out_dir / "rmse_panels")
    plt.close(fig)
