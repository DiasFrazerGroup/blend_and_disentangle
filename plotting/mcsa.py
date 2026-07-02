"""M-CSA enzyme figures: Fig2C–E (simplified standalone panels)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plotting._style import FONT_SIZE_LABEL, MODEL_COLORS, apply_style, save_figure

TEM1_ID = "1btl_A_26-490"
TEM1_HEATMAP_COLS = [
    ("de_fold", "AWSEM\nPottsMPNN"),
    ("de_fold_pure_pottsMPNN", "PottsMPNN"),
    ("de_fold_pure_proteinmpnn_ddg", "ProteinMPNN"),
    ("de_fold_blend_awsem_esmif_ddg", "AWSEM\nESM-IF"),
]


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    primary = pd.read_csv(data_dir / "mcsa" / "site_scores.csv")
    all_models_path = data_dir / "mcsa" / "site_scores_all_models.csv"
    all_models = pd.read_csv(all_models_path) if all_models_path.is_file() else None
    auprc_path = data_dir / "mcsa" / "functional_sites_auprc_monomer.csv"
    auprc = pd.read_csv(auprc_path) if auprc_path.is_file() else None
    return primary, all_models, auprc


def plot_tem1_heatmap(all_models: pd.DataFrame, out_dir: Path) -> None:
    """Fig2C — TEM-1 active-site heatmap."""
    apply_style()
    df = all_models[all_models["protein_id"] == TEM1_ID].copy()
    active = df[df["functional_literature"].notna() & (df["functional_literature"] != "")]
    if active.empty:
        return
    active = active.sort_values("position")
    positions = active["position"].astype(int).tolist()
    labels = [f"{p}" for p in positions]
    matrix = np.array([active[col].astype(float).values for col, _ in TEM1_HEATMAP_COLS])
    col_labels = [label for _, label in TEM1_HEATMAP_COLS]

    fig, ax = plt.subplots(figsize=(max(4, len(positions) * 0.35), 2.5))
    im = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(positions)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(col_labels)))
    ax.set_yticklabels(col_labels, fontsize=7)
    ax.set_title("TEM-1 β-lactamase — ΔE_fold at active sites", fontsize=FONT_SIZE_LABEL)
    fig.colorbar(im, ax=ax, label=r"ΔE$_{\mathrm{fold}}$ [kcal mol$^{-1}$]")
    save_figure(fig, out_dir / "tem1_active_site_heatmap")
    plt.close(fig)


def plot_active_site_scatter(primary: pd.DataFrame, out_dir: Path) -> None:
    """Fig2D — mean ΔE_fold at active sites (per protein)."""
    apply_style()
    active = primary[primary["is_active_site"]].copy()
    agg = active.groupby("protein_id", as_index=False).agg(
        de_fold_mean=("de_fold", "mean"),
        de_fold_sem=("de_fold", "sem"),
    )
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.errorbar(
        range(len(agg)),
        agg["de_fold_mean"],
        yerr=agg["de_fold_sem"],
        fmt="o",
        ms=3,
        color=MODEL_COLORS["PottsMPNN"],
        ecolor="0.5",
        capsize=1,
    )
    ax.set_xlabel("Protein index")
    ax.set_ylabel(r"Mean ΔE$_{\mathrm{fold}}$ at active sites [kcal mol$^{-1}$]")
    ax.set_title("CSA active sites", fontsize=FONT_SIZE_LABEL)
    save_figure(fig, out_dir / "active_site_de_fold")
    plt.close(fig)


def plot_auprc(auprc: pd.DataFrame | None, out_dir: Path) -> None:
    """Fig2E — functional site AUPRC."""
    if auprc is None or auprc.empty:
        return
    apply_style()
    df = auprc.copy()
    if "model" not in df.columns and "feature" in df.columns:
        df = df.rename(columns={"feature": "model"})
    ycol = "auprc" if "auprc" in df.columns else df.columns[2]
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(range(len(df)), df[ycol], color="0.4")
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["model"], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("AUPRC")
    ax.set_title("Active site prediction", fontsize=FONT_SIZE_LABEL)
    save_figure(fig, out_dir / "active_site_auprc")
    plt.close(fig)
