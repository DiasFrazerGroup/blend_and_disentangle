"""M-CSA enzyme figures: Fig2C–E (simplified standalone panels)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plotting._style import FONT_SIZE_LABEL, MODEL_COLORS, apply_style, save_figure

TEM1_ID = "1btl_A_26-490"
TEM1_PDB_OFFSET = 25
TEM1_VMAX = 2.5
# (csv_column, display_label, group) — matches publication_blends Fig2 HEATMAP_COLS
HEATMAP_COLS = [
    ("de_fold_pure_pottsMPNN", "PottsMPNN", "pure"),
    ("de_fold_pure_proteinmpnn_raw", "ProteinMPNN", "pure"),
    ("de_fold_pure_esmif_raw", "ESM-IF", "pure"),
    ("de_fold_pure_awsem", "AWSEM", "pure"),
    ("de_fold_pure_thermompnn", "ThermoMPNN", "pure"),
    ("de_fold", "AWSEM\nPottsMPNN", "blend"),
    ("de_fold_blend_awsem_proteinmpnn_raw", "AWSEM\nProteinMPNN", "blend"),
    ("de_fold_blend_awsem_esmif_raw", "AWSEM\nESM-IF", "blend"),
]


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    primary = pd.read_csv(data_dir / "mcsa" / "site_scores.csv")
    all_models_path = data_dir / "mcsa" / "site_scores_all_models.csv"
    if all_models_path.is_file():
        # site_scores_all_models.csv is ~80 MB with ~30 columns; only load what
        # plot_tem1_heatmap actually uses, to keep load fast.
        needed_cols = {"protein_id", "position", "wt_aa", "functional_literature"}
        needed_cols.update(col for col, _, _ in HEATMAP_COLS)
        header_cols = pd.read_csv(all_models_path, nrows=0).columns
        all_models = pd.read_csv(all_models_path, usecols=[c for c in header_cols if c in needed_cols])
    else:
        all_models = None
    auprc_path = data_dir / "mcsa" / "functional_sites_auprc_monomer.csv"
    auprc = pd.read_csv(auprc_path) if auprc_path.is_file() else None
    return primary, all_models, auprc


def plot_tem1_heatmap(all_models: pd.DataFrame, out_dir: Path) -> None:
    """Fig2C — TEM-1 active-site ΔE^fold heatmap: pure vs. AWSEM-blend models,
    plus an "All sites (mean)" summary row."""
    apply_style()
    tem1 = all_models[all_models["protein_id"] == TEM1_ID].copy()
    func = tem1[tem1["functional_literature"].notna() & (tem1["functional_literature"] != "")]
    if func.empty:
        return

    func_rows = []
    for pos, g in func.groupby("position"):
        wt_aa = g["wt_aa"].iloc[0]
        func_rows.append((int(pos), f"{wt_aa}{int(pos) + TEM1_PDB_OFFSET}"))
    func_rows.sort(key=lambda x: x[0])

    n_cols = len(HEATMAP_COLS)
    matrix = np.full((len(func_rows), n_cols), np.nan)
    for i, (pos, _) in enumerate(func_rows):
        row = func[func["position"] == pos]
        if row.empty:
            continue
        for j, (col, _, _) in enumerate(HEATMAP_COLS):
            if col in row.columns:
                matrix[i, j] = float(row[col].to_numpy()[0])

    all_means = np.array(
        [float(tem1[col].mean()) if col in tem1.columns else np.nan for col, _, _ in HEATMAP_COLS]
    )
    full_matrix = np.vstack([matrix, all_means[np.newaxis, :]])
    row_labels = [lbl for _, lbl in func_rows] + ["All sites\n(mean)"]
    n_rows = full_matrix.shape[0]

    fig, ax = plt.subplots(figsize=(6, 0.35 * n_rows + 1.5))
    cmap = plt.get_cmap("RdBu_r")
    norm = mcolors.TwoSlopeNorm(vmin=-TEM1_VMAX, vcenter=0, vmax=TEM1_VMAX)
    im = ax.imshow(full_matrix, cmap=cmap, norm=norm, aspect="auto")

    ax.axhline(n_rows - 1.5, color="black", lw=1.0, zorder=3)
    n_pure = sum(1 for _, _, g in HEATMAP_COLS if g == "pure")
    ax.axvline(n_pure - 0.5, color="gray", lw=1.0, ls="--", zorder=3)

    for i in range(n_rows):
        for j in range(n_cols):
            val = full_matrix[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=5.5, color="white" if abs(val) > 1.5 else "black")

    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=7)
    ax.set_ylabel("Active sites", fontsize=FONT_SIZE_LABEL)
    col_labels = [lbl for _, lbl, _ in HEATMAP_COLS]
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(col_labels, fontsize=6.5, ha="right", rotation=38, rotation_mode="anchor")
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_title(r"TEM-1 $\beta$-lactamase — $\Delta E^{fold}$ at active sites", fontsize=FONT_SIZE_LABEL, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.06, pad=0.02, label=r"$\Delta E^{fold}$ [kcal mol$^{-1}$]")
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
    if "model" not in df.columns:
        for label_col in ("feature", "score"):
            if label_col in df.columns:
                df = df.rename(columns={label_col: "model"})
                break
    ycol = "AUPRC" if "AUPRC" in df.columns else "auprc" if "auprc" in df.columns else df.columns[2]
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(range(len(df)), df[ycol], color="0.4")
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["model"], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("AUPRC")
    ax.set_title("Active site prediction", fontsize=FONT_SIZE_LABEL)
    save_figure(fig, out_dir / "active_site_auprc")
    plt.close(fig)
