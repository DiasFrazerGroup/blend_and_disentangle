"""M-CSA enzyme figures: Fig2C–E (simplified standalone panels)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from plotting._style import FONT_SIZE_LABEL, FONT_SIZE_LEGEND, MODEL_COLORS, apply_style, save_figure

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

# Panel D: (pure_col, blend_col, display_label, MODEL_COLORS key)
SCATTER_PAIRS = [
    ("de_fold_pure_pottsMPNN", "de_fold", "PottsMPNN", "PottsMPNN"),
    ("de_fold_pure_proteinmpnn_raw", "de_fold_blend_awsem_proteinmpnn_raw", "ProteinMPNN", "ProteinMPNN"),
    ("de_fold_pure_esmif_raw", "de_fold_blend_awsem_esmif_raw", "ESM-IF", "ESMif"),
]

# Panel E: (y-axis label, MODEL_COLORS key, score name in functional_sites_auprc_all.csv)
AUPRC_PURE_GROUPS = [
    ("PottsMPNN", "PottsMPNN", "de_dark_pure_PottsMPNN"),
    ("ProteinMPNN", "ProteinMPNN", "de_dark_pure_ProteinMPNN"),
    ("ESM-IF", "ESMif", "de_dark_pure_ESMif"),
    ("AWSEM", "AWSEM", "de_dark_pure_AWSEM"),
    ("ThermoMPNN", "ThermoMPNN", "de_dark_pure_ThermoMPNN"),
]
AUPRC_BLEND_GROUPS = [
    ("AWSEM\nPottsMPNN", "PottsMPNN", "de_dark_blend_AWSEM_PottsMPNN"),
    ("AWSEM\nProteinMPNN", "ProteinMPNN", "de_dark_blend_AWSEM_ProteinMPNN"),
    ("AWSEM\nESM-IF", "ESMif", "de_dark_blend_AWSEM_ESMif"),
]


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    primary = pd.read_csv(data_dir / "mcsa" / "site_scores.csv")
    all_models_path = data_dir / "mcsa" / "site_scores_all_models.csv"
    if all_models_path.is_file():
        # site_scores_all_models.csv is ~80 MB with ~30 columns; only load what
        # plot_tem1_heatmap/plot_panel_d actually use, to keep load fast.
        needed_cols = {"protein_id", "position", "wt_aa", "functional_literature"}
        needed_cols.update(col for col, _, _ in HEATMAP_COLS)
        header_cols = pd.read_csv(all_models_path, nrows=0).columns
        all_models = pd.read_csv(all_models_path, usecols=[c for c in header_cols if c in needed_cols])
    else:
        all_models = None
    auprc_path = data_dir / "mcsa" / "functional_sites_auprc_all.csv"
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


def plot_panel_d(all_models: pd.DataFrame, out_dir: Path) -> None:
    """Fig2D — Pure vs. AWSEM-blend ΔE^fold scatter at CSA active sites (per-protein mean)."""
    apply_style()
    active = all_models[all_models["functional_literature"].notna() & (all_models["functional_literature"] != "")].copy()
    if active.empty:
        return

    needed = []
    for pure_col, blend_col, _, _ in SCATTER_PAIRS:
        for c in (pure_col, blend_col):
            if c not in needed:
                needed.append(c)
    avail = [c for c in needed if c in active.columns]
    prot = active.groupby("protein_id")[avail].mean()

    points = []
    for pure_col, blend_col, label, color_key in SCATTER_PAIRS:
        if pure_col not in prot.columns or blend_col not in prot.columns:
            continue
        pv = prot[pure_col].dropna()
        bv = prot[blend_col].dropna()
        idx = pv.index.intersection(bv.index)
        pv, bv = pv[idx], bv[idx]
        if len(pv) == 0:
            continue
        points.append({
            "color_key": color_key, "label": label,
            "x": float(bv.mean()), "xerr": float(bv.sem()) if len(bv) > 1 else 0.0,
            "y": float(pv.mean()), "yerr": float(pv.sem()) if len(pv) > 1 else 0.0,
        })
    if not points:
        return

    fig, ax = plt.subplots(figsize=(2.76, 2.76))
    err_kw = dict(elinewidth=0.6, capsize=1.8, capthick=0.6, ecolor="0.35")
    all_v = [pt["x"] for pt in points] + [pt["y"] for pt in points]
    all_e = [pt["xerr"] for pt in points] + [pt["yerr"] for pt in points]
    lo = min(v - e for v, e in zip(all_v, all_e))
    hi = max(v + e for v, e in zip(all_v, all_e))
    span = hi - lo
    lo -= span * 0.10
    hi += span * 0.15
    for pt in points:
        color = MODEL_COLORS[pt["color_key"]]
        ax.errorbar(
            pt["x"], pt["y"], xerr=pt["xerr"], yerr=pt["yerr"], fmt="o",
            color=color, markerfacecolor=color, markeredgecolor=color,
            markersize=5.5, zorder=3, **err_kw,
        )
        ax.annotate(
            pt["label"], (pt["x"], pt["y"]), xytext=(6, 0), textcoords="offset points",
            fontsize=FONT_SIZE_LABEL - 1, color="0.20", ha="left", va="center",
            clip_on=False, zorder=5,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.75, edgecolor="none"),
        )
    ax.plot([lo, hi], [lo, hi], color="0.35", lw=0.8, ls="--", zorder=2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, ls="--", alpha=0.2, lw=0.4, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("AWSEM-IF blend\n" r"Mean $\Delta E^{fold}$ [kcal/mol]", fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel("Pure IF\n" r"Mean $\Delta E^{fold}$ [kcal/mol]", fontsize=FONT_SIZE_LABEL)
    ax.set_title(r"M-CSA Active site $\Delta E^{fold}$", fontsize=FONT_SIZE_LABEL, pad=8)
    save_figure(fig, out_dir / "panel_d_scatter")
    plt.close(fig)


def _draw_auprc_bar(ax, score_map, score_col, err_col, mk, sc, cursor, bar_h, gap_out):
    if sc not in score_map:
        return cursor, None
    row = score_map[sc]
    color = MODEL_COLORS.get(mk, "#aaaaaa")
    val = float(row[score_col])
    sem = row.get(err_col, float("nan"))
    err = float(sem) if np.isfinite(float(sem)) else 0.0
    yc = cursor + bar_h / 2
    if sc.startswith("de_dark"):
        ax.barh(yc, val, height=bar_h, facecolor="black", edgecolor=color,
                hatch="////", linewidth=0.0, alpha=0.75, align="center", zorder=3,
                xerr=err, error_kw=dict(elinewidth=0.8, capthick=0.8, capsize=2.0, ecolor=color))
    else:
        ax.barh(yc, val, height=bar_h, facecolor=color, edgecolor=color,
                hatch=None, linewidth=0.8, alpha=0.85, align="center", zorder=3,
                xerr=err, error_kw=dict(elinewidth=0.8, capthick=0.8, capsize=2.0, ecolor="0.3"))
    return cursor + bar_h + gap_out, (yc, val + err)


def plot_panel_e(auprc_all: pd.DataFrame | None, out_dir: Path) -> None:
    """Fig2E — CSA all-proteins AUPRC, pure/blend separated (Fig2D dark-energy colour style)."""
    if auprc_all is None or auprc_all.empty:
        return
    apply_style()
    score_col, err_col = "mean_per_protein_AUPRC", "sem_per_protein_AUPRC"
    score_map = auprc_all.set_index("score").to_dict("index")
    bar_h, gap_out, gap_sep = 0.30, 0.13, 0.36

    fig, ax = plt.subplots(figsize=(3.54, 3.80))
    fig.subplots_adjust(left=0.28, right=0.86, top=0.88, bottom=0.24)
    tick_pos, tick_labels = [], []
    y_pure, y_blend, xmax_vals = [], [], []
    cursor = 0.0
    for lbl, mk, sc in AUPRC_PURE_GROUPS:
        cursor, res = _draw_auprc_bar(ax, score_map, score_col, err_col, mk, sc, cursor, bar_h, gap_out)
        if res is not None:
            yc, xr = res
            tick_pos.append(yc); tick_labels.append(lbl)
            y_pure.append(yc); xmax_vals.append(xr)

    sep_y = None
    if AUPRC_BLEND_GROUPS:
        sep_y = cursor - gap_out / 2 + gap_sep / 2
        cursor += gap_sep - gap_out
        for lbl, mk, sc in AUPRC_BLEND_GROUPS:
            cursor, res = _draw_auprc_bar(ax, score_map, score_col, err_col, mk, sc, cursor, bar_h, gap_out)
            if res is not None:
                yc, xr = res
                tick_pos.append(yc); tick_labels.append(lbl)
                y_blend.append(yc); xmax_vals.append(xr)

    y_max = cursor - gap_out
    if sep_y is not None:
        ax.axhline(sep_y, color="#aaaaaa", lw=0.8, ls="--", zorder=0)
        trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
        for centers, grp_lbl in [(y_pure, "Pure"), (y_blend, "Blend")]:
            if centers:
                ax.text(1.02, (centers[0] + centers[-1]) / 2, grp_lbl, transform=trans,
                        ha="left", va="center", fontsize=FONT_SIZE_LABEL - 1.5,
                        fontweight="bold", color="#333333", clip_on=False)

    ax.set_yticks(tick_pos)
    ax.set_yticklabels(tick_labels, fontsize=FONT_SIZE_LABEL)
    ax.set_ylim(-gap_out / 2, y_max + gap_out / 2)
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    xlim_max = max(max(xmax_vals) * 1.18, 0.3) if xmax_vals else 0.3
    ax.set_xlim(0, xlim_max)
    ax.set_xlabel("Mean per-protein AUPRC ± SEM", fontsize=FONT_SIZE_LABEL)
    ax.set_title("M-CSA active site prediction\nwith dark energy", fontsize=FONT_SIZE_LABEL, pad=6)

    legend_handles = [
        Patch(facecolor=MODEL_COLORS["PottsMPNN"], label="PottsMPNN"),
        Patch(facecolor=MODEL_COLORS["ProteinMPNN"], label="ProteinMPNN"),
        Patch(facecolor=MODEL_COLORS["ESMif"], label="ESM-IF"),
        Patch(facecolor=MODEL_COLORS["AWSEM"], label="AWSEM"),
        Patch(facecolor=MODEL_COLORS["ThermoMPNN"], label="ThermoMPNN"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=3,
        bbox_to_anchor=(0.5, 0.01), bbox_transform=fig.transFigure,
        frameon=True, fontsize=FONT_SIZE_LEGEND, handlelength=1.2,
        columnspacing=0.6, handletextpad=0.4,
    )
    save_figure(fig, out_dir / "panel_e_auprc")
    plt.close(fig)
