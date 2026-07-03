"""Cancer gene figures: Fig3 panels A, B (ΔE distribution) and G (per-gene stacked energies).

Ports `publication_blends/scripts_figures/Fig3/make_Fig3.py` (draw_distribution_panel)
and `make_Fig3G.py` (draw_gene_stacked_panel) as standalone panels — no composite
multi-panel layout, no arrow annotations.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plotting._style import FONT_SIZE_LABEL, FONT_SIZE_LEGEND, apply_style, save_figure

COLOR_FOLD = "#2ca02c"
COLOR_DARK = "black"
COLOR_TSG = "#2171b5"
COLOR_ONC = "#de2d26"

# ── Panels A/B ────────────────────────────────────────────────────────────────
PCT_LEVELS = [100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 5]
LABEL_PCTS = {90, 60, 30, 5}
DIST_PANELS = [
    ("Oncogene", COLOR_ONC),
    ("Tumor Suppressor Gene", COLOR_TSG),
]

# ── Panel G ───────────────────────────────────────────────────────────────────
MIN_TOP = 3  # min variants in top-N% subset to include a gene
GENE_LABEL_OVERRIDES: dict[str, tuple[str, str]] = {
    "IDH1": ("IDH1*", "black"),  # neomorphic GoF gene listed as TSG but shown in black
}


def load_data(data_dir: Path) -> tuple[pd.DataFrame, dict[int, float], list[float]]:
    observed = pd.read_csv(data_dir / "cancer" / "observed_variants.csv")
    observed["de_evo"] = observed["de_fold"] + observed["de_dark"]
    observed["gene_type_broad"] = observed["gene_type"].replace(
        {"Kinase Oncogene": "Oncogene", "GTPase Oncogene": "Oncogene"}
    )

    ref = pd.read_csv(data_dir / "human_subset" / "reference_dark_energy.csv", usecols=["de_fold", "de_dark"])
    ref["de_evo"] = ref["de_fold"] + ref["de_dark"]
    thresholds = {p: float(np.percentile(ref["de_evo"].dropna(), 100 - p)) for p in PCT_LEVELS}
    threshold_values = [thresholds[p] for p in PCT_LEVELS]
    return observed, thresholds, threshold_values


def _mean_sem(series: pd.Series) -> tuple[float, float]:
    s = series.dropna()
    if len(s) == 0:
        return float("nan"), float("nan")
    return float(s.mean()), float(s.sem()) if len(s) > 1 else 0.0


def _compute_distribution_stats(df: pd.DataFrame, thresholds: dict[int, float]) -> dict:
    stats: dict = {}
    for gene_type, _ in DIST_PANELS:
        subset_all = df[df["gene_type_broad"] == gene_type]
        stats[gene_type] = {
            "de_fold": {"mean": [], "sem": [], "n": []},
            "de_dark": {"mean": [], "sem": [], "n": []},
        }
        for pct in PCT_LEVELS:
            subset = subset_all[subset_all["de_evo"] >= thresholds[pct]]
            for col in ("de_fold", "de_dark"):
                mean, sem = _mean_sem(subset[col])
                stats[gene_type][col]["mean"].append(mean)
                stats[gene_type][col]["sem"].append(sem)
                stats[gene_type][col]["n"].append(len(subset))
    return stats


def plot_de_distribution(
    observed: pd.DataFrame,
    thresholds: dict[int, float],
    threshold_values: list[float],
    gene_type: str,
    title_color: str,
    out_path: Path,
) -> None:
    """Fig3A (Oncogene) / Fig3B (TSG) — mean ΔE^fold / ΔE^dark ± SEM vs
    Evolutionary Energy percentile threshold, with an n-variants bar overlay."""
    apply_style()
    stats = _compute_distribution_stats(observed, thresholds)
    x = np.array(PCT_LEVELS)
    score_style = {
        "de_dark": {"color": COLOR_DARK, "ls": "-", "label": r"$\Delta E^{dark}$"},
        "de_fold": {"color": COLOR_FOLD, "ls": "--", "label": r"$\Delta E^{fold}$"},
    }

    fig, ax = plt.subplots(figsize=(4, 3.5))
    n_total = int((observed["gene_type_broad"] == gene_type).sum())
    ns = stats[gene_type]["de_dark"]["n"]

    ax_r = ax.twinx()
    ax_r.bar(x, ns, width=3.5, color="#e8e8e8", zorder=0, align="center")
    ax_r.set_ylim(0, max(ns) * 3.5 if max(ns) > 0 else 1)
    ax_r.tick_params(axis="y", labelsize=FONT_SIZE_LABEL - 1, colors="#aaaaaa", pad=1)
    ax_r.set_ylabel("n variants", fontsize=FONT_SIZE_LABEL, color="#aaaaaa", labelpad=3)

    for col, style in score_style.items():
        means = np.array(stats[gene_type][col]["mean"], dtype=float)
        sems = np.array(stats[gene_type][col]["sem"], dtype=float)
        ax.plot(x, means, color=style["color"], ls=style["ls"], marker="o",
                lw=1.4, ms=3.4, label=style["label"], zorder=3)
        ax.fill_between(x, means - sems, means + sems, color=style["color"], alpha=0.15, zorder=2)

    ax.set_xlim(max(x) + 2, min(x) - 2)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{p}%\n{v:.1f}" if p in LABEL_PCTS else "" for p, v in zip(x, threshold_values)],
        fontsize=FONT_SIZE_LABEL - 1,
    )
    ax.set_title(f"{gene_type}\n(n={n_total:,})", fontsize=FONT_SIZE_LABEL, color=title_color,
                 fontweight="bold", pad=14)
    ax.grid(ls="--", alpha=0.2, zorder=1)
    ax.set_zorder(ax_r.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_xlabel(r"Evolutionary Energy percentiles [kcal mol$^{-1}$]")
    ax.set_ylabel("Mean energy [kcal/mol]", fontsize=FONT_SIZE_LABEL)
    ax.legend(fontsize=FONT_SIZE_LEGEND, loc="upper right", framealpha=0.85)

    save_figure(fig, out_path)
    plt.close(fig)


def _gene_tick_label(gene: str) -> str:
    return GENE_LABEL_OVERRIDES.get(gene, (gene,))[0]


def _gene_tick_color(gene: str, is_tsg: bool) -> str:
    if gene in GENE_LABEL_OVERRIDES:
        return GENE_LABEL_OVERRIDES[gene][1]
    return COLOR_TSG if is_tsg else COLOR_ONC


def plot_top10_gene_bars(observed: pd.DataFrame, threshold: float, out_dir: Path) -> None:
    """Fig3G — per-gene stacked mean ΔE^fold / ΔE^dark for the top 10% Evolutionary Energy."""
    apply_style()
    sub = observed[observed["de_evo"] >= threshold].copy()
    gm = sub.groupby(["gene_name", "gene_type"])[["de_fold", "de_dark"]].mean()
    gm["n"] = sub.groupby(["gene_name", "gene_type"]).size()
    gm = gm.reset_index()
    gm = gm[gm["n"] >= MIN_TOP].sort_values("de_fold").reset_index(drop=True)
    if gm.empty:
        return

    n_genes = len(gm)
    x = np.arange(n_genes)
    fold_vals = gm["de_fold"].to_numpy()
    dark_vals = gm["de_dark"].to_numpy()
    pos_fold, neg_fold = np.maximum(fold_vals, 0.0), np.minimum(fold_vals, 0.0)
    pos_dark, neg_dark = np.maximum(dark_vals, 0.0), np.minimum(dark_vals, 0.0)
    is_tsg = gm["gene_type"].str.contains("Suppressor")

    fig_w = max(3.45, n_genes * 0.28 + 2.2)
    fig, ax = plt.subplots(figsize=(fig_w, 1.6))
    fig.subplots_adjust(left=0.10, right=0.72, top=0.84, bottom=0.38)

    ax.bar(x, pos_fold, color=COLOR_FOLD, zorder=2, label=r"$\Delta E^{fold}$")
    ax.bar(x, neg_fold, color=COLOR_FOLD, zorder=2)
    ax.bar(x, pos_dark, bottom=pos_fold, color=COLOR_DARK, zorder=2, label=r"$\Delta E^{dark}$")
    ax.bar(x, neg_dark, bottom=neg_fold, color=COLOR_DARK, zorder=2)
    ax.axhline(0, color="black", lw=0.5, zorder=3)

    ax.set_xticks(x)
    labels = ax.set_xticklabels(
        [_gene_tick_label(g) for g in gm["gene_name"]], rotation=90, ha="center", fontsize=FONT_SIZE_LABEL - 1
    )
    for label, gene, tsg in zip(labels, gm["gene_name"], is_tsg):
        label.set_color(_gene_tick_color(gene, tsg))

    ax.set_ylabel("Mean energy\n[kcal/mol]", fontsize=FONT_SIZE_LABEL)
    ax.set_xlim(-0.7, n_genes - 0.3)
    ax.grid(axis="y", ls="--", alpha=0.2, zorder=0)
    ax.tick_params(axis="x", length=0)
    ax.set_title("Observed cancer variants — top 10% Evolutionary Energy", fontsize=FONT_SIZE_LABEL, pad=4)

    legend_energy = ax.legend(
        fontsize=FONT_SIZE_LEGEND, loc="upper left", bbox_to_anchor=(1.02, 1.0),
        framealpha=0.85, edgecolor="#cccccc", borderpad=0.5, handlelength=1.2,
    )
    ax.add_artist(legend_energy)
    ax.legend(
        handles=[
            mpatches.Patch(color=COLOR_TSG, label="Tumor Suppressor"),
            mpatches.Patch(color=COLOR_ONC, label="Oncogene"),
        ],
        fontsize=FONT_SIZE_LEGEND, loc="upper left", bbox_to_anchor=(1.02, 0.42),
        framealpha=0.85, edgecolor="#cccccc", borderpad=0.5, handlelength=1.2,
    )

    save_figure(fig, out_dir / "gene_stacked_top10pct")
    plt.close(fig)
