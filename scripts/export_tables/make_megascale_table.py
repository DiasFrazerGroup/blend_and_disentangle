#!/usr/bin/env python3
"""
Export megascale benchmark table for publication notebooks.

Writes blend_and_disentangle/data/megascale/:
  predictions.csv       — all variants with model scores; exp_ddG where measured
  blend_calibration.csv — per-protein optimal blend lambda (natural proteins)
  site_table.csv          — site-level table for RMSE panels (natural proteins)

Usage (from project root):
    python blend_and_disentangle/scripts/export_tables/make_megascale_table.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from _paths import DATA_ROOT, MEGASCALE_DIR, PROJECT_ROOT  # noqa: E402
from _variant_cols import add_wt_aa_to_site_table, ensure_variant_columns, order_columns  # noqa: E402

OUT_DIR = DATA_ROOT / "megascale"
MEG_SCRIPT = MEGASCALE_DIR / "workflows" / "final_plots" / "figure1.py"
DE_FOLD_SCALE = 0.9777

MODEL_COLS = ["AWSEM", "PottsMPNN", "ProteinMPNN", "ESMif"]
PREDICTION_COLS = [
    "protein_id",
    "position",
    "wt_aa",
    "mut_aa",
    "variant",
    "background",
    "exp_ddG",
    *MODEL_COLS,
    "de_fold",
    "de_dark",
]


def _load_meg_module():
    spec = importlib.util.spec_from_file_location("meg_figure1", MEG_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_dark_energy_columns(pid: str, meg) -> pd.DataFrame:
    path = meg.EXP_DE_DIR / pid / f"{pid}_dark_energy.csv"
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "position" not in df.columns:
        return pd.DataFrame()
    pos = pd.to_numeric(df["position"], errors="coerce")
    min_pos = pos.dropna().min()
    if pd.isna(min_pos):
        return pd.DataFrame()
    df = df.copy()
    df["position"] = (pos - min_pos + 1).astype(int)
    df["variant"] = (
        df["wt_aa"].astype(str)
        + df["position"].astype(int).astype(str)
        + df["mut_aa"].astype(str)
    )
    keep = ["variant", "position", "wt_aa", "mut_aa"]
    for col in ("de_fold", "de_dark", "exp_ddG"):
        if col in df.columns:
            keep.append(col)
    return df[keep].drop_duplicates(subset=["variant"])


def build_predictions_table(meg) -> pd.DataFrame:
    exp_df = meg.load_experimental()
    protein_ids = sorted(exp_df["protein_id"].unique())
    scores_df = meg.load_merged_scores(protein_ids)

    exp_lookup = exp_df.rename(columns={"mutation_id": "variant", "exp_value": "exp_ddG"})
    exp_lookup = exp_lookup[
        ["protein_id", "variant", "position", "wt_aa", "mut_aa", "background", "exp_ddG"]
    ]

    scores_df = scores_df.rename(columns={"mutation_id": "variant"})
    model_cols = [c for c in scores_df.columns if c not in ("protein_id", "variant")]
    scores_df[model_cols] = scores_df[model_cols] * DE_FOLD_SCALE

    merged = scores_df.merge(
        exp_lookup,
        on=["protein_id", "variant"],
        how="left",
        suffixes=("", "_exp"),
    )
    for col in ("position", "wt_aa", "mut_aa", "background"):
        exp_col = f"{col}_exp"
        if exp_col in merged.columns:
            merged[col] = merged[col].fillna(merged[exp_col])
            merged = merged.drop(columns=[exp_col])

    de_parts = []
    for pid in protein_ids:
        de = _load_dark_energy_columns(pid, meg)
        if de.empty:
            continue
        de["protein_id"] = pid
        de_parts.append(de)
    if de_parts:
        de_all = pd.concat(de_parts, ignore_index=True)
        merged = merged.merge(
            de_all[["protein_id", "variant", "de_fold", "de_dark", "exp_ddG"]],
            on=["protein_id", "variant"],
            how="left",
            suffixes=("", "_de"),
        )
        if "exp_ddG_de" in merged.columns:
            merged["exp_ddG"] = merged["exp_ddG"].fillna(merged["exp_ddG_de"])
            merged = merged.drop(columns=["exp_ddG_de"])

    out_cols = [c for c in PREDICTION_COLS if c in merged.columns]
    out = merged[out_cols].sort_values(["protein_id", "position", "mut_aa"]).reset_index(drop=True)
    out = ensure_variant_columns(out)
    return order_columns(out, PREDICTION_COLS)


def build_site_table(meg, predictions: pd.DataFrame) -> pd.DataFrame:
    merged = predictions.rename(columns={"exp_ddG": "exp_value", "variant": "mutation_id"})
    # build_site_table re-merges de_dark from per-protein files; drop to avoid _x/_y suffix clash
    merged = merged.drop(columns=[c for c in ("de_fold", "de_dark") if c in merged.columns])
    natural_pids = sorted(
        predictions.loc[
            predictions["background"].isin(meg.NATURAL_BACKGROUNDS), "protein_id"
        ].unique()
    )
    aa_freq = meg.load_aa_freq()
    sites = meg.build_site_table(merged, natural_pids, MODEL_COLS, aa_freq)
    return add_wt_aa_to_site_table(sites, predictions)


def main() -> None:
    if not MEG_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Megascale plotting module not found: {MEG_SCRIPT}\n"
            f"Run from parent project tree ({PROJECT_ROOT})."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meg = _load_meg_module()

    print("Building megascale predictions table …")
    predictions = build_predictions_table(meg)
    pred_path = OUT_DIR / "predictions.csv"
    predictions.to_csv(pred_path, index=False)
    n_exp = predictions["exp_ddG"].notna().sum()
    print(f"  {len(predictions):,} variants, {n_exp:,} with exp_ddG → {pred_path}")

    cal_path = OUT_DIR / "blend_calibration.csv"
    lam_src = meg.LAMBDA_NATURAL_CSV
    lam_df = pd.read_csv(lam_src)
    lam_df = lam_df[(lam_df["model_1"] == "AWSEM") & (lam_df["metric"] == "pearson")]
    lam_df.to_csv(cal_path, index=False)
    print(f"  blend calibration → {cal_path}")

    print("Building site table for RMSE panels …")
    sites = build_site_table(meg, predictions)
    site_path = OUT_DIR / "site_table.csv"
    sites.to_csv(site_path, index=False)
    print(f"  {len(sites):,} sites → {site_path}")


if __name__ == "__main__":
    main()
