#!/usr/bin/env python3
"""Export human GoF/LoF tables for Fig4."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from _paths import DATA_ROOT, HUMAN_GOF_LOF_DIR  # noqa: E402
from _variant_cols import ensure_variant_columns, order_columns  # noqa: E402

OUT_DIR = DATA_ROOT / "human_gof_lof"
FIGURE_SOURCE = HUMAN_GOF_LOF_DIR / "out" / "variants_with_de_scores.csv"
ANNOTATED = HUMAN_GOF_LOF_DIR / "out" / "new_model" / "variants_with_de_scores_new_model.csv"
DE_DIR = HUMAN_GOF_LOF_DIR / "dark_energy"

PREDICTION_COLS = [
    "gene_name",
    "uniprot",
    "position",
    "wt_aa",
    "mut_aa",
    "variant",
    "de_fold",
    "de_dark",
    "variant_mechanism_label",
]

ANNOTATED_LEADING = [
    "gene_name",
    "uniprot",
    "position",
    "wt_aa",
    "mut_aa",
    "variant",
    "de_fold",
    "de_dark",
    "variant_mechanism_label",
    "Class",
    "Gene_mechanism_label",
]


def unique_labels(values: pd.Series):
    labels = sorted({str(v) for v in values.dropna() if str(v)})
    if not labels:
        return pd.NA
    return ";".join(labels)


def export_predictions() -> None:
    proteins = pd.read_csv(FIGURE_SOURCE, usecols=["Gene", "protein_id"])
    proteins = proteins.rename(columns={"Gene": "gene_name", "protein_id": "uniprot"})
    proteins = proteins.drop_duplicates()

    annotations = pd.read_csv(
        FIGURE_SOURCE,
        usecols=["Gene", "protein_id", "Uniprot_variant", "Variant_mechanism_label"],
    ).rename(
        columns={
            "Gene": "gene_name",
            "protein_id": "uniprot",
            "Uniprot_variant": "variant",
            "Variant_mechanism_label": "variant_mechanism_label",
        }
    )
    annotations = (
        annotations.groupby(["gene_name", "uniprot", "variant"], as_index=False)
        .agg({"variant_mechanism_label": unique_labels})
    )

    parts = []
    for row in proteins.itertuples(index=False):
        path = DE_DIR / row.uniprot / f"{row.uniprot}_dark_energy.csv"
        if not path.is_file():
            continue
        df = pd.read_csv(path, usecols=["position", "wt_aa", "mut_aa", "de_fold", "de_dark"])
        df = df[df["mut_aa"] != "="].copy()
        df["gene_name"] = row.gene_name
        df["uniprot"] = row.uniprot
        df["variant"] = (
            df["wt_aa"].astype(str)
            + df["position"].astype(int).astype(str)
            + df["mut_aa"].astype(str)
        )
        parts.append(df)

    out = pd.concat(parts, ignore_index=True)
    out = out.merge(annotations, on=["gene_name", "uniprot", "variant"], how="left")
    out = ensure_variant_columns(out)
    out = out[PREDICTION_COLS]
    out = out.sort_values(["gene_name", "position", "mut_aa"]).reset_index(drop=True)
    path = OUT_DIR / "predictions.csv"
    out.to_csv(path, index=False)
    n_ann = out["variant_mechanism_label"].notna().sum()
    print(f"  {len(out):,} variants ({n_ann:,} annotated) → {path}")

    index_path = OUT_DIR / "gene_index.csv"
    out[["gene_name", "uniprot"]].drop_duplicates().sort_values("gene_name").to_csv(
        index_path, index=False
    )
    print(f"  gene index → {index_path}")


def export_annotated() -> None:
    if not ANNOTATED.is_file():
        print(f"  Skipping annotated variants (not found): {ANNOTATED}")
        return
    df = pd.read_csv(ANNOTATED)
    df = df.rename(columns={"Gene": "gene_name", "protein_id": "uniprot", "Uniprot_variant": "variant"})
    if "variant_mechanism_label" not in df.columns and "Variant_mechanism_label" in df.columns:
        df = df.rename(columns={"Variant_mechanism_label": "variant_mechanism_label"})
    if "Gene_mechanism_label" not in df.columns:
        df["Gene_mechanism_label"] = pd.NA
    df = ensure_variant_columns(df)
    leading = [c for c in ANNOTATED_LEADING if c in df.columns]
    rest = [c for c in df.columns if c not in leading]
    df = order_columns(df, leading + rest)
    path = OUT_DIR / "annotated_variants.csv"
    df.to_csv(path, index=False)
    print(f"  {len(df):,} annotated variants → {path}")


def main() -> None:
    if not FIGURE_SOURCE.is_file():
        raise FileNotFoundError(f"Missing human GoF/LoF variant list: {FIGURE_SOURCE}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Exporting human GoF/LoF tables …")
    export_predictions()
    export_annotated()


if __name__ == "__main__":
    main()
