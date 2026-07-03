#!/usr/bin/env python3
"""Export human proteome reference table (percentile thresholds for Fig3/4)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from _gene_map import add_gene_name_column  # noqa: E402
from _paths import DATA_ROOT, HUMAN_SUBSET_DIR  # noqa: E402
from _variant_cols import ensure_variant_columns, order_columns  # noqa: E402

OUT_DIR = DATA_ROOT / "human_subset"
SRC_CSV = HUMAN_SUBSET_DIR / "out" / "combine" / "all_dark_energy.csv"
MODEL_STD_SUMMARY = HUMAN_SUBSET_DIR / "out" / "model_scale" / "model_std_summary.csv"

REFERENCE_COLS = [
    "gene_name",
    "uniprot",
    "position",
    "wt_aa",
    "mut_aa",
    "variant",
    "blend_ddG",
    "de_fold",
    "de_dark",
]


def export_reference() -> None:
    df = pd.read_csv(SRC_CSV)
    df["variant"] = (
        df["wt_aa"].astype(str)
        + df["position"].astype(int).astype(str)
        + df["mut_aa"].astype(str)
    )
    out = df.rename(columns={"protein_id": "uniprot"})
    out = add_gene_name_column(out, uniprot_col="uniprot", use_uniprot_api=True)
    keep = [c for c in REFERENCE_COLS if c in out.columns]
    out = out[keep].sort_values(["gene_name", "position", "mut_aa"]).reset_index(drop=True)
    out = ensure_variant_columns(out)
    out = order_columns(out, REFERENCE_COLS)
    path = OUT_DIR / "reference_dark_energy.csv"
    out.to_csv(path, index=False)

    index_path = OUT_DIR / "gene_index.csv"
    out[["gene_name", "uniprot"]].drop_duplicates().sort_values("gene_name").to_csv(
        index_path, index=False
    )
    print(f"  gene index → {index_path}")
    print(f"  {len(out):,} variants → {path}")


def export_model_sigma() -> None:
    if MODEL_STD_SUMMARY.is_file():
        df = pd.read_csv(MODEL_STD_SUMMARY)
        path = OUT_DIR / "model_sigma.csv"
        df.to_csv(path, index=False)
        print(f"  model σ summary → {path}")
        return

    from blend_and_disentangle.params import (
        SCALE_AWSEM,
        SCALE_ESMIF_RAW,
        SCALE_PROTEINMPNN_RAW,
        SCALE_POTTSMPNN,
    )

    rows = [
        {"model": "AWSEM", "scale": SCALE_AWSEM, "avg_std": 1 / SCALE_AWSEM},
        {"model": "PottsMPNN", "scale": SCALE_POTTSMPNN, "avg_std": 1 / SCALE_POTTSMPNN},
        {"model": "ProteinMPNN", "scale": SCALE_PROTEINMPNN_RAW, "avg_std": 1 / abs(SCALE_PROTEINMPNN_RAW)},
        {"model": "ESMif", "scale": SCALE_ESMIF_RAW, "avg_std": 1 / abs(SCALE_ESMIF_RAW)},
    ]
    path = OUT_DIR / "model_sigma.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  model σ (from params.py) → {path}")


def main() -> None:
    if not SRC_CSV.is_file():
        raise FileNotFoundError(f"Missing human subset table: {SRC_CSV}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Exporting human subset reference …")
    export_reference()
    export_model_sigma()


if __name__ == "__main__":
    main()
