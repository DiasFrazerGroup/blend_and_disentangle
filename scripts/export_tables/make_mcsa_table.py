#!/usr/bin/env python3
"""Export M-CSA enzyme site table for Fig2C–E."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from _paths import CSA_DIR, DATA_ROOT  # noqa: E402
from _variant_cols import order_columns  # noqa: E402

OUT_DIR = DATA_ROOT / "mcsa"
SITE_SCORES = CSA_DIR / "out" / "site_analysis" / "site_scores_annotated.csv"
AUPRC_MONO = CSA_DIR / "out" / "site_analysis" / "functional_sites_auprc_monomer.csv"
AUPRC_ALL = CSA_DIR / "out" / "site_analysis" / "functional_sites_auprc_all.csv"

PRIMARY_COLS = [
    "protein_id",
    "position",
    "wt_aa",
    "functional_literature",
    "de_fold",
    "de_dark",
]


def main() -> None:
    if not SITE_SCORES.is_file():
        raise FileNotFoundError(f"Missing CSA site scores: {SITE_SCORES}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    import pandas as pd

    df = pd.read_csv(SITE_SCORES)
    primary = df[[c for c in PRIMARY_COLS if c in df.columns]].copy()
    primary["is_active_site"] = primary["functional_literature"].notna() & (
        primary["functional_literature"].astype(str).str.len() > 0
    )
    primary = order_columns(primary, [*PRIMARY_COLS, "is_active_site"])
    out_primary = OUT_DIR / "site_scores.csv"
    primary.to_csv(out_primary, index=False)
    print(f"  {len(primary):,} sites → {out_primary}")

    out_full = OUT_DIR / "site_scores_all_models.csv"
    df.to_csv(out_full, index=False)
    print(f"  {len(df):,} sites (all models) → {out_full}")

    for src, name in ((AUPRC_MONO, "functional_sites_auprc_monomer.csv"),
                      (AUPRC_ALL, "functional_sites_auprc_all.csv")):
        if src.is_file():
            dst = OUT_DIR / name
            shutil.copy2(src, dst)
            print(f"  AUPRC → {dst}")


if __name__ == "__main__":
    main()
