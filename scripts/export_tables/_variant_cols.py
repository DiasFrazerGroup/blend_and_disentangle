"""Shared variant/site column helpers for publication table exports."""

from __future__ import annotations

import re
from typing import Iterable

import pandas as pd

VARIANT_PART_COLS = ("position", "wt_aa", "mut_aa")
_VARIANT_RE = re.compile(r"^([A-Za-z\*])(\d+)([A-Za-z\*])$")


def parse_variant(variant: str) -> tuple[int | None, str | None, str | None]:
    """Parse H77Y-style variant IDs into (position, wt_aa, mut_aa)."""
    m = _VARIANT_RE.match(str(variant).strip())
    if not m:
        return None, None, None
    return int(m.group(2)), m.group(1).upper(), m.group(3).upper()


def ensure_variant_columns(df: pd.DataFrame, variant_col: str = "variant") -> pd.DataFrame:
    """Fill missing position / wt_aa / mut_aa from the variant string when possible."""
    out = df.copy()
    for col in VARIANT_PART_COLS:
        if col not in out.columns:
            out[col] = pd.NA

    if variant_col not in out.columns:
        return out

    missing = out["position"].isna() | out["wt_aa"].isna() | out["mut_aa"].isna()
    if not missing.any():
        return out

    parsed = out.loc[missing, variant_col].map(parse_variant)
    for idx in parsed.index:
        pos, wt, mut = parsed.at[idx]
        if pos is None:
            continue
        if pd.isna(out.at[idx, "position"]):
            out.at[idx, "position"] = pos
        if pd.isna(out.at[idx, "wt_aa"]) or str(out.at[idx, "wt_aa"]).strip() == "":
            out.at[idx, "wt_aa"] = wt
        if pd.isna(out.at[idx, "mut_aa"]) or str(out.at[idx, "mut_aa"]).strip() == "":
            out.at[idx, "mut_aa"] = mut

    out["position"] = pd.to_numeric(out["position"], errors="coerce").astype("Int64")
    return out


def order_columns(df: pd.DataFrame, leading: Iterable[str]) -> pd.DataFrame:
    """Return df with leading columns first (skipping names not present)."""
    lead = [c for c in leading if c in df.columns]
    rest = [c for c in df.columns if c not in lead]
    return df[lead + rest]


def add_wt_aa_to_site_table(
    sites: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    protein_col: str = "protein_id",
) -> pd.DataFrame:
    """Attach wild-type amino acid to a site-level table from variant predictions."""
    if "wt_aa" in sites.columns and sites["wt_aa"].notna().all():
        return order_columns(
            sites,
            [protein_col, "position", "wt_aa"],
        )

    lookup = (
        predictions.dropna(subset=["wt_aa"])
        .drop_duplicates(subset=[protein_col, "position"])
        [[protein_col, "position", "wt_aa"]]
    )
    lookup["position"] = pd.to_numeric(lookup["position"], errors="coerce").astype(int)
    sites = sites.copy()
    sites["position"] = pd.to_numeric(sites["position"], errors="coerce").astype(int)
    sites = sites.merge(lookup, on=[protein_col, "position"], how="left", suffixes=("", "_pred"))
    if "wt_aa_pred" in sites.columns:
        sites["wt_aa"] = sites["wt_aa"].fillna(sites["wt_aa_pred"])
        sites = sites.drop(columns=["wt_aa_pred"])
    return order_columns(sites, [protein_col, "position", "wt_aa"])
