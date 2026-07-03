#!/usr/bin/env python3
"""Export cancer gene tables for Fig3."""

from __future__ import annotations

import gzip
import os
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from _paths import CANCER_DIR, DATA_ROOT  # noqa: E402
from _variant_cols import ensure_variant_columns, order_columns  # noqa: E402

OUT_DIR = DATA_ROOT / "cancer"
EZE_DATA = CANCER_DIR / "data"
GENE_MAP = EZE_DATA / "gene_to_uniprot.csv"
DE_DIR = EZE_DATA / "dark_energy"
OBSERVED_LEGACY = EZE_DATA / "variant_observed_mutations.csv"

BOOSTDM_DIR = Path("/users/diasfrazer/xsoler/projects/cancer/data/boostdm/tables")
OBS_MUT_DIR = Path("/users/diasfrazer/xsoler/projects/cancer/data/OncodriEVE_data/tumortypedf4regression")

PREDICTION_COLS = [
    "gene_name",
    "uniprot",
    "position",
    "wt_aa",
    "mut_aa",
    "variant",
    "de_fold",
    "de_dark",
]

OBSERVED_COLS = [
    "gene_name",
    "gene_type",
    "position",
    "wt_aa",
    "mut_aa",
    "variant",
    "de_fold",
    "de_dark",
]


def export_predictions() -> None:
    genes = pd.read_csv(GENE_MAP)
    parts = []
    for row in genes.itertuples(index=False):
        path = DE_DIR / row.uniprot_id / f"{row.uniprot_id}_dark_energy.csv"
        if not path.is_file():
            continue
        df = pd.read_csv(
            path,
            usecols=["position", "wt_aa", "mut_aa", "de_fold", "de_dark"],
        )
        df = df[df["mut_aa"] != "="].copy()
        df["gene_name"] = row.gene_name
        df["uniprot"] = row.uniprot_id
        df["variant"] = (
            df["wt_aa"].astype(str)
            + df["position"].astype(int).astype(str)
            + df["mut_aa"].astype(str)
        )
        parts.append(df)

    out = pd.concat(parts, ignore_index=True)
    out = ensure_variant_columns(out)
    out = out[PREDICTION_COLS]
    out = out.sort_values(["gene_name", "position", "mut_aa"]).reset_index(drop=True)
    path = OUT_DIR / "predictions.csv"
    out.to_csv(path, index=False)
    print(f"  {len(out):,} variants → {path}")

    index_path = OUT_DIR / "gene_index.csv"
    out[["gene_name", "uniprot"]].drop_duplicates().sort_values("gene_name").to_csv(
        index_path, index=False
    )
    print(f"  gene index → {index_path}")


def _load_gene_classifiers() -> tuple[set[str], set[str], set[str]]:
    tsgenes: set[str] = set()
    with open(EZE_DATA / "TSGene.txt") as fh:
        for line in fh.readlines()[1:]:
            cols = line.strip().split()
            if len(cols) >= 2:
                tsgenes.add(cols[1])

    kinhub = pd.read_csv(EZE_DATA / "kinhub.csv", sep=";")
    kinhub.columns = kinhub.columns.str.replace("\xa0", " ").str.strip()
    kinases = set(kinhub["HGNC Name"].dropna().str.strip())

    gtpases = set(pd.read_csv(EZE_DATA / "gtpases.tsv", sep="\t")["Approved symbol"].dropna().str.strip())
    return tsgenes, kinases, gtpases


def _classify(gene: str, tsgenes: set, kinases: set, gtpases: set) -> str:
    if gene in tsgenes:
        return "Tumor Suppressor Gene"
    if gene in kinases:
        return "Kinase Oncogene"
    if gene in gtpases:
        return "GTPase Oncogene"
    return "Oncogene"


def export_observed(min_obs: int = 5) -> None:
    """Rebuild observed-variant table with gene_name as first column."""
    if not BOOSTDM_DIR.is_dir() or not OBS_MUT_DIR.is_dir():
        if OBSERVED_LEGACY.is_file():
            df = pd.read_csv(OBSERVED_LEGACY)
            df.insert(0, "gene_name", pd.NA)
            if "variant" not in df.columns and "aachange" in df.columns:
                df = df.rename(columns={"aachange": "variant"})
            df = ensure_variant_columns(df)
            keep = [c for c in OBSERVED_COLS if c in df.columns]
            df = order_columns(df, keep)
            path = OUT_DIR / "observed_variants.csv"
            df.to_csv(path, index=False)
            print(f"  {len(df):,} observed variants (no gene_name; external paths missing) → {path}")
        else:
            print("  Skipping observed variants — boostDM/OncodriEVE paths not found")
        return

    tsgenes, kinases, gtpases = _load_gene_classifiers()
    gene2uni = dict(zip(pd.read_csv(GENE_MAP)["gene_name"], pd.read_csv(GENE_MAP)["uniprot_id"]))

    obs_tumor_dirs = set(os.listdir(OBS_MUT_DIR))
    gene_tumor_pairs: list[tuple[str, str, str]] = []
    for fname in os.listdir(BOOSTDM_DIR):
        if not fname.endswith(".prediction.tsv.gz"):
            continue
        parts = fname.replace(".prediction.tsv.gz", "").split(".", 1)
        if len(parts) == 2 and parts[1] in obs_tumor_dirs:
            gene_tumor_pairs.append((parts[0], parts[1], fname))

    obs_cache: dict[str, set] = {}

    def get_obs(tumor: str) -> set:
        if tumor not in obs_cache:
            p = OBS_MUT_DIR / tumor / f"df163_mut_mapped_{tumor}.csv"
            df = pd.read_csv(p, usecols=["gene", "mutant"])
            obs_cache[tumor] = set(zip(df["gene"], df["mutant"]))
        return obs_cache[tumor]

    rows: list[dict] = []
    gene_to_pairs: dict[str, list] = defaultdict(list)
    for gene, tumor, fname in gene_tumor_pairs:
        gene_to_pairs[gene].append((tumor, fname))

    for gene in sorted(gene_to_pairs):
        uniprot = gene2uni.get(gene)
        if uniprot is None:
            continue
        de_path = DE_DIR / uniprot / f"{uniprot}_dark_energy.csv"
        if not de_path.is_file():
            continue
        df_de = pd.read_csv(de_path)
        df_de["pos"] = df_de["position"].astype(str)
        df_de["ref_aa"] = df_de["wt_aa"]
        df_de["alt_aa"] = df_de["mut_aa"]
        gene_type = _classify(gene, tsgenes, kinases, gtpases)

        for tumor, fname in gene_to_pairs[gene]:
            with gzip.open(BOOSTDM_DIR / fname) as fh:
                df_bdm = pd.read_csv(fh, sep="\t", usecols=["aachange"])
            df_bdm = df_bdm.drop_duplicates("aachange").copy()
            df_bdm["pos"] = df_bdm["aachange"].str[1:-1].astype(str)
            df_bdm["ref_aa"] = df_bdm["aachange"].str[0]
            df_bdm["alt_aa"] = df_bdm["aachange"].str[-1]
            df_bdm["variant"] = df_bdm["aachange"]
            obs_set = get_obs(tumor)
            df_bdm["obs"] = df_bdm["aachange"].apply(lambda aa: int((gene, aa) in obs_set))
            if df_bdm["obs"].sum() < min_obs:
                continue
            merged = df_bdm.merge(df_de, on=["pos", "ref_aa", "alt_aa"], how="inner")
            for _, vrow in merged[merged["obs"] == 1].iterrows():
                rows.append({
                    "gene_name": gene,
                    "gene_type": gene_type,
                    "position": int(vrow["position"]),
                    "wt_aa": str(vrow["ref_aa"]),
                    "mut_aa": str(vrow["alt_aa"]),
                    "variant": vrow["variant"],
                    "de_fold": float(vrow["de_fold"]),
                    "de_dark": float(vrow["de_dark"]),
                })

    if not rows:
        print("  No observed variants collected")
        return

    out = pd.DataFrame(rows).drop_duplicates(subset=["gene_name", "variant"])
    out = ensure_variant_columns(out)
    out = out[OBSERVED_COLS].sort_values(["gene_name", "position", "mut_aa"]).reset_index(drop=True)
    path = OUT_DIR / "observed_variants.csv"
    out.to_csv(path, index=False)
    print(f"  {len(out):,} observed variants → {path}")


def main() -> None:
    if not GENE_MAP.is_file():
        raise FileNotFoundError(f"Missing cancer gene map: {GENE_MAP}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Exporting cancer tables …")
    export_predictions()
    export_observed()


if __name__ == "__main__":
    main()
