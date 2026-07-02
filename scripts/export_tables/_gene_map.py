"""Build UniProt → HGNC gene symbol maps from project files (+ optional UniProt REST)."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

from _paths import CANCER_DIR, HUMAN_GOF_LOF_DIR

UNIPROT_FIELDS = "accession,gene_primary"


def load_project_gene_map() -> dict[str, str]:
    """Merge gene symbols from cancer and human GoF/LoF datasets in the parent project."""
    mapping: dict[str, str] = {}

    cancer_map = CANCER_DIR / "data" / "gene_to_uniprot.csv"
    if cancer_map.is_file():
        df = pd.read_csv(cancer_map)
        for row in df.itertuples(index=False):
            mapping[str(row.uniprot_id)] = str(row.gene_name)

    cancer_proteins = CANCER_DIR / "data" / "proteins.tsv"
    if cancer_proteins.is_file():
        df = pd.read_csv(cancer_proteins, sep="\t")
        for row in df.itertuples(index=False):
            mapping[str(row.uniprot_id)] = str(row.protein_name)

    gof_lof_src = HUMAN_GOF_LOF_DIR / "out" / "variants_with_de_scores.csv"
    if gof_lof_src.is_file():
        df = pd.read_csv(gof_lof_src, usecols=["Gene", "protein_id"]).drop_duplicates()
        for row in df.itertuples(index=False):
            mapping[str(row.protein_id)] = str(row.Gene)

    return mapping


def fetch_uniprot_gene_names(uniprot_ids: list[str], batch_size: int = 100) -> dict[str, str]:
    """Fetch primary gene names from UniProt REST for IDs not in the project map."""
    out: dict[str, str] = {}
    ids = sorted({u for u in uniprot_ids if u})
    for i in range(0, len(ids), batch_size):
        batch = ids[i : i + batch_size]
        url = "https://rest.uniprot.org/uniprotkb/accessions"
        resp = requests.get(
            url,
            params={"accessions": ",".join(batch), "fields": UNIPROT_FIELDS, "format": "tsv"},
            timeout=60,
        )
        resp.raise_for_status()
        lines = resp.text.strip().splitlines()
        if len(lines) < 2:
            continue
        header = lines[0].split("\t")
        acc_idx = header.index("Entry")
        gene_idx = next(
            i for i, h in enumerate(header) if h.startswith("Gene Names")
        )
        for line in lines[1:]:
            cols = line.split("\t")
            acc = cols[acc_idx]
            gene_field = cols[gene_idx] if gene_idx < len(cols) else ""
            gene = gene_field.split()[0] if gene_field else acc
            out[acc] = gene
        time.sleep(0.2)
    return out


def resolve_gene_names(uniprot_ids: list[str], use_uniprot_api: bool = True) -> dict[str, str]:
    """Return uniprot → gene_name for all IDs (project map first, then UniProt API)."""
    mapping = load_project_gene_map()
    missing = [u for u in sorted(set(uniprot_ids)) if u not in mapping]
    if use_uniprot_api and missing:
        mapping.update(fetch_uniprot_gene_names(missing))
    for u in uniprot_ids:
        mapping.setdefault(u, u)
    return mapping


def add_gene_name_column(
    df: pd.DataFrame,
    uniprot_col: str = "uniprot",
    use_uniprot_api: bool = True,
) -> pd.DataFrame:
    """Insert gene_name as the first column."""
    ids = df[uniprot_col].astype(str).tolist()
    gene_map = resolve_gene_names(ids, use_uniprot_api=use_uniprot_api)
    out = df.copy()
    out.insert(0, "gene_name", out[uniprot_col].astype(str).map(gene_map))
    return out
