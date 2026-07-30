"""Visualise pre-computed human proteome dark-energy results (heatmaps + 3D structures)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd

_AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")

CATALOG_SOURCES = ("human_subset", "human_gof_lof", "cancer")

LABEL_DE_FOLD = "Folding Energy Change (ΔΔG prediction)"
LABEL_DE_DARK = "Dark Energy Change"


def download_alphafold(uniprot_id: str, out_dir: str | Path = ".", fragment: int = 1) -> str:
    """Download AlphaFold PDB (tries model versions 6, 4, 3, 2); reuses a cached file."""
    import requests

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for version in (6, 4, 3, 2):
        cached = out_dir / f"AF-{uniprot_id}-F{fragment}-model_v{version}.pdb"
        if cached.is_file():
            print(f"Using cached: {cached}")
            return str(cached)
    for version in (6, 4, 3, 2):
        fname = f"AF-{uniprot_id}-F{fragment}-model_v{version}.pdb"
        url = f"https://alphafold.ebi.ac.uk/files/{fname}"
        r = requests.get(url, timeout=60)
        if r.status_code == 200:
            path = out_dir / fname
            path.write_text(r.text)
            print(f"Downloaded: {url}")
            return str(path)
    raise ValueError(
        f"AlphaFold structure not found for {uniprot_id} "
        f"(tried versions 6, 4, 3, 2 for fragment F{fragment})."
    )


def _predictions_path(data_dir: Path, source: str) -> Path | None:
    """Path to the variant table for a catalogue source, if present."""
    if source == "human_subset":
        p = data_dir / "human_subset" / "reference_dark_energy.csv.gz"
        if p.is_file():
            return p
        # Bundled GitHub-only demo (BCL2), not part of the Zenodo data download —
        # lets the notebook run without the full ~2M-row reference table.
        demo = data_dir.parent / "notebooks" / "demo_data" / "demo_BCL2.csv"
        return demo if demo.is_file() else None
    p = data_dir / source / "predictions.csv.gz"
    return p if p.is_file() else None


def _index_path(data_dir: Path, source: str) -> Path | None:
    if source == "human_subset":
        p = data_dir / "human_subset" / "gene_index.csv.gz"
    else:
        p = data_dir / source / "gene_index.csv.gz"
    return p if p.is_file() else None


def build_gene_catalog(
    data_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Path]]:
    """
    Union gene index across human_subset, human_gof_lof, and cancer.

    Returns (index, source_paths) where index has columns gene_name, uniprot, sources.
    """
    catalog: dict[tuple[str, str], set[str]] = {}
    source_paths: dict[str, Path] = {}

    for source in CATALOG_SOURCES:
        pred = _predictions_path(data_dir, source)
        if pred is None:
            continue
        source_paths[source] = pred

        idx_path = _index_path(data_dir, source)
        if idx_path is not None:
            idx = pd.read_csv(idx_path)
        else:
            idx = pd.read_csv(pred, usecols=["gene_name", "uniprot"])
        idx = idx.drop_duplicates(subset=["gene_name", "uniprot"])
        for row in idx.itertuples(index=False):
            key = (str(row.gene_name), str(row.uniprot))
            catalog.setdefault(key, set()).add(source)

    if not catalog:
        raise FileNotFoundError(
            f"No gene catalogue data found under {data_dir}.\n"
            "Download at least one of: human_subset, human_gof_lof, cancer "
            "(see data/README.md)."
        )

    rows = [
        {
            "gene_name": gene,
            "uniprot": uni,
            "sources": ";".join(sorted(srcs)),
        }
        for (gene, uni), srcs in sorted(catalog.items(), key=lambda x: x[0][0].upper())
    ]
    index = pd.DataFrame(rows).reset_index(drop=True)
    return index, source_paths


def load_gene_index(csv_path: Path | str | None = None, index_path: Path | str | None = None) -> pd.DataFrame:
    """Unique gene_name / uniprot pairs (from full table or lightweight index file)."""
    if index_path is not None:
        return pd.read_csv(index_path).drop_duplicates().sort_values("gene_name").reset_index(drop=True)
    return pd.read_csv(csv_path, usecols=["gene_name", "uniprot"]).drop_duplicates().sort_values("gene_name").reset_index(drop=True)


def resolve_gene(query: str, index: pd.DataFrame) -> tuple[str, str, str]:
    """
    Resolve a user gene query (any case) to (gene_name, uniprot, sources).

    Accepts HGNC symbol or UniProt accession. Raises ValueError with
    suggestions when no unique match is found.
    """
    q = query.strip()
    if not q:
        raise ValueError("Please enter a gene name or UniProt ID.")

    q_upper = q.upper()
    by_name = index[index["gene_name"].str.upper() == q_upper]
    if len(by_name) == 1:
        row = by_name.iloc[0]
        return str(row.gene_name), str(row.uniprot), str(row.sources)
    if len(by_name) > 1:
        opts = ", ".join(f"{r.gene_name} ({r.uniprot})" for _, r in by_name.iterrows())
        raise ValueError(f"Ambiguous gene '{query}'. Matches: {opts}")

    by_uni = index[index["uniprot"].str.upper() == q_upper]
    if len(by_uni) == 1:
        row = by_uni.iloc[0]
        return str(row.gene_name), str(row.uniprot), str(row.sources)

    mask = index["gene_name"].str.upper().str.contains(q_upper, regex=False)
    suggestions = index.loc[mask, "gene_name"].head(10).tolist()
    msg = f"Gene '{query}' not in catalogue ({len(index)} proteins)."
    if suggestions:
        msg += f"\nDid you mean: {', '.join(suggestions)}?"
    else:
        sample = ", ".join(index["gene_name"].head(8).tolist())
        msg += f"\nExamples: {sample}, …"
    raise ValueError(msg)


def load_gene_variants_from_catalog(
    source_paths: dict[str, Path],
    uniprot: str,
    sources: str,
) -> pd.DataFrame:
    """Load variant rows for one UniProt ID from the first matching catalogue source."""
    for source in sources.split(";"):
        path = source_paths.get(source)
        if path is None:
            continue
        try:
            return load_gene_variants(path, uniprot)
        except ValueError:
            continue
    raise ValueError(f"No variant data for UniProt {uniprot} (tried: {sources})")


def load_gene_variants(csv_path: Path | str, uniprot: str) -> pd.DataFrame:
    """Load all variant rows for one UniProt ID (chunked read for large files)."""
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(csv_path, chunksize=250_000):
        sub = chunk[chunk["uniprot"] == uniprot]
        if not sub.empty:
            parts.append(sub)
    if not parts:
        raise ValueError(f"No variant data for UniProt {uniprot}")
    df = pd.concat(parts, ignore_index=True)
    df = df[df["mut_aa"] != "="].copy()
    return df.sort_values(["position", "mut_aa"]).reset_index(drop=True)


def plot_heatmap(
    df: pd.DataFrame,
    score_col: str,
    title: str,
    gene_label: str,
    label: str | None = None,
    vmax: float = 4.0,
    cmap: str = "RdBu_r",
    figsize: tuple[float, float] = (16, 4),
) -> None:
    """Mutation × position heatmap, shared by all notebooks."""
    label = label if label is not None else score_col
    pivot = df.pivot_table(index="mut_aa", columns="position", values=score_col, aggfunc="mean")
    pivot = pivot.reindex(_AA_ORDER)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(
        pivot.values, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="none"
    )
    plt.colorbar(im, ax=ax, label=f"{label} (kcal/mol)")
    ax.set_yticks(range(len(_AA_ORDER)))
    ax.set_yticklabels(_AA_ORDER, fontsize=8)
    ax.set_xlabel("Position")
    ax.set_title(f"{title}  ({gene_label})", fontsize=12)
    n = pivot.shape[1]
    step = max(1, n // 20)
    ticks = list(range(0, n, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([pivot.columns[t] for t in ticks], fontsize=7, rotation=45)
    plt.tight_layout()
    plt.show()


def create_color_bar(vmax: float, label: str, cmap: str = "RdBu_r") -> None:
    """Horizontal colorbar (blue ← 0 → red), shown before the 3D structure view."""
    fig, ax = plt.subplots(figsize=(8, 0.5))
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax, orientation="horizontal")
    cb.set_label(f"{label} (kcal/mol)")
    plt.show()


def view_3dmol(positions, colors: list[str], pdb_file: str | Path, chain: str = "A"):
    """py3Dmol view with per-residue cartoon colouring, shared by all notebooks."""
    import py3Dmol

    view = py3Dmol.view(js="https://3dmol.org/build/3Dmol.js")
    view.addModel(Path(pdb_file).read_text(), "pdb")
    view.setBackgroundColor("white")
    view.setStyle({"cartoon": {"color": "white"}})
    for c in "BCDEFGHIJKLMNOPQRSTUVWXYZ":
        if c != chain:
            view.setStyle({"chain": c}, {"opacity": 0})
    for pos, color in zip(positions, colors):
        view.addStyle({"chain": chain, "resi": [str(int(pos))]}, {"cartoon": {"color": color}})
    view.zoomTo(viewer=(0, 0))
    return view


def show_structure(
    df: pd.DataFrame,
    score_col: str,
    pdb_file: str | Path,
    gene_label: str,
    chain: str = "A",
    label: str | None = None,
) -> None:
    """py3Dmol structure view coloured by per-residue mean score (RdBu_r, centred at 0).

    Shows a horizontal colorbar, then renders the structure inline in the notebook
    output (VSCode, JupyterLab, Colab) — no external browser window.
    """
    label = label if label is not None else score_col
    site = df.groupby("position")[score_col].mean()
    vmax = float(site.abs().quantile(0.95)) or 1.0
    positions = site.index.astype(int).to_numpy()
    cmap = plt.get_cmap("RdBu_r")
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    colors = [mcolors.rgb2hex(cmap(norm(float(v)))) for v in site.values]

    create_color_bar(vmax, label)
    view = view_3dmol(positions, colors, pdb_file, chain=chain)
    view.show()


def summarise_gene(
    df: pd.DataFrame,
    gene_name: str,
    uniprot: str,
    *,
    sources: str | None = None,
) -> None:
    """Print quick stats for the loaded protein."""
    n_pos = df["position"].nunique()
    print(f"Gene: {gene_name}  |  UniProt: {uniprot}")
    if sources:
        print(f"Sources: {sources}")
    print(f"Variants: {len(df):,}  |  Positions: {n_pos}")
    labels = {"de_fold": "ΔE_fold", "de_dark": "ΔE_dark"}
    for col, label in labels.items():
        if col in df.columns:
            print(f"  {label}: mean={df[col].mean():.3f}  std={df[col].std():.3f} kcal/mol")
