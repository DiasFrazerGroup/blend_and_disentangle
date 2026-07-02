"""Visualise pre-computed human proteome dark-energy results (heatmaps + Mol*)."""

from __future__ import annotations

import base64
import json
import os
import tempfile
import webbrowser
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd

_AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")

CATALOG_SOURCES = ("human_subset", "human_gof_lof", "cancer")

LABEL_DE_FOLD = "Folding Energy Change (ΔΔG prediction)"
LABEL_DE_DARK = "Dark Energy Change"


def download_alphafold(uniprot_id: str, out_dir: str | Path = ".", fragment: int = 1) -> str:
    """Download AlphaFold PDB (tries model versions 6, 4, 3, 2)."""
    import requests

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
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
        for name in ("reference_dark_energy.csv", "demo_BCL2.csv"):
            p = data_dir / "human_subset" / name
            if p.is_file():
                return p
        return None
    p = data_dir / source / "predictions.csv"
    return p if p.is_file() else None


def _index_path(data_dir: Path, source: str) -> Path | None:
    if source == "human_subset":
        p = data_dir / "human_subset" / "gene_index.csv"
    else:
        p = data_dir / source / "gene_index.csv"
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
            "Export at least one of: human_subset, human_gof_lof, cancer "
            "(scripts/export_tables/)."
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
    vmax: float = 4.0,
    cmap: str = "RdBu_r",
    figsize: tuple[float, float] = (16, 4),
) -> None:
    """Mutation × position heatmap (same style as BlendAndDisentangle.ipynb)."""
    pivot = df.pivot_table(index="mut_aa", columns="position", values=score_col, aggfunc="mean")
    pivot = pivot.reindex(_AA_ORDER)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(
        pivot.values, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="none"
    )
    plt.colorbar(im, ax=ax, label=f"{score_col} (kcal/mol)")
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


def molstar_html(
    pdb_str: str,
    residue_colors: dict[str, str],
    chain: str = "A",
    width: int = 700,
    height: int = 500,
) -> str:
    """Self-contained Mol* viewer HTML (from BlendAndDisentangle.ipynb)."""
    colors_js = json.dumps(residue_colors)
    pdb_b64 = base64.b64encode(pdb_str.encode("utf-8")).decode("ascii")
    return f"""<!DOCTYPE html><html><head>
<meta charset="UTF-8">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/molstar@3.35.0/build/viewer/molstar.css">
<script src="https://cdn.jsdelivr.net/npm/molstar@3.35.0/build/viewer/molstar.js"></script>
<style>html,body{{margin:0;padding:0;overflow:hidden;background:#fff}}#viewer{{width:{width}px;height:{height}px}}</style>
</head><body><div id="viewer"></div><script>
const CONFIG={{activeChain:"{chain}",residueColors:{colors_js},pdbB64:"{pdb_b64}"}};
function hexToInt(h){{return parseInt(h.replace('#',''),16);}}
function rkey(unit,el){{
  const h=unit.model.atomicHierarchy;
  return h.chains.auth_asym_id.value(unit.chainIndex[el])+':'+
         h.residues.auth_seq_id.value(unit.residueIndex[el]);
}}
function registerTheme(plugin){{
  const name='de-'+Math.random().toString(36).slice(2);
  const rc=CONFIG.residueColors;
  const P={{name,label:'DE',category:'Custom',
    factory:(ctx,props)=>{{return{{factory:P.factory,granularity:'group',props,description:'DE',
      color:(loc)=>{{try{{
        const{{unit,element}}=loc;
        const asym=unit.model.atomicHierarchy.chains.auth_asym_id.value(unit.chainIndex[element]);
        if(asym!==CONFIG.activeChain)return 0xE8E8E8;
        const c=rc[rkey(unit,element)];return c?hexToInt(c):0xCCCCCC;
      }}catch(e){{return 0xCCCCCC;}}}}
    }};}},
    getParams:()=>({{}}),defaultValues:{{}},isApplicable:()=>true}};
  plugin.representation.structure.themes.colorThemeRegistry.add(P);
  return name;
}}
async function main(){{
  const v=await molstar.Viewer.create('viewer',{{
    layoutIsExpanded:false,layoutShowControls:false,layoutShowLeftPanel:false,
    layoutShowSequence:false,layoutShowLog:false,viewportShowExpand:false,
    viewportShowSelectionMode:false,viewportShowAnimation:false}});
  const plugin=v.plugin;
  plugin.canvas3d.setProps({{renderer:{{backgroundColor:0xFFFFFF}},
    postprocessing:{{outline:{{name:'on',params:{{scale:1.5,threshold:0.2,color:0x000000,includeTransparent:false}}}}}}}});
  const blob=new Blob([atob(CONFIG.pdbB64)],{{type:'chemical/x-pdb'}});
  const url=URL.createObjectURL(blob);
  const data=await plugin.builders.data.download({{url,isBinary:false}});
  const traj=await plugin.builders.structure.parseTrajectory(data,'pdb');
  await plugin.builders.structure.hierarchy.applyPreset(traj,'default');
  URL.revokeObjectURL(url);
  const theme=registerTheme(plugin);
  for(const s of plugin.managers.structure.hierarchy.current.structures)
    if(s.components?.length)
      await plugin.managers.structure.component.updateRepresentationsTheme(s.components,{{color:theme}});
}}
main();
</script></body></html>"""


def show_molstar(
    df: pd.DataFrame,
    score_col: str,
    pdb_file: str | Path,
    gene_label: str,
    chain: str = "A",
    width: int = 700,
    height: int = 500,
    *,
    open_in_browser: bool = True,
) -> None:
    """Colour structure by per-residue mean score; browser locally, inline in Colab."""
    from IPython.display import HTML, display as ipy_display

    site = df.groupby("position")[score_col].mean()
    vmax = float(site.abs().quantile(0.95)) or 1.0
    cmap = plt.get_cmap("RdBu_r")
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    residue_colors = {}
    for pos, val in site.items():
        r, g, b, _ = cmap(norm(float(val)))
        residue_colors[f"{chain}:{int(pos)}"] = (
            f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"
        )

    pdb_str = Path(pdb_file).read_text()
    html = molstar_html(pdb_str, residue_colors, chain=chain, width=width, height=height)

    if open_in_browser:
        with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w") as tmp:
            tmp.write(html)
            path = tmp.name
        webbrowser.open(f"file://{path}")
        print(f"{score_col} ({gene_label}): opened in browser — {path}")
    else:
        ipy_display(HTML(html))

    print(f"{score_col}  Blue ← 0 → Red  (±{vmax:.2f} kcal/mol, RdBu_r)")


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
    for col in ("de_fold", "de_dark"):
        if col in df.columns:
            print(f"  {col}: mean={df[col].mean():.3f}  std={df[col].std():.3f} kcal/mol")
