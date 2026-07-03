"""Interactive ipywidgets UI for ExploreHumanGene.ipynb.

Works identically in VSCode, Colab, and Kaggle.
"""

from __future__ import annotations

from pathlib import Path

import ipywidgets as widgets
from IPython.display import display

from .human_gene_viz import (
    download_alphafold,
    load_gene_variants_from_catalog,
    plot_heatmap,
    resolve_gene,
    show_structure,
    summarise_gene,
)

_KEYS = ["position", "wt_aa", "mut_aa"]


def _mutant_table(df):
    from itables import show as itables_show

    view = df[_KEYS + ["de_fold", "de_dark"]].round(3).rename(
        columns={"de_fold": "ΔE_fold", "de_dark": "ΔE_dark"}
    )
    itables_show(view, scrollY="350px", scrollCollapse=True, paging=False)


class GeneUI:
    """Gene/UniProt input + heatmaps/structure/sortable table, all inline."""

    def __init__(self, gene_index, source_paths, pdb_dir, default_gene="BCL2", chain="A"):
        self.gene_index = gene_index
        self.source_paths = source_paths
        self.pdb_dir = Path(pdb_dir)
        self.chain = chain

        self.gene_box = widgets.Text(
            value=default_gene, description="Gene / UniProt:", style={"description_width": "initial"}
        )
        self.go_button = widgets.Button(description="Load", button_style="primary")
        self.status = widgets.Output()
        self.results = widgets.Output()

        self.go_button.on_click(self._on_go)

        self.df = None
        self.gene_name = None
        self.uniprot = None
        self.pdb_file = None

    def show(self):
        controls = widgets.HBox([self.gene_box, self.go_button])
        display(controls, self.status, self.results)

    def _on_go(self, _button):
        self.status.clear_output()
        self.results.clear_output()
        with self.status:
            try:
                gene_name, uniprot, sources = resolve_gene(self.gene_box.value, self.gene_index)
            except ValueError as e:
                print(e)
                return
            print(f"Matched: {gene_name} ({uniprot})  [{sources}]")
            df = load_gene_variants_from_catalog(self.source_paths, uniprot, sources)
            summarise_gene(df, gene_name, uniprot, sources=sources)
            print("Downloading AlphaFold structure...")
            pdb_file = download_alphafold(uniprot, out_dir=str(self.pdb_dir))
            print(f"Structure: {pdb_file}")

        self.gene_name, self.uniprot, self.df, self.pdb_file = gene_name, uniprot, df, pdb_file
        label = f"{gene_name} ({uniprot})"

        with self.results:
            plot_heatmap(
                df, "de_fold", "Folding Energy Change (ΔΔG prediction)", label, label=r"$\Delta E^{fold}$"
            )
            show_structure(df, "de_fold", pdb_file, label, chain=self.chain, label=r"$\Delta E^{fold}$")
            plot_heatmap(df, "de_dark", "Dark Energy Change", label, label=r"$\Delta E^{dark}$")
            show_structure(df, "de_dark", pdb_file, label, chain=self.chain, label=r"$\Delta E^{dark}$")
            _mutant_table(df)
