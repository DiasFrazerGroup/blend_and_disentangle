"""Interactive ipywidgets UI for BlendAndDisentangle.ipynb.

Works identically in VSCode, Colab, and Kaggle. AlphaFold download, AWSEM,
PottsMPNN, and ESM1v run once via the "Run models" button; the λ slider only
recomputes the blend and dark-energy arithmetic (cheap, vectorized pandas
operations) and replots, so sliding it stays fast even for large proteins.
"""

from __future__ import annotations

import os

import ipywidgets as widgets
import matplotlib.pyplot as plt
from IPython.display import display

from .awsem import run_awsem
from .esm1v import run_esm1v
from .pottsmpnn import run_pottsmpnn

_AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")
_KEYS = ["position", "wt_aa", "mut_aa"]

SCALE_AWSEM = 0.07782
SCALE_POTTSMPNN = 0.29326
DE_FOLD_SCALE = 0.9777
DEFAULT_LAMBDA = 0.6674


def _download_alphafold(uniprot_id, out_dir=".", fragment=1):
    """Download AlphaFold PDB, trying model versions 6, 4, 3, 2 (newest first)."""
    import requests

    for version in (6, 4, 3, 2):
        fname = f"AF-{uniprot_id}-F{fragment}-model_v{version}.pdb"
        path = os.path.join(out_dir, fname)
        if os.path.exists(path):
            return path
    for version in (6, 4, 3, 2):
        fname = f"AF-{uniprot_id}-F{fragment}-model_v{version}.pdb"
        path = os.path.join(out_dir, fname)
        url = f"https://alphafold.ebi.ac.uk/files/{fname}"
        r = requests.get(url)
        if r.status_code == 200:
            with open(path, "w") as fh:
                fh.write(r.text)
            return path
    raise ValueError(f"AlphaFold structure not found for {uniprot_id} (tried versions 6, 4, 3, 2).")


def _plot_heatmap(df, score_col, title, label, vmax=4, cmap="RdBu_r", figsize=(16, 4)):
    pivot = df.pivot_table(index="mut_aa", columns="position", values=score_col, aggfunc="mean")
    pivot = pivot.reindex(_AA_ORDER)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(pivot.values, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="none")
    plt.colorbar(im, ax=ax, label=f"{label} (kcal/mol)")
    ax.set_yticks(range(len(_AA_ORDER)))
    ax.set_yticklabels(_AA_ORDER, fontsize=8)
    ax.set_xlabel("Position")
    ax.set_title(title, fontsize=12)
    n = pivot.shape[1]
    step = max(1, n // 20)
    ticks = list(range(0, n, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([pivot.columns[t] for t in ticks], fontsize=7, rotation=45)
    plt.tight_layout()
    plt.show()


def _show_structure(df, score_col, pdb_file, chain, label):
    import frustratometer

    site = df.groupby("position")[score_col].mean()
    vmax = float(site.abs().quantile(0.95)) or 1.0
    positions = site.index.astype(int).to_numpy()
    colors = frustratometer.dark_energy.map_hist_to_colors(site.values, -vmax, vmax, 0, cmap="RdBu_r")
    frustratometer.dark_energy.create_color_bar("RdBu_r", -vmax, vmax, 0, label=f"{label} (kcal/mol)")
    view = frustratometer.dark_energy.view_3dmol(positions, colors, pdb_file, chain=chain)
    view.show()


def _mutant_table(df):
    from itables import show as itables_show

    view = df[_KEYS + ["de_fold", "de_dark"]].round(3).rename(
        columns={"de_fold": "ΔE_fold", "de_dark": "ΔE_dark"}
    )
    itables_show(view, scrollY="350px", scrollCollapse=True, paging=False)


class BlendUI:
    """UniProt input + λ slider + heatmaps/structure/sortable table, all inline."""

    def __init__(self, repo_dir, pdb_dir=".", uniprot_id="P04637", chain="A", on_colab=False):
        self.repo_dir = repo_dir
        self.pdb_dir = pdb_dir
        self.pottsmpnn_dir = os.path.join(repo_dir, "external_models", "PottsMPNN")
        self.on_colab = on_colab

        self.uniprot_box = widgets.Text(
            value=uniprot_id, description="UniProt ID:", style={"description_width": "initial"}
        )
        self.chain_box = widgets.Text(value=chain, description="Chain:", layout=widgets.Layout(width="120px"))
        self.run_button = widgets.Button(description="Run models", button_style="primary")
        self.save_button = widgets.Button(description="Save results")
        self.lambda_slider = widgets.FloatSlider(
            value=DEFAULT_LAMBDA,
            min=0.0,
            max=1.0,
            step=0.001,
            description="λ",
            continuous_update=False,  # only recompute on release, not every drag tick
            readout_format=".3f",
            layout=widgets.Layout(width="500px"),
        )
        self.lambda_slider.disabled = True
        self.save_button.disabled = True
        self.status = widgets.Output()
        self.results = widgets.Output()

        self.run_button.on_click(self._on_run)
        self.save_button.on_click(self._on_save)
        self.lambda_slider.observe(self._on_lambda_change, names="value")

        self._df_a = None
        self._df_p = None
        self._df_esm1v = None
        self.pdb_file = None
        self.uniprot_id = None
        self.chain = chain
        self.df_de = None  # last computed table (exposed for scripting/export)

    def show(self):
        controls = widgets.HBox([self.uniprot_box, self.chain_box, self.run_button, self.save_button])
        display(controls, self.status, self.lambda_slider, self.results)

    def _on_run(self, _button):
        self.uniprot_id = self.uniprot_box.value.strip()
        self.chain = self.chain_box.value.strip() or "A"
        self.lambda_slider.disabled = True
        self.save_button.disabled = True
        self.status.clear_output()
        with self.status:
            print(f"Downloading AlphaFold structure for {self.uniprot_id}...")
            self.pdb_file = _download_alphafold(self.uniprot_id, out_dir=self.pdb_dir)
            print(f"Using: {self.pdb_file}")

            import frustratometer

            sequence = frustratometer.pdb.get_sequence(self.pdb_file, chain=self.chain)
            print(f"Sequence ({len(sequence)} aa): {sequence[:60]}...")

            print("Running AWSEM...")
            df_a = run_awsem(self.pdb_file, f"{self.uniprot_id}_awsem.csv", chain=self.chain)

            print("Running PottsMPNN...")
            df_p = run_pottsmpnn(
                self.pdb_file,
                f"{self.uniprot_id}_pottsmpnn.csv",
                chain=self.chain,
                pottsmpnn_dir=self.pottsmpnn_dir,
            )

            print("Running ESM1v (a few minutes on GPU, longer on CPU)...")
            df_esm1v = run_esm1v(sequence, f"{self.uniprot_id}_esm1v.csv")

            for df in (df_a, df_p):
                mn = df["position"].min()
                if mn != 1:
                    df["position"] = df["position"] - (mn - 1)

            self._df_a, self._df_p, self._df_esm1v = df_a, df_p, df_esm1v
            print("Done. Move the λ slider below to explore the blend.")

        self.lambda_slider.disabled = False
        self.save_button.disabled = False
        self._render()

    def _on_lambda_change(self, _change):
        self._render()

    def _on_save(self, _button):
        if self.df_de is None:
            return
        path = f"{self.uniprot_id}_results.csv"
        cols = _KEYS + ["de_fold", "psi_evo", "kbTsel", "de_dark"]
        self.df_de[cols].to_csv(path, index=False)
        with self.status:
            print(f"Saved: {path}")
        if self.on_colab:
            from google.colab import files

            files.download(path)

    def _render(self):
        if self._df_a is None:
            return
        lam = self.lambda_slider.value
        df_blend = self._df_a[_KEYS + ["AWSEM"]].merge(self._df_p[_KEYS + ["PottsMPNN_ddG"]], on=_KEYS)
        df_blend["blend_ddG"] = (
            SCALE_AWSEM * (1 - lam) * df_blend["AWSEM"] + SCALE_POTTSMPNN * lam * df_blend["PottsMPNN_ddG"]
        )
        df_blend["de_fold"] = DE_FOLD_SCALE * df_blend["blend_ddG"]

        df_de = df_blend[_KEYS + ["de_fold"]].merge(
            self._df_esm1v[_KEYS + ["ESM1v_masked"]], on=_KEYS, how="inner"
        )
        df_de["psi_evo"] = -1.0 * df_de["ESM1v_masked"]
        kbTsel = df_de["de_fold"].std(ddof=1) / df_de["psi_evo"].std(ddof=1)
        df_de["kbTsel"] = kbTsel
        df_de["de_dark"] = kbTsel * df_de["psi_evo"] - df_de["de_fold"]
        self.df_de = df_de

        with self.results:
            self.results.clear_output(wait=True)
            print(f"λ = {lam:.3f}   kbTsel = {kbTsel:.4f} kcal/mol")
            _plot_heatmap(df_de, "de_fold", r"$\Delta E^{fold}$ — folding energy change", r"$\Delta E^{fold}$")
            _show_structure(df_de, "de_fold", self.pdb_file, self.chain, r"$\Delta E^{fold}$")
            _plot_heatmap(df_de, "de_dark", r"$\Delta E^{dark}$ — dark energy change", r"$\Delta E^{dark}$")
            _show_structure(df_de, "de_dark", self.pdb_file, self.chain, r"$\Delta E^{dark}$")
            _mutant_table(df_de)
