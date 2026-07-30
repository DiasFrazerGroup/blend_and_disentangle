# Publication data tables

Processed tables for reproducing paper figures, published on Zenodo
([doi.org/10.5281/zenodo.21241135](https://doi.org/10.5281/zenodo.21241135)) as one `.zip` per
folder below.

**You do not need to download anything by hand.** Every notebook fetches exactly the tables it
uses on first run and skips files that are already here. To pre-fetch from a shell:

```bash
python -m blend_and_disentangle.zenodo                    # all five datasets (~400 MB)
python -m blend_and_disentangle.zenodo megascale          # one dataset
python -m blend_and_disentangle.zenodo cancer --files observed_variants.csv.gz
```

Only the requested members are transferred, so `cancer/observed_variants.csv.gz` costs 0.1 MB
rather than the 44 MB of the archive that contains it. If you would rather download the archives
from the Zenodo web page, extract each one into `data/<dataset>/` — the folder names and paths
below must match.

All files are gzip-compressed CSVs (`.csv.gz`) — `pandas.read_csv()` reads them
transparently, no need to decompress first. All energies are in **kcal/mol**.

## Terminology


| Symbol             | Meaning                                |
| ------------------ | -------------------------------------- |
| `de_fold`          | Folding Energy Change (ΔΔG prediction) |
| `psi_evo`          | Evolutionary score                     |
| `kbTsel × psi_evo` | Evolutionary energy change             |
| `de_dark`          | Dark Energy Change                     |


`de_dark = kbTsel × psi_evo − de_fold`

**Which blend is "de_fold"/"de_dark"?** Everywhere in these tables, unqualified
`de_fold`/`de_dark` are the **primary AWSEM-PottsMPNN blend** (the model combination
used throughout the paper). In the two tables that also carry other models side by
side (`mcsa/site_scores_all_models.csv.gz`, `human_gof_lof/annotated_variants.csv.gz`),
that same primary blend is spelled out explic

itly as
`de_fold_blend_awsem_pottsmpnn` / `de_dark_blend_awsem_pottsmpnn`, matching the
naming used for the other blends in those files (`de_fold_blend_awsem_proteinmpnn`,
`de_fold_blend_awsem_esmif`, ...) and the pure single-model scores
(`de_fold_pure_awsem`, `de_fold_pure_pottsMPNN`, ...).

## Layout


| Folder           | Figures                                          | Rows × Cols   | Resolution     | Genes/proteins     |
| ---------------- | ------------------------------------------------ | ------------- | -------------- | ------------------ |
| `megascale/`     | Fig1, Fig2A–B                                    | see below     | variant / site | 335 / 189 proteins |
| `human_subset/`  | reference thresholds (Fig3, Fig4) + gene browser | 2,098,759 × 7 | variant        | 200 genes          |
| `mcsa/`          | Fig2C–E                                          | see below     | site           | 880 enzymes        |
| `cancer/`        | Fig3 + gene browser                              | see below     | variant        | 80 genes           |
| `human_gof_lof/` | Fig4 + gene browser                              | see below     | variant        | 714 genes          |




## Files



### `megascale/` — benchmark set with experimental ΔΔG (Fig1, Fig2A–B)


| File                       | Rows × Cols  | Size    | Columns                                                                                                                                                                                                                                                       |
| -------------------------- | ------------ | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `predictions.csv.gz`       | 355,572 × 11 | 16.8 MB | `protein_id`, `position`, `wt_aa`, `mut_aa`, `variant`, `background` (natural/artificial), `exp_ddG`, `AWSEM`, `PottsMPNN`, `ProteinMPNN`, `ESMif` — raw per-model scores only (Fig1 correlates these against `exp_ddG`; no blended `de_fold`/`de_dark` here) |
| `site_table.csv.gz`        | 10,430 × 9   | 0.6 MB  | `protein_id`, `position`, `wt_aa`, `de_dark_site`, `exp_site`, `AWSEM_site`, `PottsMPNN_site`, `ProteinMPNN_site`, `ESMif_site` — site-level, natural proteins only (Fig2A/B RMSE panels)                                                                     |
| `blend_calibration.csv.gz` | 945 × 3      | <0.1 MB | `protein_id`, `model_2`, `best_lambda` — per-protein optimal AWSEM-vs-`model_2` blend weight (Pearson r, natural proteins). This is the single AWSEM/Pearson/natural slice of a larger internal λ-sweep; only that slice is published                         |




### `human_subset/` — reference distribution + gene browser


| File                           | Rows × Cols   | Size    | Columns                                                                                                                                                                                                                                       |
| ------------------------------ | ------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `reference_dark_energy.csv.gz` | 2,098,759 × 7 | 46.4 MB | `gene_name`, `uniprot`, `position`, `wt_aa`, `mut_aa`, `de_fold`, `de_dark`. Used two ways: (1) the background distribution for evolutionary-energy percentile thresholds in Fig3/Fig4, (2) a gene-browser source in `ExploreHumanGene.ipynb` |
| `gene_index.csv.gz`            | 200 × 2       | <0.1 MB | `gene_name`, `uniprot` — fast lookup index                                                                                                                                                                                                    |


**Demo data (not in this Zenodo download):** `notebooks/demo_data/demo_BCL2.csv` is a
small, uncompressed, GitHub-tracked one-gene (BCL2, 4,541 variants) subset of this
table. `ExploreHumanGene.ipynb` falls back to it automatically when
`human_subset/reference_dark_energy.csv.gz` is absent, so the gene browser still works
offline (BCL2 only). It's a plain `.csv`, not part of the Zenodo archive.

### `mcsa/` — M-CSA enzyme active sites (Fig2C–E)


| File                                | Rows × Cols  | Size    | Columns                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| ----------------------------------- | ------------ | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `site_scores_all_models.csv.gz`     | 314,648 × 24 | 25.0 MB | `protein_id`, `position`, `wt_aa`, `functional_literature` (M-CSA active-site annotation), `wt_match`; pure single-model scores `de_fold_pure_{awsem,pottsMPNN,proteinmpnn,esmif,thermompnn}` + matching `de_dark_pure_*`; AWSEM-blend scores `de_fold_blend_awsem_{pottsmpnn,proteinmpnn,esmif}` + matching `de_dark_blend_awsem_*`; plus `blend_awsem_pottsMPNN`, `ESM1v_masked`, `psi_evo`. `_ddg`-suffixed alternate-scoring columns were dropped (unused) |
| `functional_sites_auprc_all.csv.gz` | 13 × 3       | <0.1 MB | `score` (model/blend name), `mean_per_protein_AUPRC`, `sem_per_protein_AUPRC` — one row per pure/blend `de_dark_*` score plus `psi_evo_raw`                                                                                                                                                                                                                                                                                                                                    |




### `cancer/` — cancer gene variants (Fig3) + gene browser


| File                       | Rows × Cols   | Size    | Columns                                                                                                                                                                                                                            |
| -------------------------- | ------------- | ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `predictions.csv.gz`       | 1,782,504 × 8 | 44.4 MB | `gene_name`, `uniprot`, `position`, `wt_aa`, `mut_aa`, `variant`, `de_fold`, `de_dark` — all possible variants across 80 cancer genes; used only by `ExploreHumanGene.ipynb`'s gene browser, not by `cancer_figures.ipynb`         |
| `observed_variants.csv.gz` | 3,157 × 8     | 0.1 MB  | `gene_name`, `gene_type` (Oncogene / Tumor Suppressor Gene / Kinase Oncogene / GTPase Oncogene), `position`, `wt_aa`, `mut_aa`, `variant`, `de_fold`, `de_dark` — observed mutations across 42 genes; source for Fig3 panels A/B/G |
| `gene_index.csv.gz`        | 80 × 2        | <0.1 MB | `gene_name`, `uniprot`                                                                                                                                                                                                             |




### `human_gof_lof/` — GoF/LoF disease variants (Fig4) + gene browser


| File                        | Rows × Cols    | Size     | Columns                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| --------------------------- | -------------- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `predictions.csv.gz`        | 11,133,449 × 9 | 274.4 MB | `gene_name`, `uniprot`, `position`, `wt_aa`, `mut_aa`, `variant`, `de_fold`, `de_dark`, `variant_mechanism_label` — all possible variants across 714 genes; used only by `ExploreHumanGene.ipynb`'s gene browser, not by `human_gof_lof_figures.ipynb`                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `annotated_variants.csv.gz` | 297,784 × 34   | 67.3 MB  | `gene_name`, `uniprot`, `position`, `wt_aa`, `mut_aa`, `variant`, `variant_mechanism_label`, `Class` (HGMD Disease / gnomAD), `Gene_mechanism_label` (HI/AR/Other LOF/GOF/gnomAD), `psi_evo`, `kbTsel`; primary blend `de_fold_blend_awsem_pottsmpnn`/`de_dark_blend_awsem_pottsmpnn` (Fig4A); pure scores `de_fold_pure_{awsem,pottsMPNN,proteinmpnn,esmif,thermompnn}` + `de_dark_pure_*` + `kbTsel_pure_*`; AWSEM-blend scores `de_fold_blend_awsem_{proteinmpnn,esmif}` + `de_dark_blend_awsem_*` + `kbTsel_blend_awsem_*` (Fig4B). `Inheritance`, `raw_FoldX_Monomer`, `blend_awsem_pottsMPNN`, `ESM1v_masked`, and all `_ddg`-suffixed columns were dropped (unused by any current plot) |
| `gene_index.csv.gz`         | 714 × 2        | <0.1 MB  | `gene_name`, `uniprot`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |




## Column conventions

**Identifier columns** (first column): `gene_name` (human subset, cancer, human GoF/LoF —
HGNC symbols) or `protein_id` (megascale, M-CSA enzymes).

**Variant numbering** (all mutation-level tables): `position` (residue number, 1-based,
domain-local), `wt_aa` / `mut_aa` (one-letter amino acids), `variant` (compact ID:
`wt_aa` + `position` + `mut_aa`, e.g. `H77Y`) where present. Site-level tables
(`site_table.csv.gz`, `site_scores_all_models.csv.gz`) have `position`/`wt_aa` only
(no `mut_aa`, since a site aggregates across all substitutions there).

## Notebooks

See `notebooks/`:

- `megascale_figures.ipynb` — blend calibration (Fig1) + RMSE curves (Fig2A–B)
- `mcsa_figures.ipynb` — enzyme active sites (Fig2C–E)
- `cancer_figures.ipynb` — cancer gene panels (Fig3)
- `human_gof_lof_figures.ipynb` — GoF/LoF analysis (Fig4)
- `ExploreHumanGene.ipynb` — browse pre-computed results by gene (human_subset ∪ cancer ∪ human_gof_lof)

