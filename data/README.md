# Publication data tables

Processed tables for reproducing paper figures. Generated locally by
`scripts/export_tables/` from the parent analysis project; upload to Zenodo as a
final step.

All energies are in **kcal/mol**. Variant IDs use the format `H77Y`
(`wt_aa` + `position` + `mut_aa`).

## Terminology

| Symbol | Meaning |
|--------|---------|
| `de_fold` | Folding Energy Change (ΔΔG prediction) |
| `psi_evo` | evolutionary score |
| `kbTsel × psi_evo` | evolutionary energy change |
| `de_dark` | Dark Energy Change |

`de_dark = kbTsel × psi_evo − de_fold`

## Layout

| Folder | Figures | Main table |
|--------|---------|------------|
| `megascale/` | Fig1, Fig2A–B | `predictions.csv` |
| `human_subset/` | reference thresholds (Fig3, Fig4) | `reference_dark_energy.csv` |
| `mcsa/` | Fig2C–E | `site_scores.csv` |
| `cancer/` | Fig3 | `predictions.csv`, `observed_variants.csv` |
| `human_gof_lof/` | Fig4 | `predictions.csv`, `annotated_variants.csv` |

## Column conventions

**Identifier columns** (first column):
- `gene_name` — human subset, cancer, human GoF/LoF (HGNC symbols)
- `protein_id` — megascale, M-CSA enzymes

**Variant numbering** (all mutation-level tables):
- `position` — residue number (1-based, domain-local)
- `wt_aa` — wild-type amino acid (one letter)
- `mut_aa` — mutant amino acid (one letter)
- `variant` — compact ID: `wt_aa` + `position` + `mut_aa` (e.g. `H77Y`)

**Site-level tables** (`site_table.csv`, `site_scores.csv`) include `position` and `wt_aa`
(per-residue; no `mut_aa`).

**Column order:** ID column(s) → `position`, `wt_aa`, `mut_aa` → `variant` (if present) → scores / annotations.

**Experimental / observed values** are included as extra columns on the same row
as model predictions (empty/NaN where not measured):

| Dataset | Extra column | Meaning |
|---------|--------------|---------|
| megascale | `exp_ddG` | experimental stability measurement |
| mcsa | `functional_literature` | M-CSA active-site annotation |
| cancer (observed) | `gene_type` | Oncogene / TSG classification (after `gene_name`) |
| human GoF/LoF (annotated) | `variant_mechanism_label` | GoF / LoF / gnomAD label |

Primary model columns are always `de_fold` and `de_dark` (AWSEM + PottsMPNN blend).

## Generate tables

From the parent project root (`project/`):

```bash
python blend_and_disentangle/scripts/export_tables/run_all.py
```

Or per dataset:

```bash
python blend_and_disentangle/scripts/export_tables/make_megascale_table.py
python blend_and_disentangle/scripts/export_tables/make_human_subset_table.py
python blend_and_disentangle/scripts/export_tables/make_mcsa_table.py
python blend_and_disentangle/scripts/export_tables/make_cancer_tables.py
python blend_and_disentangle/scripts/export_tables/make_human_gof_lof_tables.py
```

## Notebooks

See `notebooks/`:

- `megascale_figures.ipynb` — blend calibration (Fig1) + RMSE curves (Fig2A–B)
- `mcsa_figures.ipynb` — enzyme active sites (Fig2C–E)
- `cancer_figures.ipynb` — cancer gene panels (Fig3)
- `human_gof_lof_figures.ipynb` — GoF/LoF analysis (Fig4)
- `ExploreHumanGene.ipynb` — browse pre-computed results by gene (human_subset ∪ cancer ∪ human_gof_lof)
