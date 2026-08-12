# Blend and Disentangle  —  Version 1.0

> Galpern, E. A., Soler Sanchis, X., Pugh, C., Billeci, F., Frazer, J. & Dias, M.  
> **Blending physics-based and inverse folding models to disentangle variant effects on stability and function.**  
> *bioRxiv* 2026.07.30.741764; doi: [https://doi.org/10.64898/2026.07.30.741764](https://doi.org/10.64898/2026.07.30.741764)

**Data:** the processed tables needed to reproduce the paper figures are on Zenodo:
[doi.org/10.5281/zenodo.21241135](https://doi.org/10.5281/zenodo.21241135). See
[`data/README.md`](data/README.md) for what's in each file.

**License:** [MIT](LICENSE) — Copyright (c) 2026 DiasFrazerGroup.

This software does two things:

**1. Blend structural models for ΔΔG prediction.**  
Combines the physics-based model AWSEM and the learned inverse-folding model PottsMPNN into a single, calibrated ΔΔG score. The blend weight λ controls the contribution of each model and can be tuned; the paper-optimal value (λ = 0.6674) was determined on 189 natural proteins from the megascale benchmark.

![Pipeline](figures/fig1_scheme.png)

**2. Disentangle dark energy from folding energy.**  
Combines the folding energy change (**de_fold**) with the evolutionary score (**psi_evo** from ESM1v) to separate evolutionary and dark energy components:

```
kbTsel              =  std(de_fold) / std(psi_evo)     # calibration constant
evolutionary energy =  kbTsel × psi_evo               # evolutionary energy change
de_dark             =  kbTsel × psi_evo  −  de_fold   # dark energy change
```

**Terminology**

| Symbol | Meaning |
|--------|---------|
| `de_fold` | folding energy change |
| `psi_evo` | evolutionary score |
| `kbTsel × psi_evo` | evolutionary energy change |
| `de_dark` | dark energy change |

---

## Installation

```bash
git clone https://github.com/DiasFrazerGroup/blend_and_disentangle.git
cd blend_and_disentangle
conda env create -f environment.yml
conda activate blend_and_disentangle
pip install -e ".[notebooks]"   # + Jupyter extras used by notebooks/
```

> **GPU (recommended for ESM1v):** after `pip install -e .`, use a CUDA torch build on NVIDIA machines, or Apple MPS on Mac (auto-selected when available):
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu121   # CUDA 12.1
> pip install torch --index-url https://download.pytorch.org/whl/cu118   # CUDA 11.8
> # Apple Silicon: the default pip/conda torch already includes MPS — no extra install.
> # Force a device:  python run.py --uniprot P04637 --device mps
> #                  python run.py --uniprot P04637 --device cuda
> #                  python run.py --uniprot P04637 --device cpu
> ```
> AWSEM runs on CPU only. PottsMPNN and ESM1v use CUDA or Apple MPS when available.
> ESM1v on CPU takes ~25–45 min per protein; on a T4 GPU ~1.5–3 min (Apple MPS is typically much faster than CPU, though usually slower than a discrete NVIDIA GPU).

---

## Notebooks (Google Colab ready)

All notebooks below run in **Google Colab** (click the badge) or locally from `notebooks/` with the
`blend_and_disentangle` environment. On Colab they clone this repository and install what is missing;
on a local checkout they reuse the environment and download only missing data into `data/`.

### 1. Predict and visualise folding / dark energy on any protein

[`notebooks/BlendAndDisentangle.ipynb`](notebooks/BlendAndDisentangle.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DiasFrazerGroup/blend_and_disentangle/blob/main/notebooks/BlendAndDisentangle.ipynb)

Runs the full pipeline on a **single protein**, turning a structure into a mechanistic decomposition
of every possible single–amino-acid substitution. Starting from a protein structure it:

1. scores all point mutations with a physics-based model (**AWSEM**) and an inverse-folding model (**PottsMPNN**);
2. **blends** the two into a folding energy change Δ*E*<sup>fold</sup> — a calibrated proxy for the experimental folding-stability change ΔΔG (blend weight λ);
3. runs the protein language model **ESM1v** to obtain an evolutionary score ΔΨ<sup>evo</sup>; and
4. **disentangles** the evolutionary signal into a folding-stability part (Δ*E*<sup>fold</sup>) and a *dark energy* part (Δ*E*<sup>dark</sup>) — the evolutionary constraint on function *beyond* folding.

Each result is shown as a per-residue heatmap and a 3D structure coloured by energy change.
Enter a UniProt ID (AlphaFold structure downloaded automatically) or upload a PDB. On Colab, pick a
GPU runtime for ESM1v (**Runtime → Change runtime type → T4 GPU**). Results are written to
`notebooks/outputs/single_protein/` and reused on re-runs.

### 2. Visualise results for the human genes studied in the paper

[`notebooks/ExploreHumanGene.ipynb`](notebooks/ExploreHumanGene.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DiasFrazerGroup/blend_and_disentangle/blob/main/notebooks/ExploreHumanGene.ipynb)

Visualise **Δ*E*<sup>fold</sup>** (Folding Energy Change) and **Δ*E*<sup>dark</sup>** (Dark Energy Change)
in heatmaps and 3D structures for human proteins — using **pre-computed** results (no model re-runs).
Version 1.0 includes precomputed scores for the genes studied in the manuscript. Enter an HGNC gene
symbol or UniProt ID (e.g. `BCL2`, `TP53`, `KCNJ2`). The gene catalogue is the union of the sources
that are present:

| Source | Genes | Download |
|---|---|---|
| `human_subset` | 200 reference genes (e.g. `BCL2`) | ~46 MB |
| `cancer` | 80 cancer genes (e.g. `TP53`) | ~44 MB |
| `human_gof_lof` | 714 GoF/LoF genes (e.g. `KCNJ2`) | ~274 MB — set `INCLUDE_GOF_LOF = True` |

### 3. Reproduce the article main figures

These notebooks reproduce the paper panels from pre-exported Zenodo tables — **no model runs**.
Data: [doi.org/10.5281/zenodo.21241135](https://doi.org/10.5281/zenodo.21241135).

#### Megascale figures (Fig1 + Fig2A/B)

[`notebooks/megascale_figures.ipynb`](notebooks/megascale_figures.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DiasFrazerGroup/blend_and_disentangle/blob/main/notebooks/megascale_figures.ipynb)

Reproduce the global-benchmark panels from the **megascale** dataset (Tsuboyama *et al.* 2023):
experimental folding-stability changes (ΔΔG) for single-site variants of 335 proteins
(189 natural domains + 146 de novo designs).

- **Fig 1 — does blending help globally?** For each blend weight λ, how well does the blended
  Δ*E*<sup>fold</sup> correlate (Pearson r) with the experimental ΔΔG?
- **Fig 2A/B — where does blending help?** RMSE against experimental ΔΔG as a function of how
  functionally constrained a site is (dark-energy percentile).

#### M-CSA enzyme figures (Fig2C–E)

[`notebooks/mcsa_figures.ipynb`](notebooks/mcsa_figures.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DiasFrazerGroup/blend_and_disentangle/blob/main/notebooks/mcsa_figures.ipynb)

Reproduce the enzyme active-site panels at **annotated catalytic residues** from the Mechanism and
Catalytic Site Atlas (M-CSA).

- **Fig 2C** — TEM-1 β-lactamase: Δ*E*<sup>fold</sup> at each catalytic residue, pure vs. AWSEM-blend models.
- **Fig 2D** — the same comparison across all M-CSA enzymes (per-protein mean at active sites).
- **Fig 2E** — how well each model's **dark energy** separates annotated catalytic sites from the rest (AUPRC).

#### Cancer gene figures (Fig3)

[`notebooks/cancer_figures.ipynb`](notebooks/cancer_figures.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DiasFrazerGroup/blend_and_disentangle/blob/main/notebooks/cancer_figures.ipynb)

Reproduce the cancer variant-decomposition panels. Somatic missense variants in cancer-driver genes
(from IntOGen) are decomposed into Δ*E*<sup>fold</sup> and Δ*E*<sup>dark</sup>. Central finding:
**oncogene** drivers largely preserve stability but carry high dark energy, whereas
**tumour-suppressor** drivers are dominated by destabilisation.

- **Fig 3A/B** — mean Δ*E*<sup>fold</sup> vs Δ*E*<sup>dark</sup> as a function of pathogenicity percentile.
- **Fig 3G** — per-gene averages for the top 10% most pathogenic variants.

#### Human GoF/LoF figures (Fig4)

[`notebooks/human_gof_lof_figures.ipynb`](notebooks/human_gof_lof_figures.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DiasFrazerGroup/blend_and_disentangle/blob/main/notebooks/human_gof_lof_figures.ipynb)

Reproduce the gain-/loss-of-function panels. Pathogenic missense variants from 714 genes
(HGMD-derived, curated by Gerasimavicius *et al.*) are annotated as **gain-of-function (GOF)** or
**loss-of-function (LOF)**; putatively benign gnomAD variants serve as controls.

- **Fig 4A** — distribution of Δ*E*<sup>fold</sup> and Δ*E*<sup>dark</sup> per class.
- **Fig 4B** — median folding vs dark energy for GOF variants across every pure and blend model.

---

## Usage

### Single protein — command line

```bash
conda activate blend_and_disentangle

# From a local PDB file (name defaults to PDB filename stem)
python run.py --pdb AF-P04637-F1-model_v4.pdb
python run.py --pdb AF-P04637-F1-model_v4.pdb --name TP53

# Download AlphaFold structure automatically 
python run.py --uniprot P04637
python run.py --uniprot P04637 --name TP53
```

---

### Tuning λ and other parameters

λ controls the blend weight on PottsMPNN (0 = pure AWSEM, 1 = pure PottsMPNN).  
The paper-optimal value is **λ = 0.6674**, calibrated on 189 natural proteins.

```bash
# Command line
python run.py --pdb AF-P04637-F1-model_v4.pdb --lambda 0.5
python run.py --pdb AF-P04637-F1-model_v4.pdb --lambda 0.0   # AWSEM only
python run.py --pdb AF-P04637-F1-model_v4.pdb --lambda 1.0   # PottsMPNN only

# Notebook: change LAMBDA at the top of section 3
LAMBDA = 0.5   # ← adjust here
```

Other blend presets (AWSEM + ESM-IF, AWSEM + ProteinMPNN, etc.) are defined in
`blend_and_disentangle/params.py` and selectable with `--blend`:

```bash
python run.py --pdb my.pdb --blend awsem_esmif_corrected
```

> **Note:** Alternative blend presets are not usable in version 1.0. Only `awsem_pottsMPNN` is fully supported.

---

### Dataset — with AlphaFold PDB files

Prepare a CSV with one row per protein:

```csv
protein_id,pdb_file,chain
TP53,/path/to/AF-P04637-F1-model_v4.pdb,A
KRAS,/path/to/AF-P01116-F1-model_v4.pdb,A
```

```bash
python run.py --input_csv proteins.csv --output_dir results/
python run.py --input_csv proteins.csv --lambda 0.5   # custom λ for all proteins
```

Each step is skipped if its output file already exists — safe to resume interrupted runs.

---

### Dataset — without PDB files (download from AlphaFold)

Use a `uniprot_id` column instead of `pdb_file`:

```csv
protein_id,uniprot_id,chain
TP53,P04637,A
KRAS,P01116,A
```

```bash
python run.py --input_csv proteins.csv --pdb_dir pdbs/
```

AlphaFold structures are downloaded to `--pdb_dir` and reused on subsequent runs.  
The latest available model version is tried automatically (v6 → v4 → v3 → v2).

---

## Output format

For each protein, `run.py` creates a subdirectory under `--output_dir`:

```
results/
└── TP53/
    ├── awsem.csv           AWSEM folding energy per mutation
    ├── pottsmpnn.csv       PottsMPNN structural ddG per mutation
    ├── esm1v.csv           ESM1v masked-marginal score per mutation
    ├── blend.csv           Blended blend_ddG
    ├── results.csv         Final output — de_fold, psi_evo, kbTsel, de_dark
    └── results_Tsel.json   kbTsel and Tsel_K calibration constants
```

`results.csv` columns:

| Column | Description |
|---|---|
| `position` | Residue position (1-based) |
| `wt_aa` | Wild-type amino acid |
| `mut_aa` | Mutant amino acid |
| `de_fold` | Folding energy change (kcal/mol) |
| `psi_evo` | Evolutionary score (sign-flipped ESM1v) |
| `kbTsel` | Calibration constant: std(de_fold) / std(psi_evo) |
| `de_dark` | Dark energy change: kbTsel × psi_evo − de_fold (kcal/mol) |

`results_Tsel.json` contains the per-protein `kbTsel` (kcal/mol) and `Tsel_K` (selection temperature in K).

---

## Benchmark

Measured on a single CPU core (Intel Xeon) using human proteome AlphaFold structures (v6), 54–600 residues.  
Benchmark protein sets are in `benchmark_data/proteins_{1,10,100}.csv` (`uniprot_id`, `name`, `length` — AlphaFold PDBs are downloaded automatically).  
Reproduce timings locally with:

```bash
python scripts/benchmark.py --csv benchmark_data/proteins_1.csv --models awsem pottsmpnn
python scripts/benchmark.py --csv benchmark_data/proteins_10.csv --models awsem pottsmpnn
# Default 6-protein length sweep (76–928 aa); add esm1v only if you have a GPU:
python scripts/benchmark.py --models awsem pottsmpnn
```

ESM1v timings are approximate and depend on GPU model and batch size.

**AWSEM** — scales as O(L²), single CPU core:

| Proteins | Length range | Total time | Per protein (avg) |
|---|---|---|---|
| 1 | 348 aa | 6 s | 6 s |
| 10 | 54–544 aa | 47 s | 5 s |
| 100 | 54–600 aa | ~8 min | ~5 s |

**PottsMPNN** — approximately O(L), CPU (GPU gives ≈2× speedup):

| Proteins | Length range | Total time (CPU) | Per protein (CPU, avg) |
|---|---|---|---|
| 1 | 348 aa | 1 s | 1 s |
| 10 | 54–544 aa | 18 s | 2 s |
| 100 | 54–600 aa | 3 min | 2 s |

**ESM1v** — GPU strongly recommended; model weights ~2.5 GB (downloaded once from HuggingFace):

| Length | CPU (~1 core) | GPU T4 | GPU RAM |
|---|---|---|---|
| 100 aa | ~8 min | ~30 s | ~3 GB |
| 300 aa | ~25 min | ~90 s | ~3 GB |
| 600 aa | ~50 min | ~3 min | ~4 GB |

**Estimated total runtime per protein (~300–500 aa):**

| Model | CPU | GPU |
|---|---|---|
| AWSEM | 5–12 s | same (no GPU) |
| PottsMPNN | 1–5 s | < 1 s |
| ESM1v | 25–45 min | 1.5–3 min |

For 1 000 proteins (~400 aa) on a single machine: AWSEM ≈ 2 h, PottsMPNN ≈ 1 h, ESM1v ≈ 40 h (CPU) or 2.5 h (GPU).  
Scale across cluster nodes by splitting `--input_csv` into parallel batches.

---

## Data

Processed tables for the figure and gene-browser notebooks live under `data/` (large files are
gitignored). Each notebook downloads the tables it needs on first run. To pre-fetch from the
command line:

```bash
python -m blend_and_disentangle.zenodo                    # every dataset (~400 MB)
python -m blend_and_disentangle.zenodo cancer             # one dataset
python -m blend_and_disentangle.zenodo mcsa --files functional_sites_auprc_all.csv.gz
```

Downloads come from Zenodo ([doi.org/10.5281/zenodo.21241135](https://doi.org/10.5281/zenodo.21241135));
only the requested files are transferred, and existing files are never re-downloaded.

See [`data/README.md`](data/README.md) for table schemas. Plotting logic is in `plotting/`;
notebooks save standalone panels to `notebooks/outputs/`.

---

## References

**This software:**

> Galpern, E. A., Soler Sanchis, X., Pugh, C., Billeci, F., Frazer, J. & Dias, M.  
> Blending physics-based and inverse folding models to disentangle variant effects on stability and function.  
> *bioRxiv* 2026.07.30.741764; doi: [https://doi.org/10.64898/2026.07.30.741764](https://doi.org/10.64898/2026.07.30.741764)

**Dark energy framework:**

> Galpern, E. A., Bueno, C., Sánchez, I. E., Wolynes, P. G. & Ferreiro, D. U.  
> Probing the dark energy in the functional protein universe.  
> *Proc. Natl. Acad. Sci.* **123**, e2531111123 (2026).

**AWSEM / Frustratometer:**

> Bueno, C., Jaafari, H., Galpern, E. A., Ferreiro, D. U. & Wolynes, P. G.  
> Python Frustratometer. GitHub.  
> https://github.com/HanaJaafari/Frustratometer/tree/galpern2025 (Accessed 8 January 2026).

**PottsMPNN:**

> Birnbaum, F. & Keating, A. E.  
> Beyond native sequence recovery: Improved modeling of the sequence-energy landscape of protein structures.  
> *Proc. Natl. Acad. Sci.* **123**, e2535494123 (2026).

**ESM1v:**

> Meier, J. *et al.*  
> Language models enable zero-shot prediction of the effects of mutations on protein function.  
> *Adv. Neural Inf. Process. Syst.* **35**, 29287–29303 (2021).
