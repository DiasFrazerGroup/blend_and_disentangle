# Blend and Disentangle  —  Version 1.0

> Galpern, E. A., Soler Sanchis, X., Pugh, C., Billeci, F., Frazer, J. & Dias, M.  
> **Blending physics-based and inverse folding models to disentangle variant effects on stability and function.**  
> *(manuscript in preparation)*

**Data:** the processed tables needed to reproduce the paper figures are on Zenodo:
[doi.org/10.5281/zenodo.21241135](https://doi.org/10.5281/zenodo.21241135). See
[`data/README.md`](data/README.md) for what's in each file.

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

### Google Colab — nothing to install

Every notebook opens in Colab and sets itself up: it clones this repository, installs what the
Colab runtime lacks, and downloads the data tables it needs from Zenodo. Just click a badge and
run the cells in order.

| Notebook | Opens in Colab | What it does |
|---|---|---|
| `BlendAndDisentangle.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DiasFrazerGroup/blend_and_disentangle/blob/main/notebooks/BlendAndDisentangle.ipynb) | full pipeline on one protein (pick a **T4 GPU** runtime for ESM1v) |
| `ExploreHumanGene.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DiasFrazerGroup/blend_and_disentangle/blob/main/notebooks/ExploreHumanGene.ipynb) | browse pre-computed genes (CPU runtime is fine) |
| `megascale_figures.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DiasFrazerGroup/blend_and_disentangle/blob/main/notebooks/megascale_figures.ipynb) | Fig1, Fig2A–B |
| `mcsa_figures.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DiasFrazerGroup/blend_and_disentangle/blob/main/notebooks/mcsa_figures.ipynb) | Fig2C–E |
| `cancer_figures.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DiasFrazerGroup/blend_and_disentangle/blob/main/notebooks/cancer_figures.ipynb) | Fig3 |
| `human_gof_lof_figures.ipynb` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DiasFrazerGroup/blend_and_disentangle/blob/main/notebooks/human_gof_lof_figures.ipynb) | Fig4 |

### Local install

```bash
git clone https://github.com/DiasFrazerGroup/blend_and_disentangle.git
cd blend_and_disentangle
conda env create -f environment.yml
conda activate blend_and_disentangle
pip install -e ".[notebooks]"
```

`pip install -e .` pulls in everything the pipeline needs (including AWSEM via
`frustratometer`); the `notebooks` extra adds the Jupyter packages. A plain
`python -m venv` works as well — conda is only used here for the compiled
scientific stack.

For **GPU** ESM1v, reinstall PyTorch for your CUDA version afterwards:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121   # CUDA 12.1
```

---

## Usage

### Single protein — interactive notebook

Open `notebooks/BlendAndDisentangle.ipynb` (Colab badge above, or locally in VSCode/JupyterLab with
the `blend_and_disentangle` environment selected).  
Enter a UniProt ID in section 2 — the AlphaFold structure is downloaded automatically.  
The blend weight λ is set at the top of section 3 and can be adjusted freely.  
Per-protein CSVs are written to `notebooks/outputs/single_protein/` and reused on re-runs.

To browse **pre-computed** results (no model runs), use `notebooks/ExploreHumanGene.ipynb` — search genes from the human reference subset, cancer genes, and human GoF/LoF proteins (e.g. `BCL2`, `TP53`, `KCNJ2`).

---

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
Benchmark protein sets are in `benchmark_data/proteins_{1,10,100}.csv`.  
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

## Publication figures & data

Processed tables and reproduction notebooks for paper figures live in this repo:

| Notebook | Dataset | Figures |
|----------|---------|---------|
| `notebooks/megascale_figures.ipynb` | megascale | Fig1, Fig2A–B |
| `notebooks/mcsa_figures.ipynb` | M-CSA enzymes | Fig2C–E |
| `notebooks/cancer_figures.ipynb` | cancer genes | Fig3 |
| `notebooks/human_gof_lof_figures.ipynb` | human GoF/LoF | Fig4 |
| `notebooks/ExploreHumanGene.ipynb` | human_subset ∪ cancer ∪ human_gof_lof | heatmaps + 3D structures by gene name |

**Data** lives under `data/` (large tables are gitignored). Each notebook downloads the tables it
needs on first run, so there is no manual download step. To pre-fetch from the command line:

```bash
python -m blend_and_disentangle.zenodo                    # every dataset (~400 MB)
python -m blend_and_disentangle.zenodo cancer             # one dataset
python -m blend_and_disentangle.zenodo mcsa --files functional_sites_auprc_all.csv.gz
```

Downloads come from Zenodo ([doi.org/10.5281/zenodo.21241135](https://doi.org/10.5281/zenodo.21241135));
only the requested files are transferred, and existing files are never re-downloaded.

See `data/README.md` for table schemas. Plotting logic is in `plotting/`; notebooks call
these modules and save standalone panels to `notebooks/outputs/`.

---

## References

**This software:**

> Galpern, E. A., Soler Sanchis, X., Pugh, C., Billeci, F., Frazer, J. & Dias, M.  
> Blending physics-based and inverse folding models to disentangle variant effects on stability and function.  
> *(manuscript in preparation)*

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
