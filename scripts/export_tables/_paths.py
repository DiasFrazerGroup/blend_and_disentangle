"""Shared paths for table export scripts (run from the parent project tree)."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT.parent
DATA_ROOT = REPO_ROOT / "data"

MEGASCALE_DIR = PROJECT_ROOT / "megascale"
HUMAN_SUBSET_DIR = PROJECT_ROOT / "human_subset_de"
CSA_DIR = PROJECT_ROOT / "CSA"
CANCER_DIR = PROJECT_ROOT / "cancer_genes" / "eze"
# Upstream analysis project (directory name on disk is legacy)
HUMAN_GOF_LOF_DIR = PROJECT_ROOT / "Marsh_GoF_LoF"
